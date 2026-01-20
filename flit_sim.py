"""
Ethernet and PCIe Flit Error Correction Simulation

Repository: https://github.com/TanjIsGray/Ethernet-ECC-interleave
License: MIT

Simulates burst errors in Ethernet and PCIe flits, comparing Reed-Solomon
correction strategies:

Ethernet (544 symbols × 10 bits = 5440 bits):
  1. Single RS(544,514) - corrects up to 15 symbols
  2. 3-way interleave, 5 symbols each
  3. 5-way interleave, 3 symbols each

PCIe Gen6 (256 symbols × 8 bits = 2048 bits):
  1. Single RS - corrects up to 3 symbols anywhere
  2. Single RS - corrects up to 4 symbols anywhere
  3. 2-way interleave, 2 symbols each (4 total correction capacity)
  4. 3-way interleave, 1 symbol each (3 total correction capacity)

Error model: p = probability of burst start, q = probability burst continues

Reference:
  C. Liu, "IEEE802.3dj Work on 200 Gbps per Lane and How Different FEC Options
  Affect SI", Signal Integrity Journal, January 2024.
  https://www.signalintegrityjournal.com/articles/3405-200-gbps-ethernet-forward-error-correction-fec-analysis
"""

import argparse
import ast
import math
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Callable, List

# Flit configurations
@dataclass
class FlitConfig:
    name: str
    n_symbols: int
    bits_per_symbol: int
    
    @property
    def n_bits(self) -> int:
        return self.n_symbols * self.bits_per_symbol


ETH_CONFIG = FlitConfig("Ethernet", 544, 10)   # 5440 bits
PCIE_CONFIG = FlitConfig("PCIe Gen6", 256, 8)  # 2048 bits

P_VALUES = [1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]


def parse_trials(s: str) -> int:
    """Parse trial count with optional k/K or m/M suffix."""
    s = s.strip().lower()
    if not s:
        return 0
    if s[-1] == 'k':
        return int(float(s[:-1]) * 1_000)
    if s[-1] == 'm':
        return int(float(s[:-1]) * 1_000_000)
    return int(s)


def parse_float_list(s: str) -> List[float]:
    """Parse a list of floats from a Python literal."""
    try:
        result = ast.literal_eval(s)
        if isinstance(result, (list, tuple)):
            return [float(x) for x in result]
        return [float(result)]
    except (ValueError, SyntaxError) as e:
        raise argparse.ArgumentTypeError(f"Invalid list: {s}") from e


# Core simulation
def poisson_histogram(n_trials: int, lam: float) -> List[int]:
    """Return expected Poisson bin counts (rounded) for k=0..K until zero."""
    counts = []
    pmf = math.exp(-lam)
    k = 0
    while True:
        count = int(round(n_trials * pmf))
        counts.append(count)
        if k > 0 and count == 0:
            break
        k += 1
        pmf *= lam / k
    return counts


def simulate_burst_bin(n_samples: int, n_bursts: int, q: float,
                       cfg: FlitConfig, rng: np.random.Generator) -> tuple:
    """Simulate a fixed number of bursts per sample, returning error counts."""
    n_bits, n_symbols, bps = cfg.n_bits, cfg.n_symbols, cfg.bits_per_symbol
    total_bursts = n_samples * n_bursts
    
    trial_ids = np.repeat(np.arange(n_samples, dtype=np.int32), n_bursts)
    starts = rng.integers(0, n_bits, size=total_bursts, dtype=np.int16)
    lengths = rng.geometric(1 - q, size=total_bursts).astype(np.int16)
    ends = np.minimum(starts + lengths, n_bits)
    
    start_syms = (starts // bps).astype(np.int16)
    end_syms = ((ends - 1) // bps).astype(np.int16)
    syms_per_burst = (end_syms - start_syms + 1).astype(np.int32)
    total_corrupted = int(syms_per_burst.sum())
    
    if total_corrupted == 0:
        return np.zeros(n_samples, dtype=np.int32), np.array([], dtype=np.int32), np.array([], dtype=np.int16)
    
    burst_idx = np.repeat(np.arange(total_bursts, dtype=np.int32), syms_per_burst)
    cum = np.concatenate([[0], np.cumsum(syms_per_burst)]).astype(np.int32)
    offsets = np.arange(total_corrupted, dtype=np.int32) - np.repeat(cum[:-1], syms_per_burst)
    
    symbols = start_syms[burst_idx] + offsets
    trials = trial_ids[burst_idx]
    
    pairs = trials.astype(np.int64) * n_symbols + symbols
    unique = np.unique(pairs)
    u_trials = (unique // n_symbols).astype(np.int32)
    u_symbols = (unique % n_symbols).astype(np.int16)
    
    error_counts = np.bincount(u_trials, minlength=n_samples).astype(np.int32)
    return error_counts, u_trials, u_symbols


def count_interleave_failures(u_trials: np.ndarray, u_symbols: np.ndarray,
                              n_trials: int, n_interleave: int, t_per: int) -> int:
    """Count failures for n-way interleaved RS with t_per correction per interleave."""
    interleave_idx = u_symbols % n_interleave
    pairs = u_trials * n_interleave + interleave_idx
    counts = np.bincount(pairs, minlength=n_trials * n_interleave).reshape(n_trials, n_interleave)
    return int(np.sum(np.any(counts > t_per, axis=1)))


# Scheme evaluators
def eval_ethernet(error_counts: np.ndarray, u_trials: np.ndarray,
                  u_symbols: np.ndarray, n_trials: int) -> dict:
    return {
        'single': int(np.sum(error_counts > 15)),
        'i3': count_interleave_failures(u_trials, u_symbols, n_trials, 3, 5),
        'i5': count_interleave_failures(u_trials, u_symbols, n_trials, 5, 3),
    }


def eval_pcie(error_counts: np.ndarray, u_trials: np.ndarray,
              u_symbols: np.ndarray, n_trials: int) -> dict:
    return {
        'single3': int(np.sum(error_counts > 3)),
        'single4': int(np.sum(error_counts > 4)),
        'i3': count_interleave_failures(u_trials, u_symbols, n_trials, 3, 1),
        'i2': count_interleave_failures(u_trials, u_symbols, n_trials, 2, 2),
    }


def build_poisson_bins(n_bits: int, p_values: List[float], trial_ratio: int) -> List[dict]:
    """Precompute Poisson bins and trials per p (independent of q)."""
    bins = []
    for p in p_values:
        n_trials = int(math.ceil(trial_ratio / p))
        lam = n_bits * p
        bins.append({
            'p': p,
            'n_trials': n_trials,
            'lam': lam,
            'bins': poisson_histogram(n_trials, lam),
        })
    return bins


def simulate_histogram_bins(bins: List[int], q: float, cfg: FlitConfig, evaluator: Callable,
                            scheme_keys: List[str], rng: np.random.Generator) -> dict:
    """Simulate using precomputed Poisson bin counts."""
    totals = {k: 0 for k in scheme_keys}
    
    for n_bursts, count in enumerate(bins):
        if count == 0:
            break
        if n_bursts == 0:
            continue
        error_counts, u_trials, u_symbols = simulate_burst_bin(count, n_bursts, q, cfg, rng)
        counts = evaluator(error_counts, u_trials, u_symbols, count)
        for k, v in counts.items():
            totals[k] += v
    return totals


def run_sweep(cfg: FlitConfig, evaluator: Callable, scheme_keys: List[str],
              q_values: List[float], bins: List[dict], seed: int = 42) -> List[dict]:
    """Sweep over all (p, q) combinations for a flit configuration."""
    results = []
    for q in q_values:
        rng = np.random.default_rng(seed)
        row = {'p': [b['p'] for b in bins], 'q': q, 'trials': [], 'failures': []}
        
        print(f"\n  q={q}:")
        for b in bins:
            f = simulate_histogram_bins(b['bins'], q, cfg, evaluator, scheme_keys, rng)
            f['mean_bursts'] = b['lam']
            row['trials'].append(b['n_trials'])
            row['failures'].append(f)
            parts = [f"{k}={v:,}" for k, v in f.items() if k != 'mean_bursts']
            print(f"    p={b['p']:.2e}: trials={b['n_trials']:,}, bursts={f['mean_bursts']:.1f}, {', '.join(parts)}")
        results.append(row)
    return results


# Plotting
def plot_scheme(ax, results: List[dict], key: str, colors):
    """Plot one scheme's failure rates across all q values."""
    min_rates = []
    for row, color in zip(results, colors):
        trials = np.array(row['trials'], dtype=np.float64)
        rates = np.array([f[key] / t for f, t in zip(row['failures'], trials)])
        min_rate = 0.5 / trials
        min_rates.append(np.min(min_rate))
        plot_rates = np.where(rates > 0, rates, min_rate)
        zero_mask = rates == 0
        
        ax.loglog(row['p'], plot_rates, 'o-', color=color, label=f"q={row['q']}", 
                  markersize=4, alpha=0.8)
        if np.any(zero_mask):
            ax.loglog(np.array(row['p'])[zero_mask], plot_rates[zero_mask], 'o',
                      color=color, markersize=6, fillstyle='none', markeredgewidth=1.5)
    
    ax.set_ylabel('Failure rate')
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()
    ax.axhline(y=min(min_rates), color='gray', linestyle='--', alpha=0.5)
    ax.legend()


def plot_results(results: List[dict], schemes: List[tuple], title: str,
                 output_file: str, x_label: str):
    """Generate failure rate plots for given schemes."""
    fig, axes = plt.subplots(1, len(schemes), figsize=(6 * len(schemes), 5))
    if len(schemes) == 1:
        axes = [axes]
    
    colors = plt.cm.viridis(np.linspace(0, 0.8, len(results)))
    
    for ax, (key, label) in zip(axes, schemes):
        plot_scheme(ax, results, key, colors)
        ax.set_title(label)
        ax.set_xlabel(x_label)
    
    plt.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved {output_file}")


def print_poisson_table(name: str, bins: List[dict]):
    """Print expected Poisson counts for k=0..9 burst starts."""
    print(f"\n{name} Poisson expected counts (k=0..9)")
    for b in bins:
        counts = []
        pmf = math.exp(-b['lam'])
        for k in range(10):
            counts.append(b['n_trials'] * pmf)
            pmf *= b['lam'] / (k + 1)
        csv = ",".join(f"{c:.2f}" for c in counts)
        print(f"p={b['p']:.1e}, n={b['n_trials']:,}, {csv}")


def main():
    parser = argparse.ArgumentParser(
        description='Simulate burst error correction for Ethernet and PCIe flits',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python flit_sim.py                                   # Default ratios (10/ p, 10/FBER)
  python flit_sim.py --etherTrials 100 --PCIeTrials 0  # Ethernet only, ratio 100
  python flit_sim.py --PCIeTrials 50 --etherTrials 0   # PCIe only, ratio 50
  python flit_sim.py --burstRatios "[0.5, 0.3]"        # Custom q values
""")
    parser.add_argument('--etherTrials', type=parse_trials, default='10',
                        help='Ethernet trial ratio. Trials = ratio / p (0 to skip). Default: 10.')
    parser.add_argument('--PCIeTrials', type=parse_trials, default='10',
                        help='PCIe trial ratio. Trials = ratio / p (0 to skip). Default: 10.')
    parser.add_argument('--burstRatios', type=parse_float_list, default=[0.7, 0.5, 0.25],
                        help='Burst continuation probabilities (q). Default: [0.7, 0.5, 0.25]')
    args = parser.parse_args()
    
    q_values = args.burstRatios
    eth_results, pcie_results = None, None
    
    # Ethernet
    if args.etherTrials > 0:
        cfg = ETH_CONFIG
        eth_bins = build_poisson_bins(cfg.n_bits, P_VALUES, args.etherTrials)
        print("=" * 60)
        print(f"ETHERNET: {cfg.n_symbols} sym × {cfg.bits_per_symbol} bits = {cfg.n_bits} bits")
        print(f"Trial ratio: {args.etherTrials:,}, q values: {q_values}")
        print("=" * 60)
        print_poisson_table("Ethernet", eth_bins)
        eth_results = run_sweep(
            cfg,
            eval_ethernet,
            ['single', 'i3', 'i5'],
            q_values,
            eth_bins,
        )
    
    # PCIe
    if args.PCIeTrials > 0:
        cfg = PCIE_CONFIG
        pcie_bins = build_poisson_bins(cfg.n_bits, P_VALUES, args.PCIeTrials)
        print("\n" + "=" * 60)
        print(f"PCIe Gen6: {cfg.n_symbols} sym × {cfg.bits_per_symbol} bits = {cfg.n_bits} bits")
        print(f"Trial ratio: {args.PCIeTrials:,}, q values: {q_values}")
        print("=" * 60)
        print_poisson_table("PCIe", pcie_bins)
        pcie_results = run_sweep(
            cfg,
            eval_pcie,
            ['single3', 'single4', 'i3', 'i2'],
            q_values,
            pcie_bins,
        )
    
    # Plots
    print("\n" + "=" * 60)
    print("GENERATING PLOTS")
    print("=" * 60)
    
    if eth_results:
        plot_results(eth_results, [
            ('single', 'Single RS t=15'),
            ('i3', '3-way Interleave t=5'),
            ('i5', '5-way Interleave t=3'),
        ], f'Ethernet ({ETH_CONFIG.n_bits} bits)', 'ethernet_failure_rates.png', 'p (burst start probability)')
    
    if pcie_results:
        plot_results(pcie_results, [
            ('single3', 'Single RS t=3'),
            ('single4', 'Single RS t=4'),
            ('i3', '3-way Interleave t=1'),
            ('i2', '2-way Interleave t=2'),
        ], f'PCIe Gen6 ({PCIE_CONFIG.n_bits} bits)', 'pcie_failure_rates.png', 'p (FBER)')


if __name__ == '__main__':
    main()
