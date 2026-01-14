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
  2. 3-way interleave, 1 symbol each (3 total correction capacity)

Error model: p = probability of burst start, q = probability burst continues

Reference:
  C. Liu, "IEEE802.3dj Work on 200 Gbps per Lane and How Different FEC Options
  Affect SI", Signal Integrity Journal, January 2024.
  https://www.signalintegrityjournal.com/articles/3405-200-gbps-ethernet-forward-error-correction-fec-analysis
"""

import argparse
import ast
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

P_VALUES = [(1/250) / (2 ** i) for i in range(10)]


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


def parse_ratios(s: str) -> List[float]:
    """Parse burst ratios as Python list literal."""
    try:
        result = ast.literal_eval(s)
        if isinstance(result, (list, tuple)):
            return [float(x) for x in result]
        return [float(result)]
    except (ValueError, SyntaxError) as e:
        raise argparse.ArgumentTypeError(f"Invalid ratio list: {s}") from e


# Core simulation
def simulate_chunk(n_trials: int, p: float, q: float, cfg: FlitConfig,
                   rng: np.random.Generator) -> tuple:
    """
    Vectorized burst error simulation for a chunk of trials.
    Returns (trial_error_counts, unique_trials, unique_symbols, burst_counts)
    or just (error_counts, burst_counts) if no corruptions.
    """
    n_bits, n_symbols, bps = cfg.n_bits, cfg.n_symbols, cfg.bits_per_symbol
    
    burst_counts = rng.poisson(n_bits * p, size=n_trials).astype(np.int32)
    total_bursts = int(burst_counts.sum())
    
    if total_bursts == 0:
        return np.zeros(n_trials, dtype=np.int32), burst_counts
    
    trial_ids = np.repeat(np.arange(n_trials, dtype=np.int32), burst_counts)
    starts = rng.integers(0, n_bits, size=total_bursts, dtype=np.int16)
    lengths = rng.geometric(1 - q, size=total_bursts).astype(np.int16)
    ends = np.minimum(starts + lengths, n_bits)
    
    start_syms = (starts // bps).astype(np.int16)
    end_syms = ((ends - 1) // bps).astype(np.int16)
    syms_per_burst = (end_syms - start_syms + 1).astype(np.int32)
    total_corrupted = int(syms_per_burst.sum())
    
    if total_corrupted == 0:
        return np.zeros(n_trials, dtype=np.int32), burst_counts
    
    # Expand bursts to individual corrupted symbols
    burst_idx = np.repeat(np.arange(total_bursts, dtype=np.int32), syms_per_burst)
    cum = np.concatenate([[0], np.cumsum(syms_per_burst)]).astype(np.int32)
    offsets = np.arange(total_corrupted, dtype=np.int32) - np.repeat(cum[:-1], syms_per_burst)
    
    symbols = start_syms[burst_idx] + offsets
    trials = trial_ids[burst_idx]
    
    # Deduplicate (trial, symbol) pairs
    pairs = trials.astype(np.int64) * n_symbols + symbols
    unique = np.unique(pairs)
    u_trials = (unique // n_symbols).astype(np.int32)
    u_symbols = (unique % n_symbols).astype(np.int16)
    
    error_counts = np.bincount(u_trials, minlength=n_trials).astype(np.int32)
    return error_counts, u_trials, u_symbols, burst_counts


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
        'single': int(np.sum(error_counts > 3)),
        'i3': count_interleave_failures(u_trials, u_symbols, n_trials, 3, 1),
    }


def simulate_batch(n_trials: int, p: float, q: float, cfg: FlitConfig,
                   evaluator: Callable, rng: np.random.Generator,
                   chunk_size: int = 1_000_000) -> dict:
    """Run simulation in chunks, accumulating failure counts."""
    totals = None
    burst_sum = 0.0
    remaining = n_trials
    
    while remaining > 0:
        chunk = min(remaining, chunk_size)
        result = simulate_chunk(chunk, p, q, cfg, rng)
        burst_sum += result[-1].sum()
        
        if len(result) == 4:
            counts = evaluator(result[0], result[1], result[2], chunk)
            if totals is None:
                totals = {k: 0 for k in counts}
            for k, v in counts.items():
                totals[k] += v
        remaining -= chunk
    
    if totals is None:
        totals = {'single': 0, 'i3': 0, 'i5': 0}
    totals['mean_bursts'] = burst_sum / n_trials
    return totals


def run_sweep(cfg: FlitConfig, evaluator: Callable, q_values: List[float],
              n_trials: int, seed: int = 42) -> List[dict]:
    """Sweep over all (p, q) combinations for a flit configuration."""
    results = []
    for q in q_values:
        rng = np.random.default_rng(seed)
        row = {'p': P_VALUES, 'q': q, 'failures': []}
        
        print(f"\n  q={q}:")
        for p in P_VALUES:
            f = simulate_batch(n_trials, p, q, cfg, evaluator, rng)
            row['failures'].append(f)
            parts = [f"{k}={v:,}" for k, v in f.items() if k != 'mean_bursts']
            print(f"    p={p:.2e}: bursts={f['mean_bursts']:.1f}, {', '.join(parts)}")
        results.append(row)
    return results


# Plotting
def plot_scheme(ax, results: List[dict], key: str, n_trials: int, colors):
    """Plot one scheme's failure rates across all q values."""
    min_rate = 0.5 / n_trials
    for row, color in zip(results, colors):
        rates = np.array([f[key] / n_trials for f in row['failures']])
        plot_rates = np.where(rates > 0, rates, min_rate)
        zero_mask = rates == 0
        
        ax.loglog(P_VALUES, plot_rates, 'o-', color=color, label=f"q={row['q']}", 
                  markersize=4, alpha=0.8)
        if np.any(zero_mask):
            ax.loglog(np.array(P_VALUES)[zero_mask], plot_rates[zero_mask], 'o',
                      color=color, markersize=6, fillstyle='none', markeredgewidth=1.5)
    
    ax.set_xlabel('p (burst start probability)')
    ax.set_ylabel('Failure rate')
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()
    ax.axhline(y=min_rate, color='gray', linestyle='--', alpha=0.5)
    ax.legend()


def plot_results(results: List[dict], schemes: List[tuple], title: str,
                 n_trials: int, output_file: str):
    """Generate failure rate plots for given schemes."""
    fig, axes = plt.subplots(1, len(schemes), figsize=(6 * len(schemes), 5))
    if len(schemes) == 1:
        axes = [axes]
    
    colors = plt.cm.viridis(np.linspace(0, 0.8, len(results)))
    
    for ax, (key, label) in zip(axes, schemes):
        plot_scheme(ax, results, key, n_trials, colors)
        ax.set_title(label)
    
    plt.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved {output_file}")


def plot_poisson(n_bits: int, output_file: str = 'poisson_sample.png',
                 n_sample: int = 100_000, seed: int = 99):
    """Visualize Poisson distribution of burst counts."""
    rng = np.random.default_rng(seed)
    indices = list(range(0, len(P_VALUES), 3))
    
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.plasma(np.linspace(0, 0.9, len(indices)))
    
    for idx, color in zip(indices, colors):
        p = P_VALUES[idx]
        counts = rng.poisson(n_bits * p, size=n_sample)
        bins = np.arange(0, max(counts) + 2) - 0.5
        hist, edges = np.histogram(counts, bins=bins)
        centers = (edges[:-1] + edges[1:]) / 2
        ax.plot(centers, hist, 'o-', color=color, 
                label=f'p={p:.1e} (λ={n_bits*p:.1f})', markersize=4, alpha=0.8)
    
    ax.set_xlabel('Burst starts per flit')
    ax.set_ylabel('Count')
    ax.set_title(f'Poisson Distribution ({n_sample:,} samples)')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=-0.5)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.show()
    print(f"Saved {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Simulate burst error correction for Ethernet and PCIe flits',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python flit_sim.py                              # Default: 10M trials each
  python flit_sim.py --etherTrials 1M --PCIeTrials 0   # Ethernet only, 1M
  python flit_sim.py --PCIeTrials 500k --etherTrials 0 # PCIe only, 500K
  python flit_sim.py --burstRatios "[0.5, 0.3]"        # Custom q values
""")
    parser.add_argument('--etherTrials', type=parse_trials, default='10M',
                        help='Ethernet trials (0 to skip). Default: 10M. Accepts k/M suffix.')
    parser.add_argument('--PCIeTrials', type=parse_trials, default='10M',
                        help='PCIe trials (0 to skip). Default: 10M. Accepts k/M suffix.')
    parser.add_argument('--burstRatios', type=parse_ratios, default=[0.7, 0.5, 0.25],
                        help='Burst continuation probabilities (q). Default: [0.7, 0.5, 0.25]')
    args = parser.parse_args()
    
    q_values = args.burstRatios
    eth_results, pcie_results = None, None
    
    # Ethernet
    if args.etherTrials > 0:
        cfg = ETH_CONFIG
        print("=" * 60)
        print(f"ETHERNET: {cfg.n_symbols} sym × {cfg.bits_per_symbol} bits = {cfg.n_bits} bits")
        print(f"Trials: {args.etherTrials:,}, q values: {q_values}")
        print("=" * 60)
        eth_results = run_sweep(cfg, eval_ethernet, q_values, args.etherTrials)
    
    # PCIe
    if args.PCIeTrials > 0:
        cfg = PCIE_CONFIG
        print("\n" + "=" * 60)
        print(f"PCIe Gen6: {cfg.n_symbols} sym × {cfg.bits_per_symbol} bits = {cfg.n_bits} bits")
        print(f"Trials: {args.PCIeTrials:,}, q values: {q_values}")
        print("=" * 60)
        pcie_results = run_sweep(cfg, eval_pcie, q_values, args.PCIeTrials)
    
    # Plots
    print("\n" + "=" * 60)
    print("GENERATING PLOTS")
    print("=" * 60)
    
    if eth_results:
        plot_poisson(ETH_CONFIG.n_bits)
        plot_results(eth_results, [
            ('single', 'Single RS t=15'),
            ('i3', '3-way Interleave t=5'),
            ('i5', '5-way Interleave t=3'),
        ], f'Ethernet ({ETH_CONFIG.n_bits} bits)', args.etherTrials, 'ethernet_failure_rates.png')
    
    if pcie_results:
        plot_results(pcie_results, [
            ('single', 'Single RS t=3'),
            ('i3', '3-way Interleave t=1'),
        ], f'PCIe Gen6 ({PCIE_CONFIG.n_bits} bits)', args.PCIeTrials, 'pcie_failure_rates.png')


if __name__ == '__main__':
    main()
