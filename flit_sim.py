"""
Ethernet Flit Error Correction Simulation

Repository: https://github.com/tanj/Ethernet-ECC-interleave
License: MIT

Simulates burst errors in a 544-symbol (5440-bit) Ethernet flit and compares
three Reed-Solomon correction strategies:
  1. Single RS(544,514) - corrects up to 15 symbols
  2. 3-way interleave, 5 symbols each
  3. 5-way interleave, 3 symbols each

Error model: p = probability of burst start, q = probability burst continues

Reference:
  C. Liu, "IEEE802.3dj Work on 200 Gbps per Lane and How Different FEC Options
  Affect SI", Signal Integrity Journal, January 2024.
  https://www.signalintegrityjournal.com/articles/3405-200-gbps-ethernet-forward-error-correction-fec-analysis
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List

# Flit parameters
N_SYMBOLS = 544
BITS_PER_SYMBOL = 10
N_BITS = N_SYMBOLS * BITS_PER_SYMBOL  # 5440


def simulate_chunk(n_trials: int, p: float, q: float, rng: np.random.Generator) -> tuple:
    """
    Vectorized simulation of a chunk of trials for a (p, q) pair.
    Returns (single_failures, interleave3_failures, interleave5_failures, burst_counts).
    """
    # Generate burst counts for all trials at once (Poisson)
    burst_counts = rng.poisson(N_BITS * p, size=n_trials).astype(np.int32)
    total_bursts = int(burst_counts.sum())
    
    if total_bursts == 0:
        return 0, 0, 0, burst_counts
    
    # Map each burst to its trial (int32 sufficient for chunk sizes up to 2B)
    trial_ids = np.repeat(np.arange(n_trials, dtype=np.int32), burst_counts)
    
    # Generate all burst starts and lengths at once
    starts = rng.integers(0, N_BITS, size=total_bursts, dtype=np.int16)
    lengths = rng.geometric(1 - q, size=total_bursts).astype(np.int16)
    ends = np.minimum(starts + lengths, N_BITS)  # exclusive end
    
    # Convert to symbol indices
    start_syms = (starts // BITS_PER_SYMBOL).astype(np.int16)
    end_syms = ((ends - 1) // BITS_PER_SYMBOL).astype(np.int16)  # inclusive
    
    # Number of symbols corrupted by each burst
    syms_per_burst = (end_syms - start_syms + 1).astype(np.int32)
    total_corrupted = int(syms_per_burst.sum())
    
    if total_corrupted == 0:
        return 0, 0, 0, burst_counts
    
    # Expand to all corrupted (trial, symbol) pairs
    # Vectorized arange expansion using cumsum trick
    burst_indices = np.repeat(np.arange(total_bursts, dtype=np.int32), syms_per_burst)
    cum_syms = np.concatenate([[0], np.cumsum(syms_per_burst)])
    symbol_offsets = (np.arange(total_corrupted, dtype=np.int32) 
                      - np.repeat(cum_syms[:-1].astype(np.int32), syms_per_burst))
    
    corrupted_symbols = start_syms[burst_indices] + symbol_offsets
    corrupted_trials = trial_ids[burst_indices]
    
    # Deduplicate (trial, symbol) pairs - same symbol hit twice in same trial counts once
    # Use int64 only for the combined key (trial * 544 + symbol fits in int32 for small chunks)
    pairs = corrupted_trials.astype(np.int64) * N_SYMBOLS + corrupted_symbols
    unique_pairs = np.unique(pairs)
    unique_trials = (unique_pairs // N_SYMBOLS).astype(np.int32)
    unique_symbols = (unique_pairs % N_SYMBOLS).astype(np.int16)
    
    # Single RS: count unique corrupted symbols per trial
    trial_error_counts = np.bincount(unique_trials, minlength=n_trials)
    single_failures = int(np.sum(trial_error_counts > 15))
    
    # Interleaved: count errors per interleave per trial
    interleave3 = unique_symbols % 3
    interleave5 = unique_symbols % 5
    
    # Create (trial * n_interleave + interleave_idx) keys
    pairs3 = unique_trials * 3 + interleave3
    pairs5 = unique_trials * 5 + interleave5
    
    counts3 = np.bincount(pairs3, minlength=n_trials * 3).reshape(n_trials, 3)
    counts5 = np.bincount(pairs5, minlength=n_trials * 5).reshape(n_trials, 5)
    
    # Failure if any interleave exceeds its threshold
    i3_failures = int(np.sum(np.any(counts3 > 5, axis=1)))
    i5_failures = int(np.sum(np.any(counts5 > 3, axis=1)))
    
    return single_failures, i3_failures, i5_failures, burst_counts


def simulate_batch(n_trials: int, p: float, q: float, rng: np.random.Generator, 
                   chunk_size: int = 1_000_000) -> tuple:
    """
    Run simulation in memory-efficient chunks.
    Returns (single_failures, interleave3_failures, interleave5_failures, mean_bursts).
    """
    single_total = 0
    i3_total = 0
    i5_total = 0
    burst_sum = 0.0
    
    remaining = n_trials
    while remaining > 0:
        chunk = min(remaining, chunk_size)
        single_fail, i3_fail, i5_fail, burst_counts = simulate_chunk(chunk, p, q, rng)
        single_total += single_fail
        i3_total += i3_fail
        i5_total += i5_fail
        burst_sum += burst_counts.sum()
        remaining -= chunk
    
    mean_bursts = burst_sum / n_trials
    return single_total, i3_total, i5_total, mean_bursts


def run_sweep(q: float, n_trials: int, seed: int = 42) -> dict:
    """
    Run sweep over p values for a given q.
    p starts at 1/250 and halves 10 times (10 values total).
    """
    rng = np.random.default_rng(seed)
    p_values = [(1/250) / (2 ** i) for i in range(10)]
    
    results = {
        'p': p_values,
        'q': q,
        'mean_bursts': [],
        'single_failures': [],
        'interleave3_failures': [],
        'interleave5_failures': [],
        'single_rate': [],
        'interleave3_rate': [],
        'interleave5_rate': []
    }
    
    for p in p_values:
        single_fail, i3_fail, i5_fail, mean_bursts = simulate_batch(n_trials, p, q, rng)
        
        results['mean_bursts'].append(mean_bursts)
        results['single_failures'].append(single_fail)
        results['interleave3_failures'].append(i3_fail)
        results['interleave5_failures'].append(i5_fail)
        results['single_rate'].append(single_fail / n_trials)
        results['interleave3_rate'].append(i3_fail / n_trials)
        results['interleave5_rate'].append(i5_fail / n_trials)
        
        print(f"  p={p:.2e}: bursts mean={mean_bursts:.2f}, "
              f"single={single_fail}/{n_trials:,}, "
              f"3-way={i3_fail}/{n_trials:,}, "
              f"5-way={i5_fail}/{n_trials:,}")
    
    return results


def plot_poisson_sample(p_values: list, q: float, n_sample: int = 100_000, 
                        output_file: str = 'poisson_sample.png', seed: int = 99):
    """
    Generate a small sample to visualize Poisson distribution of burst counts.
    """
    rng = np.random.default_rng(seed)
    
    # Select subset of p values to show (every 3rd to avoid clutter)
    indices = list(range(0, len(p_values), 3))
    
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.plasma(np.linspace(0, 0.9, len(indices)))
    
    for idx, color in zip(indices, colors):
        p = p_values[idx]
        counts = rng.poisson(N_BITS * p, size=n_sample)
        
        # Histogram
        max_count = max(counts) if len(counts) > 0 and max(counts) > 0 else 1
        bins = np.arange(0, max_count + 2) - 0.5
        hist, edges = np.histogram(counts, bins=bins, density=False)
        centers = (edges[:-1] + edges[1:]) / 2
        
        ax.plot(centers, hist, 'o-', color=color, label=f'p={p:.1e} (λ={N_BITS*p:.1f})', 
                markersize=4, alpha=0.8)
    
    ax.set_xlabel('Number of burst starts per flit')
    ax.set_ylabel('Number of trials')
    ax.set_title(f'Poisson Distribution of Burst Counts ({n_sample:,} samples each)')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=-0.5)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.show()
    print(f"Saved Poisson plot to {output_file}")


def plot_failure_rates(all_results: List[dict], n_trials: int, output_file: str = 'failure_rates.png'):
    """
    Plot failure rates vs p for all q values and schemes.
    Zero-failure points shown at bottom of log scale.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    scheme_keys = ['single_rate', 'interleave3_rate', 'interleave5_rate']
    scheme_titles = ['Single RS(544,514) t=15', '3-way Interleave t=5 each', '5-way Interleave t=3 each']
    
    colors = plt.cm.viridis(np.linspace(0, 0.8, len(all_results)))
    
    # Minimum rate for log scale (half of 1/n_trials)
    min_rate = 0.5 / n_trials
    
    for ax, scheme_key, title in zip(axes, scheme_keys, scheme_titles):
        for result, color in zip(all_results, colors):
            p_vals = np.array(result['p'])
            rates = np.array(result[scheme_key])
            q = result['q']
            
            # Replace zeros with min_rate for log plotting, mark differently
            plot_rates = np.where(rates > 0, rates, min_rate)
            zero_mask = rates == 0
            
            # Plot all points
            ax.loglog(p_vals, plot_rates, 'o-', color=color, label=f'q={q}', 
                     markersize=4, alpha=0.8)
            
            # Mark zero-failure points with open circles
            if np.any(zero_mask):
                ax.loglog(p_vals[zero_mask], plot_rates[zero_mask], 'o', 
                         color=color, markersize=6, fillstyle='none', markeredgewidth=1.5)
        
        ax.set_xlabel('p (burst start probability)')
        ax.set_ylabel('Failure rate')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.invert_xaxis()
        ax.axhline(y=min_rate, color='gray', linestyle='--', alpha=0.5, label='_zero threshold')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.show()
    print(f"Saved failure rates plot to {output_file}")


def main():
    q_values = [0.7, 0.5, 0.3, 0.2, 0.15, 0.1]
    n_trials = 10_000_000
    
    print(f"Running Ethernet Flit Error Simulation")
    print(f"Flit: {N_SYMBOLS} symbols x {BITS_PER_SYMBOL} bits = {N_BITS} bits")
    print(f"Trials per point: {n_trials:,}")
    print(f"P values: 10 points from {1/250:.2e} to {(1/250) / 2**9:.2e}")
    print()
    
    all_results = []
    for q in q_values:
        print(f"Sweep for q={q}:")
        results = run_sweep(q, n_trials=n_trials)
        all_results.append(results)
        print()
    
    # Plot Poisson sample distribution
    print("Plotting Poisson sample distribution...")
    plot_poisson_sample(all_results[0]['p'], q_values[0], output_file='poisson_sample.png')
    
    # Plot failure rates
    print("Plotting failure rates...")
    plot_failure_rates(all_results, n_trials, 'failure_rates.png')


if __name__ == '__main__':
    main()
