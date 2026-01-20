# Ethernet & PCIe Flit Error Correction Simulation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Monte Carlo simulation comparing Reed-Solomon error correction strategies for Ethernet and PCIe flits with burst errors.

## Overview

### Ethernet (544 symbols × 10 bits = 5440 bits)

| Scheme | Configuration | Correction Capability |
|--------|---------------|----------------------|
| Single | RS(544,514) | Up to 15 symbol errors anywhere |
| 3-way Interleave | 3 × RS codes | 5 symbols per interleave (15 total, distributed) |
| 5-way Interleave | 5 × RS codes | 3 symbols per interleave (15 total, distributed) |

### PCIe Gen6 (256 symbols × 8 bits = 2048 bits)

| Scheme | Configuration | Correction Capability |
|--------|---------------|----------------------|
| Single | RS t=3 | Up to 3 symbol errors anywhere |
| Single | RS t=4 | Up to 4 symbol errors anywhere |
| 2-way Interleave | 2 × RS codes | 2 symbols per interleave (4 total, distributed) |
| 3-way Interleave | 3 × RS codes | 1 symbol per interleave (3 total, distributed) |

## Error Model

- **p**: Probability of a burst starting at any bit position
- **q**: Probability that a burst continues to the next bit (geometric extension)

Burst starts are Poisson-distributed with λ = p × flit_bits.

## Simulation Parameters

- **P sweep**: [1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]
- **Q values**: Burst continuation probability (default: 0.7, 0.5, 0.25)
- **Ethernet trials**: ratio; per-point trials = ratio / p (default ratio 10)
- **PCIe trials**: ratio; per-point trials = ratio / p (default ratio 10)

## Usage

```bash
pip install -r requirements.txt
python flit_sim.py [options]
```

### Options

| Option | Description |
|--------|-------------|
| `--etherTrials N` | Ethernet trial ratio. Trials per (p,q) point = ratio / p. Set to 0 to skip. Default: 10 |
| `--PCIeTrials N` | PCIe trial ratio. Trials per p point = ratio / p. Set to 0 to skip. Default: 10 |
| `--burstRatios LIST` | Burst continuation probabilities (q values). Default: `[0.7, 0.5, 0.25]` |

Trial counts accept `k`/`K` suffix (×1000) or `m`/`M` suffix (×1,000,000).

### Examples

```bash
python flit_sim.py                                    # Ethernet ratio 10; PCIe ratio 10
python flit_sim.py --etherTrials 100 --PCIeTrials 100 # Higher trial ratios
python flit_sim.py --PCIeTrials 0                     # Ethernet only
python flit_sim.py --etherTrials 0 --PCIeTrials 100   # PCIe only, ratio 100
python flit_sim.py --burstRatios "[0.9, 0.7, 0.5]"    # Custom q values
```

## Output

1. Printed Poisson expected-count table (k=0..9) for each p value
2. **ethernet_failure_rates.png** - Log-log plot of Ethernet failure rates vs. p for all schemes and q values
3. **pcie_failure_rates.png** - Log-log plot of PCIe Gen6 failure rates vs. p for all schemes and q values

## Reference

C. Liu, "IEEE802.3dj Work on 200 Gbps per Lane and How Different FEC Options Affect SI", Signal Integrity Journal, January 2024.
https://www.signalintegrityjournal.com/articles/3405-200-gbps-ethernet-forward-error-correction-fec-analysis

## Key Insight

With burst errors (high q), interleaved codes can perform worse than a single code because:
- Consecutive symbol errors from a burst land in different interleaves
- Each interleave has reduced correction capacity (5 or 3 vs 15)
- A burst can exhaust one interleave's capacity while others remain unused

The single RS code is agnostic to error distribution—only total count matters.

## Files

- `flit_sim.py` - Main simulation
- `requirements.txt` - Python dependencies (numpy, matplotlib)
