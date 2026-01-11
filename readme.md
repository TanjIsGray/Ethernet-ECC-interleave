# Ethernet Flit Error Correction Simulation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Monte Carlo simulation comparing Reed-Solomon error correction strategies for Ethernet flits with burst errors.

## Overview

Simulates a 544-symbol (5440-bit) Ethernet flit subject to burst errors and compares three correction schemes:

| Scheme | Configuration | Correction Capability |
|--------|---------------|----------------------|
| Single | RS(544,514) | Up to 15 symbol errors anywhere |
| 3-way Interleave | 3 × RS codes | 5 symbols per interleave (15 total, distributed) |
| 5-way Interleave | 5 × RS codes | 3 symbols per interleave (15 total, distributed) |

## Error Model

- **p**: Probability of a burst starting at any bit position
- **q**: Probability that a burst continues to the next bit (geometric extension)

Burst starts are Poisson-distributed with λ = p × 5440 bits.

## Usage

```bash
pip install -r requirements.txt
python flit_sim.py
```

## Simulation Parameters

- **P sweep**: 10 values from 1/250 (4×10⁻³) halving each step
- **Q values**: 0.7, 0.5, 0.3, 0.2, 0.15, 0.1
- **Trials**: 10,000,000 per (p, q) combination

## Output

1. **poisson_sample.png** - Histogram showing Poisson distribution of burst counts per flit
2. **failure_rates.png** - Log-log plot of failure rates vs. p for all schemes and q values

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
