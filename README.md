# Beat the Slime Mould Entry

Deterministic railway network optimizer for Taskmarket bounty `TSK-SKT97R2S`.

## Run

```bash
python entry.py city.json network.json
```

Only `entry.py` is required at runtime (`numpy` and `scipy` only; no random seeds, no external data, no network calls, no writes other than `network.json`).

## Method

1. **2-edge-connected backbone (`cut_off_share == 0.0000`):** Generates multiple valid 2-edge-connected candidate graphs connecting all peaks within `TARGET_DETOUR = 1.345` (population-aware Delaunay triangulation pruned by length-saved per detour-increase ratio with 1-for-1 swaps, planarized Delaunay + PCA cross + 2-opt TSP with Weiszfeld Steiner smoothing, and a 2-opt TSP fallback) and keeps the shortest valid network.
2. **Population-coverage feeders (peak-free spurs keep `cut_off_share == 0.0000`):** Computes an adaptive coverage target from the share of people in cells with at least 1,000 people/km2 (clamped to `[0.66, 0.795]`), bows long backbone edges gently toward dense uncovered cells when detour stays within budget, and grows edge-branched feeder spurs with perpendicular offsets (`0, +0.72, -0.72 km`) stopping `0.96 km` short of target centers.

## Practice Scores (`score.py --run entry.py`)

| City | Score | Yours (km) | Real (km) | People near | Detour | Cut off |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Berlin | 49.2 | 453 | 922 | 0.793 (real 0.642) | 1.369 (real 1.498) | 0.000 (real 0.035) |
| Madrid | 63.8 | 453 | 710 | 0.795 (real 0.734) | 1.339 (real 1.454) | 0.000 (real 0.128) |
| Seoul | 60.1 | 661 | 1101 | 0.795 (real 0.725) | 1.349 (real 1.422) | 0.000 (real 0.048) |
| Vienna | 68.4 | 416 | 609 | 0.746 (real 0.680) | 1.344 (real 1.596) | 0.000 (real 0.271) |
| Warsaw | 98.1 | 413 | 421 | 0.660 (real 0.509) | 1.320 (real 1.586) | 0.000 (real 0.385) |
| **Average** | **67.9** | | | | | **5 of 5 beaten** |

Baseline slime mould (`blob.py`): 129.5.
