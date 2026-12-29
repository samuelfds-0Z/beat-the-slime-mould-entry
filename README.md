# Beat the Slime Mould Entry

Deterministic railway network optimizer for Taskmarket bounty `TSK-SKT97R2S`.

## Run

```bash
python entry.py city.json network.json
```

Only `entry.py` is required at runtime (`numpy` and `scipy` only; no random seeds, no external data, no network calls, no writes other than `network.json`).

## Method (v4)

1. **Multi-start 2-edge-connected backbone (`cut_off_share == 0.0000`):** Optimizes four diverse starts within `TARGET_DETOUR = 1.345` (Delaunay, population-aware Delaunay with `alpha = 200`, 2-opt TSP tour, and MST) using ratio reverse-delete, 2-opt cycle edge flips, validated 1-for-1 bridge-closing swaps, and perpendicular T-junction edge shortening, then picks the candidate minimizing `backbone_km - 200 * bb_near`.
2. **Population-coverage feeders (peak-free spurs keep `cut_off_share == 0.0000`):** Computes an adaptive coverage target from the share of people in cells with at least 1,000 people/km2 (clamped to `[0.66, 0.795]`), grows edge-branched feeder spurs with 5 perpendicular offsets (`0, +0.45, -0.45, +0.85, -0.85 km`) stopping `0.96 km` short of target centers, then post-polishes with exact redundant leaf pruning, exact leaf-tip retraction to `COVER_R`, and safe sibling leaf V-merging.

## Practice Scores (`score.py --run entry.py`)

| City | Score | Yours (km) | Real (km) | People near | Detour | Cut off | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Berlin | 46.5 | 428 | 922 | 0.792 (real 0.642) | 1.335 (real 1.498) | 0.000 (real 0.035) | 54s |
| Madrid | 61.7 | 438 | 710 | 0.795 (real 0.734) | 1.324 (real 1.454) | 0.000 (real 0.128) | 38s |
| Seoul | 57.4 | 632 | 1101 | 0.795 (real 0.725) | 1.345 (real 1.422) | 0.000 (real 0.048) | 63s |
| Vienna | 67.6 | 411 | 609 | 0.746 (real 0.680) | 1.341 (real 1.596) | 0.000 (real 0.271) | 22s |
| Warsaw | 96.6 | 407 | 421 | 0.660 (real 0.509) | 1.339 (real 1.586) | 0.000 (real 0.385) | 24s |
| **Average** | **66.0** | | | | | **5 of 5 beaten** | |

Progression: slime mould (`blob.py`) `129.5` -> v2 `73.5` -> v3 `67.9` -> v4 `66.0`.
