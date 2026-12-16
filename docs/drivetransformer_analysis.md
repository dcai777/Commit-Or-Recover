# DriveTransformer on Bench2Drive: collision analysis and offline monitor

Commit or Recover · CMPE249 · DriveTransformer-Large, Bench2Drive 220, traffic seed 100 · analysed 2026-12-15

This report repeats the TF++ study on a second, architecturally different policy: DriveTransformer (ICLR'25). It asks two questions:

1. **Does DriveTransformer crash for the same reason as TF++?** TF++ usually sees the actor it hits and commits to the manoeuvre anyway.
2. **Does the TF++ monitor recipe transfer?** The recipe is a model on the policy's own outputs plus its plan checked against its own detected boxes.

| Step | TF++ | DriveTransformer | Section |
|---|---|---|---|
| 1. Bench2Drive routes (220, logged) | Done | Done | [2](#2-what-ran) |
| 2. Collision analysis | Done | Done | [3](#3-collision-analysis) |
| 3. Offline monitor (GBDT) | Done | Done | [4](#4-offline-monitor) |
| 4. Closed-loop eval with monitor, effect on collisions | Done | **Not done** | [6](#6-not-done-closed-loop-evaluation) |

Closed-loop evaluation (step 4) was **not** run. It needs a GPU to run CARLA and DriveTransformer live, and none is available locally.

## 1. Summary

| | TF++ (seed 100) | DriveTransformer (seed 100) |
|---|---|---|
| Driving score | 78.8 | **63.8** |
| Route completion | 99.3% | 93.6% |
| Failed routes | 61 / 219 (28%) | **121 / 220 (55%)** |
| Routes ending in a collision | 56 | **117 (53%)** |
| Struck actor detected 1 s before impact | 91% | 79% |
| Monitor: collisions warned ≥ 1 s ahead, 2 false alarms/min (same 63 features) | 54% | **30%** |

- **DriveTransformer is a weaker driver.** It crashes on about twice as many routes as TF++.
- **The main failure is the same: it detects the actor and commits anyway.** In 60 of the 117 collisions (51%), it had boxed the struck actor and did not react in time. It reacted too late in a further 18 (15%).
- **It also misses more actors.** 16 collisions (14%) are perception misses, compared with 1 for TF++.
- **The monitor recipe transfers.** Checking the plan against the policy's own boxes is again the strongest signal. It lifts early warning from 20% to 30% at 2 false alarms per minute (TF++, same recipe and seed: 39% to 54%). The absolute numbers are lower than TF++'s, for the reasons in [Section 5](#5-caveats).

## 2. What ran

| | |
|---|---|
| Policy | Frozen DriveTransformer-Large, CARLA, Bench2Drive leaderboard |
| Routes | All 220 Bench2Drive routes, one run each, traffic seed 100 |
| Logged | 185,878 steps at 20 Hz (schema v3). New inference every other tick; held predictions are flagged |
| Outcome statuses | 186 Completed, 16 blocked, 15 tick-runtime failures, 3 route deviations |
| Data | `results/bench2drive_drivetransformer/` (same layout as `results/bench2drive_tf++/`; original archive files in `meta/`) |

## 3. Collision analysis

Method: the TF++ categorisation in `src/analyze_failures.py` was run **unchanged**. The script `src/dt_collision_analysis.py` converts each DriveTransformer record into the fields that code reads. Every failure route has a timed collision except 4 off-route failures.

### Failure mechanism (117 collisions)

| Mechanism | Count | Share | TF++ share |
|---|---|---|---|
| Detected, no timely reaction (committed) | 60 | 51% | 59% |
| Detected, reacted too late | 18 | 15% | 27% |
| Perception miss | 16 | 14% | 2% |
| Static object | 12 | 10% | 9% |
| Struck by another vehicle (ego slow or hit from behind) | 11 | 9% | 4% |

The struck actor had been detected 1 s before impact in 91 of 115 checkable cases (79%).

### Collision geometry and manoeuvre

| Geometry | Count | | Manoeuvre | Count |
|---|---|---|---|---|
| Side-swipe (same direction) | 29 | | Follow lane | 65 |
| Head-on (oncoming) | 28 | | Junction left turn | 20 |
| Rear-end into vehicle ahead | 18 | | Junction right turn | 16 |
| Crossing / turning conflict | 12 | | Junction straight | 14 |
| Static object | 12 | | Lane change | 2 |
| Other (slow, rear-ended, pedestrian, cyclist) | 18 | | | |

### By scenario family

| Family | Routes | Collisions | Driving score |
|---|---|---|---|
| Junction | 75 | 43 (57%) | 61.5 |
| Obstacle detour | 50 | 33 (66%) | 55.7 |
| Lane merge | 40 | 17 (43%) | 71.4 |
| VRU crossing | 25 | 15 (60%) | 55.4 |
| Cut-in / hazard | 30 | 9 (30%) | 79.7 |

The commit failures cluster where they did for TF++: junctions (22), obstacle detours (18) and lane merges (10).

## 4. Offline monitor

Method: `src/dt_monitor.py` follows `analysis/train_online_monitor.py`:

- **Same feature code:** `build_dataset.step_features`, `monitor_fp.add_intent_features` and `online_monitor.BoxStream`.
- **Same model:** HistGradientBoosting with the same parameters.
- **Same evaluation:** route-grouped 5-fold CV, label = collision within 3 s, moving steps only (> 2 m/s), and an EMA-smoothed score (span 10).
- **Thresholds:** set to 1 and 2 false-alarm onsets per minute of normal moving driving.

The data has 53,627 moving steps (5,995 positive) from 216 routes, with 116 collisions evaluated.

| Monitor | Features | AUROC | Warned ≥ 1 s @ 1/min | Warned ≥ 1 s @ 2/min | Warned ≥ 2 s @ 2/min |
|---|---|---|---|---|---|
| Speed only | 1 | 0.60 | 3% | 8% | 5% |
| Outputs + intent + map | 50 | 0.69 | 13% | 20% | 14% |
| **+ plan vs own boxes** | 63 | **0.78** | **21%** | **30%** | **16%** |

TF++ seed 100 with the identical recipe and features (`src/tfpp_monitor_seed100.py`): AUROC 0.64 → 0.79 → 0.84; warned ≥ 1 s at 2/min 9% → 39% → 54%. Gain from boxes (paired route bootstrap, `src/bootstrap_boxes_seed100.py`): TF++ +14 points [+2, +28], DriveTransformer +10 [+2, +19]. TF++ over 3 seeds (197 failures, 67 features incl. target point and map): 19% → 33% → 43%. The ordering and the gain from boxes match in every setting.

## 5. Caveats

- **One seed.** 116 collisions, against 3 seeds and 197 failures for TF++. Differences of about 10 points are within noise.
- **Missing inputs.**
  - DriveTransformer has no target-speed distribution, so the confidence features (entropy, margin, JS divergence) are constant.
  - Its planned speed is taken as the distance to the 1 s point of its fixed-time path (30 points, 0.1 s apart, verified against actual motion).
  - The target point is not logged in the ego frame, and map context (junction, lane width) is not logged, so those features are left out.
- **Box adapter.**
  - Detections count only when the box's confidence score is at least 0.3.
  - Vehicles, vans, trucks and bicycles map to TF++'s vehicle class, and pedestrians to its walker class. Signs, cones and lights are dropped.
  - Held predictions are moved into the current ego frame. Changing the 0.3 threshold would shift the perception-miss count.
- **Less moving time.** DriveTransformer spends much of each route slow or stopped (3,907 minimum-speed infractions), so it has fewer moving steps to learn from.

## 6. Not done: closed-loop evaluation

Running the monitor live (conditions C0 / C3 / C5 / C6 as for TF++) needs CARLA plus DriveTransformer inference on a GPU. Next steps when GPU or HPC time is available:

1. Freeze per-fold models and thresholds for DriveTransformer. This is the `train_online_monitor.py` step, and it runs on CPU.
2. Add the monitor hook to the DriveTransformer agent, as in TF++'s `sensor_agent.py`.
3. Run C0, C3, C5 and C6 × 3 seeds on the HPC (`scripts/hpc/run_cl.sh` pattern), then pool the results with `closed_loop_final.py`.

## 7. Reproduce

CPU only. From the repo root:

```bash
python3 src/dt_collision_analysis.py                      # about 12 min -> results/bench2drive_drivetransformer/analysis/
uv run --no-project --with numpy --with pandas --with scikit-learn --with pyarrow --with matplotlib \
  python src/dt_monitor.py                                # about 5 min  -> results/bench2drive_drivetransformer/early_warning/monitor/
```

Outputs:
- `analysis/summary.json` and `analysis/failures.csv`: per-collision categories.
- `early_warning/monitor/monitor_report.json`, `steps.parquet` and `oof_ema.parquet`.

`results/` is git-ignored, so the data and outputs are not in the repository.
