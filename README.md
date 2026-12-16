# Plan Against Perception: Runtime Crash Warning for End-to-End Driving

Hassaan Muzammil, Nhi Nguyen, Daniel Cai · MS-CMPE, San José State University, Fall 2026 (CMPE 249)

**Paper:** [Plan_Against_Perception.pdf](paper/Plan_Against_Perception.pdf) ([LaTeX source](paper/Plan_Against_Perception_latex.zip)) · **Video:** [Google Drive](https://drive.google.com/file/d/1J3CEhZn8xbiCHr4Zjw15oXPzaPwLLKz-/view?usp=sharing) · **Bench2Drive logs (TF++ and DriveTransformer):** [Google Drive](https://drive.google.com/drive/folders/1wpFGsNN5nvYdgsQoSS7e0hlvUOUxs5YJ?usp=sharing)

The project started as "Commit or Recover", a temporal-instability monitor for TransFuser++. The repository keeps that name, but the hypothesis was rejected (see [Negative results](#negative-results)).

## Research question and claim

**Can a frozen end-to-end policy's own outputs warn of a collision at least 1 s ahead, and does acting on that warning reduce collisions in closed loop?**

We run two frozen policies with different architectures, **TransFuser++ (TF++)** and **DriveTransformer-Large**, on all 220 Bench2Drive routes in CARLA 0.9.15. Every output is logged, and each collision is classified with the same analysis code.

**Claim:** both policies fail by *confident commitment*. They see the actor they later hit, keep a stable plan, and continue into a gap their own detections show is closing. Plan instability does not mark these crashes. The warning lies in **intent-aware geometry**: the policy's planned path, timed by its planned speed, checked against its own tracked boxes. Acting on that warning live inside TF++ prevents collisions that random braking at the same rate does not.

## Main results

The TF++ vs DriveTransformer comparison uses one run per route with **traffic seed 100**. TF++ was also run with seeds 200 and 300. The offline 3-seed monitor is the one frozen for closed loop, which runs 3 seeds × 220 routes per condition.

| Step | Result | TF++ | DriveTransformer |
|---|---|---|---|
| 1. Bench2Drive runs (seed 100) | Driving score | 78.8 | 63.8 |
| | Routes ending in a collision | 56 / 219 (26%) | 117 / 220 (53%) |
| 2. Why they crash (seed 100) | Struck actor detected, policy did not stop in time | **86%** (48 / 56) | **67%** (78 / 117) |
| | Struck actor never detected | 2% (1) | 14% (16) |
| 3. Offline monitor (seed 100, 63 features, 2 false alarms / min) | Warned ≥ 1 s: policy outputs → + own boxes | 39% → **54%** | 20% → **30%** |
| | AUROC: policy outputs → + own boxes | 0.79 → **0.84** | 0.69 → **0.78** |
| | Gain from boxes, warned ≥ 1 s (95% CI) | +14 [+2, +28] | +10 [+2, +19] |
| 3. Offline monitor (TF++, 3 seeds, 197 failures, 67 features) | Warned ≥ 1 s: outputs → + own boxes → + GT boxes (privileged) | 33% → **43%** → 45% | |
| 4. Closed loop (TF++, 3 seeds × 220 routes) | Collision rate: no monitor → monitor | 29.7% → **24.5%** (−5.2 [−8.9, −1.4]) | not run (needs GPU) |
| | Random braking at the same rate | 30.0% (+0.3 [−2.6, +3.2]) | |
| | Ground-truth oracle | 17.0%; the monitor captures 40% [14, 67] of its reduction | |
| | Cost | +3.5 points of deadlocks [+1.8, +5.5] | |

Further results from the paper:

- **TF++ attribution (seed 100).** Of TF++'s 61 failures, 64% are planning failures: 41% with the conflict visible in the plan at least 1 s ahead, and 23% only in the last second. 10% are perception, 7% control, 8% mixed and 11% external. TF++ detects moving vehicles within 15 m with 98.8% recall (low occlusion), but pedestrians with only 38.2%.
- **Feature ablation (seed 100).** Removing intent-aware geometry lowers AUROC by 0.057 (TF++) and 0.084 (DriveTransformer). Removing any other feature group changes it by at most 0.012.
- **Near-misses (TF++, 3 seeds).** About half of the "false" alarms happened while TF++'s plan was on a real collision course. Counting them as justified, the monitor warns of 58% of failures.
- **Closed loop.**
  - On the 44 routes that crashed in every earlier run, the collision rate falls from 92% to 67%.
  - 56% of the monitor's interventions happen during a real hazard, against 18% for random braking.
  - Capping the speed and braking hard give the same result.

### Figures

**Why they crash.** Both policies mostly hit an actor they had already detected (red shades).

![Collision mechanism for TF++ and DriveTransformer](docs/figures/fig_mechanism.png)

**Which outputs warn.** Only removing intent-aware geometry (plan vs own boxes) clearly hurts the monitor, for both policies.

![Feature-group ablation](docs/figures/fig_feature_groups.png)

**Closed loop (TF++).** The monitor lowers collisions in every seed (dots); random braking at the same rate does not. The cost is more deadlocks.

![Closed-loop collisions and deadlocks](docs/figures/fig_closed_loop.png)

### Videos

Each video replays one route under several conditions, stacked and in sync. The monitor's risk, the true time to collision and any collision are drawn on top. Click a thumbnail to open the video. All six videos are described in [docs/closed_loop/videos/](docs/closed_loop/videos/README.md).

| Unprotected left turn (route 28330) | Merge into slow traffic (route 26408) |
|---|---|
| [![route 28330](docs/closed_loop/videos/route_28330_left_turn_crash_avoided.jpg)](docs/closed_loop/videos/route_28330_left_turn_crash_avoided.mp4) | [![route 26408](docs/closed_loop/videos/route_26408_merge_crash_avoided.jpg)](docs/closed_loop/videos/route_26408_merge_crash_avoided.mp4) |
| Without the monitor, TF++ collides in all 3 seeds. With it, the monitor fires about 2 s earlier, the car slows to about 32 km/h and turns after the oncoming traffic passes. | No monitor and random braking crash; the monitor and the oracle avoid the crash. |

### Negative results

- **Instability is not the signal.** On TF++ junction crashes vs successful junction turns (seed 100), path disagreement scores AUROC 0.28, steering variation 0.15 and end-point jitter 0.04. Below 0.5 means successful turns are *less* stable than crashes. Intent-aware geometry scores 0.80.
- **Confidence carries little warning.** TF++'s speed-distribution entropy is lower, not higher, before failures, and removing the confidence features changes nothing. DriveTransformer exposes no confidence.
- **Direct false-alarm fixes stall.** Per-context thresholds, hard "box near the plan" gates and speed-normalised features gave no gain once intent-aware geometry was an input.
- **Sequence models did not help.** On the one-seed design runs, a GRU over 3 s of outputs did not beat current-frame geometry. History helps only up to 0.5–1 s.
- **The offline alarm rate does not carry over exactly.** The threshold is set at 2 false alarms per minute offline, but the live monitor intervenes 4.9 times per minute.
- **Small samples mislead.** An 88-route, one-seed pilot showed the monitor no better than random braking. The full 3-seed run separates them.

## Repository structure

| Path | Content |
|---|---|
| `paper/` | Final paper (PDF and LaTeX source), the video, and in `data/` the result files behind the paper's numbers |
| `src/` | Collision analysis, perception, planning and control analysis, monitors, ablation and bootstrap |
| `analysis/` | 3-seed dataset, near-miss analysis, live-monitor training and closed-loop evaluation ([analysis/README.md](analysis/README.md)) |
| `notebooks/` | Notebooks that run the TF++ attribution, perception, control and design-ablation analyses ([notebooks/README.md](notebooks/README.md)) |
| `carla_garage/` | TF++ code with our logging and live-monitor hook (`team_code/sensor_agent.py`) |
| `scripts/` | Route runners, HPC jobs (`scripts/hpc/run_cl.sh` runs one closed-loop condition), oracle and video tools, README figures (`make_readme_figures.py`) |
| `docs/` | Index ([docs/README.md](docs/README.md)), setup guide, research log, DriveTransformer report, closed-loop outputs and videos ([docs/closed_loop/](docs/closed_loop/)) |
| `results/` | Run logs and analysis outputs (git-ignored because they are too large; download them from [Google Drive](https://drive.google.com/drive/folders/1wpFGsNN5nvYdgsQoSS7e0hlvUOUxs5YJ?usp=sharing)) |

## Setup

1. Set up CARLA 0.9.15, the Python environment and the pretrained TF++ checkpoint (`model_0030_0`) by following [docs/setup.md](docs/setup.md).
2. For DriveTransformer, run the public DriveTransformer-Large checkpoint through the Bench2Drive leaderboard with the same logging (schema v3; fields in [docs/drivetransformer_analysis.md](docs/drivetransformer_analysis.md)).
3. The analysis runs on CPU with [uv](https://docs.astral.sh/uv/). Every analysis command below uses:

```bash
UV="uv run --no-project --with numpy --with pandas --with scikit-learn --with pyarrow --with matplotlib"
```

## Reproducing the paper

### 1. Bench2Drive runs (GPU)

To skip this step, download the logged runs for both policies from [Google Drive](https://drive.google.com/drive/folders/1wpFGsNN5nvYdgsQoSS7e0hlvUOUxs5YJ?usp=sharing) and place them under `results/`.

To log TF++ on all 220 routes yourself, follow sections 8–10 of [docs/setup.md](docs/setup.md) and run `scripts/run_scene_logging.sh`. Logs go to `results/bench2drive_tf++/` and `results/bench2drive_drivetransformer/` (`logs/<route>/`, `checkpoints/<route>.json`).

### 2. Why the policies crash (CPU)

```bash
$UV python src/analyze_failures.py               # TF++ collision mechanism     -> results/bench2drive_tf++/analysis/
$UV python src/dt_collision_analysis.py          # DriveTransformer, same code  -> results/bench2drive_drivetransformer/analysis/
```

The TF++ attribution and the perception, planning and control checks are run from `notebooks/failure_attribution.ipynb`, `perception_analysis.ipynb`, `planning_analysis.ipynb` and `control_analysis.ipynb`.

### 3. Offline monitor (CPU, about 30 min)

```bash
$UV python src/tfpp_monitor_seed100.py          # TF++ monitor, seed 100       -> results/bench2drive_tf++/early_warning/monitor_seed100/
$UV python src/dt_monitor.py                    # DriveTransformer monitor     -> results/bench2drive_drivetransformer/early_warning/monitor/
$UV python src/feature_groups.py                # feature-group ablation       -> results/feature_groups.csv
$UV python src/bootstrap_boxes_seed100.py       # boxes vs no boxes, CIs       -> results/bootstrap_boxes_seed100.csv
```

The 3-seed monitor and the near-miss analysis follow [analysis/README.md](analysis/README.md). The design ablations (history length, model class, GRU) are in `notebooks/ablations.ipynb` and `notebooks/gru_collision_monitor.ipynb`.

### 4. Closed loop (HPC, TF++)

1. Freeze the per-fold monitors and thresholds with `analysis/train_online_monitor.py`.
2. Run each condition with `scripts/hpc/run_cl.sh <c0|c5|c3|c3brake|c6> <seed> all`.
3. Pool the runs with `analysis/closed_loop_final.py`.

Full steps are in [analysis/README.md](analysis/README.md#closed-loop-evaluation-finding-8), and the outputs are in [docs/closed_loop/](docs/closed_loop/).

### Where each number comes from

| Paper result | Code | Result file |
|---|---|---|
| Table I, Fig. 2, Table II: Bench2Drive results, collision mechanism, geometry | `src/analyze_failures.py`, `src/dt_collision_analysis.py` | `paper/data/*_collision_summary.json` |
| Fig. 3: TF++ attribution | `notebooks/failure_attribution.ipynb` (`src/pce_analysis.py`) | `paper/data/tfpp_seed100_failure_attribution.csv` |
| Fig. 4, plan-vs-boxes 52% vs CTRV 22% | `src/pce_analysis.py` | `paper/data/tfpp_seed100_C2_retrospective_conflict.csv`, `tfpp_seed100_C3_conflict_onset.csv`, `tfpp_seed100_collided_actor_detection.csv` |
| Perception recall, localisation; control tracking | `notebooks/perception_analysis.ipynb`, `notebooks/control_analysis.ipynb` | `paper/data/tfpp_seed100_recall_slices.csv`, `recall_by_category.csv`, `localisation.csv`, `control_per_collision.csv` |
| Table III: crashes vs successful turns | `src/ew_analysis.py` | `paper/data/tfpp_seed100_safe_vs_failure_auroc.csv` |
| Table IV: monitor on both policies | `src/tfpp_monitor_seed100.py`, `src/dt_monitor.py` | `paper/data/*_seed100_monitor_report.json` |
| Fig. 5: feature-group ablation; boxes CIs | `src/feature_groups.py`, `src/bootstrap_boxes_seed100.py` | `paper/data/feature_groups.csv`, `bootstrap_boxes_seed100.csv` |
| Tables V–VI, Figs. 6–7: 3-seed monitor, budgets, near-misses | `analysis/train_online_monitor.py`, `analysis/near_miss_eval.py` | `analysis/data/closed_loop/monitor_offline_report.json`, [docs/research_log.md](docs/research_log.md) Finding 7 |
| Tables VII–VIII: history length, model class | `notebooks/ablations.ipynb` (`src/fg_analysis.py`) | `paper/data/tfpp_seed100_G1_history_length.csv`, `tfpp_seed100_G5_representation.csv` |
| Tables IX–X, Figs. 8–10: closed loop | `src/online_monitor.py`, `analysis/closed_loop_final.py` | `docs/closed_loop/means.csv`, `diffs.csv`, `per_seed_collision.csv` |

## Earlier documents

The research log ([docs/research_log.md](docs/research_log.md)) and the slide deck were written before the final paper. Where their numbers or framing differ, the final paper and this README are authoritative.
