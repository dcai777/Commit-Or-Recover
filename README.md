# Seeing but Not Stopping: Collision Analysis and Runtime Intervention for End-to-End Driving Policies

CMPE 249 Intelligent Autonomous Systems, San José State University, Fall 2026 · Team: Daniel Cai, Hassaan Muzammil, Nhi Nguyen

**Paper:** [paper/main.tex](paper/main.tex) · **Bench2Drive logs (TF++ and DriveTransformer):** [Google Drive](https://drive.google.com/drive/folders/1wpFGsNN5nvYdgsQoSS7e0hlvUOUxs5YJ?usp=sharing)

The project started as "Commit or Recover", a temporal-instability monitor for TransFuser++. The repository name stays; the research question changed with the evidence (see [Negative results](#negative-results)).

## Research question and claim

**Why do frozen end-to-end driving policies collide, which of their outputs warn of a collision, and does acting on that warning prevent collisions in closed loop?**

We study two frozen policies with different architectures, **TransFuser++ (TF++)** and **DriveTransformer-Large**, on all 220 Bench2Drive routes in CARLA 0.9.15.

**Claim:** both policies mostly crash by *confident commitment*. They detect the actor they later hit and do not stop in time. The signal that warns of a crash is the policy's planned path checked against its own detected boxes, not output instability or confidence. Acting on that signal live prevents collisions that random braking at the same rate does not.

## Main results

Protocol: every TF++ vs DriveTransformer comparison uses one run per route with **traffic seed 100** for both policies. TF++ has two more seeds (200, 300); those runs are supporting evidence and the training data for the closed-loop monitor.

| Step | Result | TF++ (seed 100) | DriveTransformer (seed 100) |
|---|---|---|---|
| 1. Bench2Drive runs | Driving score | 78.8 | 63.8 |
| | Routes ending in a collision | 56 / 219 (26%) | 117 / 220 (53%) |
| 2. Collision analysis | Struck actor detected, policy did not stop in time | **86%** (48 / 56) | **67%** (78 / 117) |
| | Struck actor never detected | 2% (1) | 14% (16) |
| 3. Monitor (2 false alarms / min) | Collisions warned ≥ 1 s ahead: speed only | 9% | 8% |
| | + policy outputs | 39% | 20% |
| | + plan vs own boxes | **54%** | **30%** |
| | Gain from boxes (95% route-bootstrap CI) | +14 [+2, +28] | +10 [+2, +19] |
| 4. Closed loop (TF++ only, 3 seeds × 220 routes) | Routes with a collision, no monitor → monitor | 29.7% → **24.5%** (−5.2 [−8.9, −1.4]) | not run (needs GPU) |
| | Random braking at the same rate | 30.0% (+0.3 [−2.6, +3.2]) | |
| | Ground-truth oracle | 17.0%; the monitor captures 40% [14%, 67%] of its reduction | |
| | Cost: extra deadlocks | +3.5 points [+1.8, +5.5] | |

Feature ablation (step 3): removing the *plan vs own boxes* group lowers AUROC by 0.057 (TF++) and 0.084 (DriveTransformer); removing any other group changes it by at most 0.012. TF++ 3-seed monitor (197 failures), as supporting evidence: 19% → 33% → 43% warned ≥ 1 s.

### Figures

**Why they crash.** Both policies mostly hit an actor they had already detected (red shades).

![Collision mechanism for TF++ and DriveTransformer](paper/figures/fig_mechanism.png)

**Which outputs warn.** Only removing the *plan vs own boxes* features clearly hurts the monitor, for both policies.

![Feature-group ablation](paper/figures/fig_feature_groups.png)

**Closed loop (TF++).** The monitor lowers collisions in every seed (dots); random braking at the same rate does not. The cost is more deadlocks.

![Closed-loop collisions and deadlocks](paper/figures/fig_closed_loop.png)

### Videos

Each video replays one route under several conditions, stacked and in sync, with the monitor's risk, the true time to collision and any collision drawn on top. Click a thumbnail to open the video; all six are described in [docs/closed_loop/videos/](docs/closed_loop/videos/README.md).

| Left turn into traffic (route 28330) | Merge into slow traffic (route 26408) |
|---|---|
| [![route 28330](docs/closed_loop/videos/route_28330_left_turn_crash_avoided.jpg)](docs/closed_loop/videos/route_28330_left_turn_crash_avoided.mp4) | [![route 26408](docs/closed_loop/videos/route_26408_merge_crash_avoided.jpg)](docs/closed_loop/videos/route_26408_merge_crash_avoided.mp4) |
| No monitor and random braking crash; our monitor slows the car and it turns after the traffic passes. Same outcome in all 3 seeds. | No monitor and random braking crash; the monitor and the oracle avoid the crash. |

### Negative results

- **Temporal instability is not a crash signal.** Junction crashes vs successful junction turns (TF++, seed 100): path disagreement AUROC 0.28, steering variation 0.15, end-point jitter 0.04 (below 0.5 = higher during *successful* turns). Plan vs own boxes: 0.80.
- **Confidence adds nothing.** TF++'s target-speed entropy and margin do not improve the monitor; DriveTransformer has no speed distribution.
- A GRU over 3 s of raw outputs, history longer than 1 s, per-context thresholds and hard "box near the plan" gates did not help.
- About half of the monitor's "false" alarms are near-misses (TF++, 3 seeds: 43% → 58% warned ≥ 1 s when they count as justified).
- An 88-route, one-seed closed-loop pilot showed the monitor ≈ random braking; the full 3-seed run shows a clear difference.

## Repository structure

| Path | Content |
|---|---|
| `paper/` | `main.tex`, `references.bib`, `make_figures.py`, vector figures in `figures/`, and the result files behind every number in `data/` |
| `src/` | Collision analysis, monitors, ablation and bootstrap (see the table below) |
| `analysis/` | 3-seed dataset, near-miss analysis, live-monitor training and closed-loop evaluation ([analysis/README.md](analysis/README.md)) |
| `carla_garage/` | TF++ code with our logging and live-monitor hook (`team_code/sensor_agent.py`) |
| `scripts/` | Route runners, HPC jobs (`scripts/hpc/run_cl.sh` runs one closed-loop condition), oracle and video tools |
| `docs/` | Index ([docs/README.md](docs/README.md)), setup guide, research log, DriveTransformer report, closed-loop outputs and videos ([docs/closed_loop/](docs/closed_loop/)) |
| `notebooks/` | Exploratory TF++ perception, planning and control analysis |
| `results/` | Run logs and analysis outputs (git-ignored: too large; download from [Google Drive](https://drive.google.com/drive/folders/1wpFGsNN5nvYdgsQoSS7e0hlvUOUxs5YJ?usp=sharing); the files the paper uses are copied to `paper/data/`) |

## Setup

1. CARLA 0.9.15, the Python environment and the pretrained TF++ checkpoints: follow [docs/setup.md](docs/setup.md).
2. DriveTransformer: the public DriveTransformer-Large checkpoint run through the Bench2Drive leaderboard, with the same logging (schema v3; fields in [docs/drivetransformer_analysis.md](docs/drivetransformer_analysis.md)).
3. The analysis runs on CPU with [uv](https://docs.astral.sh/uv/). Every analysis command below uses:

```bash
UV="uv run --no-project --with numpy --with pandas --with scikit-learn --with pyarrow --with matplotlib"
```

## Reproducing the paper

### 1. Bench2Drive runs (GPU)

To skip this step, download the logged runs for both policies from [Google Drive](https://drive.google.com/drive/folders/1wpFGsNN5nvYdgsQoSS7e0hlvUOUxs5YJ?usp=sharing) and place them under `results/`.


TF++ on all 220 routes with logging: [docs/setup.md](docs/setup.md) sections 8–10 and `scripts/run_scene_logging.sh`. Logs go to `results/bench2drive_tf++/` and `results/bench2drive_drivetransformer/` (`logs/<route>/`, `checkpoints/<route>.json`).

### 2–3. Collision analysis, monitor, ablation (CPU, about 30 min in total)

```bash
$UV python src/analyze_failures.py               # TF++ collision analysis      -> results/bench2drive_tf++/analysis/
$UV python src/dt_collision_analysis.py          # DriveTransformer, same code  -> results/bench2drive_drivetransformer/analysis/
$UV python src/tfpp_monitor_seed100.py          # TF++ monitor, seed 100       -> results/bench2drive_tf++/early_warning/monitor_seed100/
$UV python src/dt_monitor.py                    # DriveTransformer monitor     -> results/bench2drive_drivetransformer/early_warning/monitor/
$UV python src/feature_groups.py                # feature-group ablation       -> results/feature_groups.csv
$UV python src/bootstrap_boxes_seed100.py       # boxes vs no boxes, CIs       -> results/bootstrap_boxes_seed100.csv
```

### 4. Closed loop (HPC, TF++)

Freeze the per-fold monitors and thresholds (`analysis/train_online_monitor.py`), run each condition with `scripts/hpc/run_cl.sh <c0|c1|c3|c3brake|c5|c6> <seed> all`, then pool with `analysis/closed_loop_final.py`. Full steps: [analysis/README.md](analysis/README.md#closed-loop-evaluation-finding-8). Outputs: [docs/closed_loop/](docs/closed_loop/).

### Paper

```bash
$UV python paper/make_figures.py   # vector PDFs in paper/figures/, read from paper/data/ and docs/closed_loop/
```

Compile `paper/` with pdfLaTeX + BibTeX (for example, upload the folder to Overleaf). It uses the IEEE conference template (`IEEEtran`).

### Where each number comes from

| Paper result | Code | Result file |
|---|---|---|
| Table 2, Fig. 2: driving results, collision mechanisms | `src/analyze_failures.py`, `src/dt_collision_analysis.py` | `paper/data/*_collision_summary.json` |
| Table 3: crashes vs successful turns | `src/ew_analysis.py` | `paper/data/tfpp_seed100_safe_vs_failure_auroc.csv` |
| Table 4: monitor, seed 100 | `src/tfpp_monitor_seed100.py`, `src/dt_monitor.py` | `paper/data/*_seed100_monitor_report.json` |
| Table 4: monitor, 3 seeds | `analysis/train_online_monitor.py` | `analysis/data/closed_loop/monitor_offline_report.json` |
| Fig. 3: feature-group ablation | `src/feature_groups.py` | `paper/data/feature_groups.csv` |
| Boxes vs no boxes CIs | `src/bootstrap_boxes_seed100.py` | `paper/data/bootstrap_boxes_seed100.csv` |
| Near-miss analysis | `analysis/near_miss_eval.py` | [docs/research_log.md](docs/research_log.md) Finding 7 |
| Table 5, Fig. 4: closed loop | `src/online_monitor.py`, `analysis/closed_loop_final.py` | `docs/closed_loop/means.csv`, `diffs.csv`, `per_seed_collision.csv` |

## Earlier documents

The research log ([docs/research_log.md](docs/research_log.md)) and the slide deck in `docs/` were written before the final analysis. Some of their numbers differ from the paper, for example the manual TF++ attribution of "64% planning failures". The paper and this README use one automatic analysis, applied identically to both policies.
