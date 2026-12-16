# analysis/

Scripts behind Finding 7 (near-misses) in [docs/research_log.md](../docs/research_log.md). Data: 220 Bench2Drive routes × traffic seeds 100/200/300, schema-v2 logs in `carla_garage/results/all_boxes_seed{100,200,300}`.

| Step | Script | Output |
|---|---|---|
| 1. Per-step dataset (TF++ outputs, temporal features, labels) | `build_dataset.py RUN_DIR ... --out DATA` | `steps.parquet`, `events.parquet`, `routes.parquet` |
| 2. Box geometry per step (reuses `src/ew_analysis.extract_route`) | `box_features.py RUN_DIR ... --out DATA/box_steps.parquet` | intent-aware geometry, plus GT versions for evaluation |
| 3. Monitors + alarm smoothing + false-alarm breakdown | `monitor_fp.py --data DATA --box-features DATA/box_steps.parquet` | `DATA/monitor_fp/` (out-of-fold scores, results) |
| 4. Boxes vs no boxes, paired route bootstrap | `bootstrap_boxes.py --data DATA` | `bootstrap_*.csv` |
| 5. Near-miss-aware evaluation | `near_miss_eval.py --data DATA --ttc 1.5` | `near_miss_*.csv` |
| 6. Figures f7a / f7b | `near_miss_figures.py --data DATA` | `DATA/figures/` |

Negative-result checks: `context_thresholds.py` (per-context thresholds), `path_features.py` + `monitor_fp.py --path-features` (speed-normalised features).

Run from the repo root with `PYTHONPATH=analysis`. Ground truth (`gt_*`, `privileged`) is used only for labels and evaluation, never as monitor input.

**Logging dependency:** `build_dataset.py` also reads a top-level `carla_frame`, a `privileged` block per step and an `events_<route>.json` file per route. These come from `sensor_agent.py` and the statistics managers (`statistics_manager_local.py`, Bench2Drive `statistics_manager.py`).

## Closed-loop evaluation (Finding 8)

The live monitor is `src/online_monitor.py`, called from `SensorAgent.run_step` when `MONITOR_MODE` is set (see `scripts/hpc/run_cl.sh` for every condition's settings). The agent logs TF++'s own command as `steer`/`throttle`/`brake` (what the monitor sees, as in the offline data) and the command sent to CARLA as `applied_*`.

| Step | Script | Output |
|---|---|---|
| 1. Freeze monitors: per-fold models, thresholds at 1 and 2 false alarms/min | `train_online_monitor.py --data DATA --out analysis/data/closed_loop` | `monitor_bundle.pkl` (not tracked; about 12 MB), `monitor_offline_report.json` |
| 2. Parity: live features and scores vs offline on the same logs | `closed_loop_parity.py` | printed report |
| 3. Random-braking rate and duration matched to a C3 run (for C5) | `closed_loop_calib_random.py` | `RANDOM_RATE`, `RANDOM_DUR_S` |
| 4. Run a condition on the HPC (from the repo root on the login node) | `scripts/hpc/run_cl.sh <c0\|c1\|c3\|c3brake\|c5\|c6> <seed> all [sbatch args]` | `carla_garage/results/cl_<cond>_all_seed<N>` |
| 5. Per-seed evaluation vs C0 | `closed_loop_eval.py --base cl_c0_all_seedN --runs cl_c3_all_seedN ... --out OUT` | `OUT/per_route.csv`, `OUT/summary.csv` |
| 6. Pool all conditions and seeds, paired route bootstrap | `closed_loop_final.py` | `analysis/data/closed_loop/final/` (`summary.md`, `means.csv`, `diffs.csv`, ...) |
| 7. PDF report | `make_closed_loop_report.py` (uses styles from `make_report_pdf.py`) | `final/closed_loop_final_report.pdf` |

**Videos.** `scripts/hpc/run_cl_videos.sbatch SEED ATTEMPT cond:route ...` reruns single routes with chase and bird's-eye cameras (`VIDEO_DIR`); `make_cl_videos.py --route R --conds c0 c3 ...` renders per-condition and side-by-side videos with the risk, ground-truth TTC, intervention, near-miss and collision overlay; `find_near_miss_routes.py` ranks routes with a near-miss alarm in every C0 seed and no collision. Selected videos: [docs/closed_loop/videos/](../docs/closed_loop/videos/README.md).

`closed_loop_pool.py` is an earlier pooling script for a subset of conditions. Route groups for the crash/pass split: `data/closed_loop/pilot_routes.json`. Final outputs are copied to [docs/closed_loop/](../docs/closed_loop/).
