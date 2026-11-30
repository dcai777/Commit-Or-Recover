#!/bin/bash
# Submit one closed-loop condition (docs/closed_loop_plan.md) as a 2-node run_node.sbatch array.
# Usage: run_cl.sh CONDITION SEED ROUTESET [extra sbatch args...]
#   CONDITION: c0 (shadow) | c1 (speed-only) | c2 (GBDT no boxes) | c3 (GBDT+boxes, cap) |
#              c3brake (GBDT+boxes, hard brake) | c4 (TF++ box-in-front rule) | c5 (random) | c6 (GT oracle)
#   ROUTESET : pilot | all
# c5 needs RANDOM_RATE and RANDOM_DUR_S in the environment (from the matching c3 run).
# Output: carla_garage/results/cl_<CONDITION>_<ROUTESET>_seed<SEED>
set -eu
COND=$1; SEED=$2; SET=$3; shift 3
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
export MONITOR_BUNDLE=${MONITOR_BUNDLE:-${REPO}/analysis/data/closed_loop/monitor_bundle.pkl}
export MONITOR_RATE=${MONITOR_RATE:-2}
export INTERVENTION=cap CAP_FRAC=${CAP_FRAC:-0.5} HOLD_S=${HOLD_S:-1.0} MONITOR_ACT=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case ${COND} in
  c0) export MONITOR_MODE=shadow MONITOR_ACT=0 ;;
  c1) export MONITOR_MODE=speed_only ;;
  c2) export MONITOR_MODE=tfpp+intent+map ;;
  c3) export MONITOR_MODE=tfpp+intent+map+boxes ;;
  c3brake) export MONITOR_MODE=tfpp+intent+map+boxes INTERVENTION=brake ;;
  c4) export MONITOR_MODE=tfpp_bb ;;
  c5) export MONITOR_MODE=random RANDOM_RATE=${RANDOM_RATE:?} RANDOM_DUR_S=${RANDOM_DUR_S:?} RANDOM_SEED=${SEED} ;;
  c6) export MONITOR_MODE=oracle ORACLE_TTC=${ORACLE_TTC:-1.5} ;;
  *) echo "unknown condition ${COND}"; exit 1 ;;
esac
if [ "${SET}" = pilot ]; then
  ONLY=$(python3 -c "import json;d=json.load(open('${REPO}/analysis/data/closed_loop/pilot_routes.json'));print(' '.join(d['crash']+d['pass']))")
  export ONLY
fi
TAG=cl_${COND}_${SET}_seed${SEED}
mkdir -p "${REPO}/carla_garage/results/${TAG}"
env | grep -E '^(MONITOR|INTERVENTION|CAP_FRAC|HOLD_S|RANDOM|ORACLE)' | sort > "${REPO}/carla_garage/results/${TAG}/condition.env"
cd "${REPO}"
mkdir -p slurm_logs  # sbatch writes %x_%A_%a.out here; it must exist before submission
sbatch --array=0-1 --job-name="cl_${COND}" --export=ALL "$@" scripts/hpc/run_node.sbatch all "${SEED}" "${TAG}"
