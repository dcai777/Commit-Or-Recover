#!/bin/bash
#SBATCH --job-name=cl_videos
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=30G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/%x_%j.out
# Closed-loop reruns with chase + bird's-eye cameras recording (VIDEO_DIR), one route per run.
# Usage (from the repo root on the login node; slurm_logs/ must exist):
#   sbatch scripts/hpc/run_cl_videos.sbatch SEED ATTEMPT cond:route [cond:route ...]
# cond: c0 | c1 | c3 | c3brake | c5 (reads RANDOM_* from results/cl_c5_all_seed<SEED>/condition.env) | c6
# Output: carla_garage/results/vid_<cond>_<route>_seed<SEED>_a<ATTEMPT>/{checkpoints,logs,frames}
# Two runs share the GPU at a time (same as the full-suite runs).
set -u
SEED=$1; ATTEMPT=$2; shift 2
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
LOG_DIR=${LOG_DIR:-${REPO}/slurm_logs}
mkdir -p "${LOG_DIR}"
RES=${REPO}/carla_garage/results
GPU=${CUDA_VISIBLE_DEVICES%%,*}
run_one() {  # cond route slot
  local cond=$1 route=$2 slot=$3 tag=vid_$1_$2_seed${SEED}_a${ATTEMPT}
  (
    export MONITOR_BUNDLE=${REPO}/analysis/data/closed_loop/monitor_bundle.pkl MONITOR_RATE=2
    export INTERVENTION=cap CAP_FRAC=0.5 HOLD_S=1.0 MONITOR_ACT=1
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    case ${cond} in
      c0) export MONITOR_MODE=shadow MONITOR_ACT=0 ;;
      c1) export MONITOR_MODE=speed_only ;;
      c3) export MONITOR_MODE=tfpp+intent+map+boxes ;;
      c3brake) export MONITOR_MODE=tfpp+intent+map+boxes INTERVENTION=brake ;;
      c5) set -a; source "${RES}/cl_c5_all_seed${SEED}/condition.env"; set +a ;;
      c6) export MONITOR_MODE=oracle ORACLE_TTC=1.5 ;;
    esac
    export ONLY=${route} VIDEO_DIR=${RES}/${tag}/frames
    mkdir -p "${RES}/${tag}"
    env | grep -E '^(MONITOR|INTERVENTION|CAP_FRAC|HOLD_S|RANDOM|ORACLE|VIDEO)' | sort > "${RES}/${tag}/condition.env"
    # distinct worker index per slot -> distinct CARLA ports
    "${REPO}/scripts/hpc/run_worker.sh" all "${SEED}" "${slot}" 1 "${GPU}" "${tag}"
  ) > "${LOG_DIR}/worker_${SLURM_JOB_ID}_vid_${cond}_${route}.out" 2>&1
}
i=0
for pair in "$@"; do
  run_one "${pair%%:*}" "${pair##*:}" $((i % 2)) &
  i=$((i + 1))
  if (( i % 2 == 0 )); then wait; else sleep 20; fi
done
wait
echo "videos done: $(date)"
