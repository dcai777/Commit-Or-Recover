#!/bin/bash
# Run a route suite on whole A100 nodes: WORKERS_PER_GPU (default 2) CARLA+TF++ workers per GPU.
# Submit from the repo root (logs go to slurm_logs/, create it first). The QOS allows 2 nodes per user,
# so submit as a 2-task array:
#
#   sbatch --array=0-1 scripts/hpc/run_node.sbatch selected 100      # 20 routes
#   sbatch --array=0-1 scripts/hpc/run_node.sbatch all 100           # 220 routes
#   sbatch --array=0-1 --gres=gpu:a100:3 scripts/hpc/run_node.sbatch all 200
#
# Args: $1 suite (selected|all|longest6), $2 traffic-manager seed, $3 optional output tag.
# Optional env ONLY="id1 id2 ..." restricts the run to those route ids.
# Total shards = array size x GPUs per node; each worker takes every n-th route,
# and finished routes are skipped, so the same command can be resubmitted to resume.
#SBATCH --job-name=cor_node
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm_logs/%x_%A_%a.out

SUITE=${1:-selected}
SEED=${2:-100}
TAG=${3:-${SUITE}_seed${SEED}}
NODE_INDEX=${SLURM_ARRAY_TASK_ID:-0}
NODE_COUNT=${SLURM_ARRAY_TASK_COUNT:-1}
IFS=, read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES}"
# A100 40GB fits two CARLA (~7 GB) + TF++ (~3 GB) pairs; override with WORKERS_PER_GPU.
WORKERS_PER_GPU=${WORKERS_PER_GPU:-2}
SLOTS=()
for w in $(seq 1 "${WORKERS_PER_GPU}"); do SLOTS+=("${GPUS[@]}"); done
PER_NODE=${#SLOTS[@]}
TOTAL=$((NODE_COUNT * PER_NODE))
echo "node $(hostname) index ${NODE_INDEX}/${NODE_COUNT}, GPUs ${CUDA_VISIBLE_DEVICES}, ${TOTAL} shards"

# sbatch copies this script, so locate the repo from the submit directory (submit from the repo root).
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
HPC_DIR=${REPO}/scripts/hpc
LOG_DIR=${LOG_DIR:-${REPO}/slurm_logs}
mkdir -p "${LOG_DIR}"
for k in "${!SLOTS[@]}"; do
  SHARD=$((NODE_INDEX * PER_NODE + k))
  "${HPC_DIR}/run_worker.sh" "${SUITE}" "${SEED}" "${SHARD}" "${TOTAL}" "${SLOTS[$k]}" "${TAG}" \
    > "${LOG_DIR}/worker_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}_${TAG}_shard${SHARD}.out" 2>&1 &
  sleep 20  # stagger CARLA start-ups
done
wait
echo "node done: $(date)"
