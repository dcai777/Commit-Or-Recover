#!/bin/bash
# Single-GPU variant: one worker per array task (any GPU type).
# Prefer run_node.sbatch; the QOS only allows 2 concurrent nodes per user.
#   sbatch --array=0-3 scripts/hpc/run_routes.sbatch selected 100
#SBATCH --job-name=cor_tfpp
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x_%A_%a.out

SUITE=${1:-selected}
SEED=${2:-100}
exec "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/hpc/run_worker.sh" "${SUITE}" "${SEED}" \
  "${SLURM_ARRAY_TASK_ID:-0}" "${SLURM_ARRAY_TASK_COUNT:-1}" "${CUDA_VISIBLE_DEVICES%%,*}" "${3:-${SUITE}_seed${SEED}}"
