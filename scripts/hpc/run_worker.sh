#!/bin/bash
# One TF++ worker on one GPU, pulling routes from a shared queue.
# Usage: run_worker.sh SUITE SEED WORKER_INDEX WORKER_COUNT GPU_ID [OUTPUT_TAG]
# Several workers may share a GPU; each only ever kills CARLA servers on its own ports.
#
# Each route is claimed atomically (results/<tag>/claims), so a worker whose GPU is
# broken (seen on coe-hpc3: cs002 GPU 0 cannot host CARLA, cs001 GPUs 1-3 have no CUDA)
# exits after the preflight and the other workers take its routes. Routes run with the
# Bench2Drive leaderboard, which starts and kills its own CARLA server per route.
set -u
SUITE=$1; SEED=$2; WORKER_INDEX=$3; WORKER_COUNT=$4; GPU_ID=$5; TAG=${6:-${SUITE}_seed${SEED}}

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
export WORK_DIR=${REPO}/carla_garage
export CARLA_ROOT=${WORK_DIR}/carla
export PYTHONPATH="${CARLA_ROOT}/PythonAPI/carla"
# Python env with TF++ deps and the carla wheel (override with GARAGE_ENV).
export PATH=${GARAGE_ENV:-${HOME}/CMPE249/envs/garage_2}/bin:${PATH}
export SDL_AUDIODRIVER=dummy
export PYTHONUNBUFFERED=1
# Compute nodes have no internet; timm backbone weights are pre-cached in ~/.cache/huggingface.
export HF_HUB_OFFLINE=1
# Nodes are not GPU-isolated: pin torch to this worker's GPU (CARLA gets --gpu-rank).
export CUDA_VISIBLE_DEVICES=${GPU_ID}

OUTPUT=${WORK_DIR}/results/${TAG}
mkdir -p "${OUTPUT}"
WORKER_ID="${SLURM_JOB_ID:-local}_${WORKER_INDEX}"
echo "host=$(hostname) gpu=${GPU_ID} suite=${SUITE} seed=${SEED} worker=${WORKER_ID} (${WORKER_INDEX}/${WORKER_COUNT})"

kill_my_carla() {  # stray servers of this worker only (matched by its RPC port range)
  pkill -KILL -u "$(id -u)" -f -- "-carla-rpc-port=($(seq -s'|' "${PORT}" $((PORT + 9))))( |$)" 2>/dev/null
}

# ---- preflight: CUDA for TF++ and a CARLA server on this GPU
if ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "preflight: CUDA unavailable on GPU ${GPU_ID}; exiting"; exit 0
fi
PORT=$((20000 + (${SLURM_JOB_ID:-0} % 20) * 1500 + (WORKER_INDEX % 50) * 30))
kill_my_carla
setsid "${CARLA_ROOT}/CarlaUE4.sh" -RenderOffScreen -nosound -carla-rpc-port="${PORT}" \
  -graphicsadapter="${GPU_ID}" > "${OUTPUT}/carla_preflight_${WORKER_INDEX}.log" 2>&1 &
ok=0
for _ in $(seq 1 36); do
  if python -c "import carla; c=carla.Client('localhost',${PORT}); c.set_timeout(5); c.get_server_version()" 2>/dev/null; then
    ok=1; break
  fi
  sleep 5
done
kill_my_carla; sleep 5
if [ "${ok}" -ne 1 ]; then echo "preflight: CARLA failed on GPU ${GPU_ID}; exiting"; exit 0; fi
echo "$(date +%T) preflight ok"

cd "${WORK_DIR}" || exit 1
for pass in 1 2 3 4; do
  python tools/run_bench2drive_routes.py --suite "${SUITE}" --output "${OUTPUT}" --leaderboard bench2drive \
    --worker-id "${WORKER_ID}" --gpu-rank "${GPU_ID}" --traffic-manager-seed "${SEED}" \
    --port "${PORT}" --traffic-manager-port $((PORT + 10000)) --debug 0 ${ONLY:+--only ${ONLY}}
  status=$?
  kill_my_carla
  echo "$(date +%T) pass ${pass} finished with status ${status}"
  [ "${status}" -eq 0 ] && break
  sleep 10
done
echo "done: $(date)"
