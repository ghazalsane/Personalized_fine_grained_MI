#!/bin/bash
# ============================================================================
# Stage 4 — Distributed Systems Scaling, Communication Volume & Convergence Suite
#
# Measures the three systems quantities promised in the proposal & presentation:
#   1. Throughput & speedup curve across 1 -> 2 -> 4 A100 GPUs (1 Perlmutter node)
#   2. Communication volume WITH vs. WITHOUT private-parameter exclusion
#      (`--comm-mode private_excluded` vs `--comm-mode full_allreduce`, both at
#      rank=8 and rank=16 adapters)
#   3. Convergence parity: single-GPU (`W=1`) vs. synchronized microbatch DDP
#      (`sync_all_subjects`) vs. subject-sharded per-rank updates (`round_robin_shard`)
#
# Submit:
#   sbatch /pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI/stage4/slurm/submit_stage4_scaling.sh
#
# Tip for >4 GPUs (multi-node scaling to 6, 9, or 18 GPUs):
#   sbatch --nodes=3 --ntasks=9 --ntasks-per-node=3 --gpus-per-node=4 ...
#   (Always use `--gpus-per-node=4 --gpu-bind=none` on Perlmutter so NCCL NVLink
#    peer-to-peer IPC stays mapped across ranks on the same node.)
# ============================================================================
#SBATCH --job-name=mi_stage4_scale
#SBATCH --account=m4431_g
#SBATCH --qos=regular
#SBATCH --constraint="gpu&hbm40g"
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=/pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI/stage4/logs/stage4_scaling_%j.out

set -euo pipefail

REPO_ROOT=/pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI
STAGE4_DIR=${REPO_ROOT}/stage4
OUT_SCALING=${REPO_ROOT}/results/stage4_scaling
mkdir -p "${STAGE4_DIR}/logs" "${OUT_SCALING}"
cd "${STAGE4_DIR}"

export MI_DRIVE_ROOT=${REPO_ROOT}/Data
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8

module load pytorch/2.8.0
source /pscratch/sd/s/s_ahmed/warmup_assignment/dist_dl/bin/activate
GPU_LOG="${STAGE4_DIR}/logs/gpu_usage_scaling_${SLURM_JOB_ID}.csv"
nvidia-smi \
  --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
  --format=csv,nounits -l 10 > "${GPU_LOG}" &
GPU_MON_PID=$!
trap 'kill "${GPU_MON_PID}" 2>/dev/null || true' EXIT

# Use all 5 folds at 4000 ms for clean, apple-to-apple wall-clock & convergence curves
# Note: Do NOT pass `--gpus-per-task=1` on Perlmutter — SLURM cgroup masking hides
# peer GPUs on the same node and breaks NCCL NVLink P2P IPC (`illegal memory access`).
# Instead pass `--gpus-per-node=4 --gpu-bind=none` and let `run_stage4.py` bind
# each process cleanly via `SLURM_LOCALID` + `init_process_group(..., device_id=...)`.
COMMON_ARGS="--variant full --out-root ${OUT_SCALING} --windows 4000 --folds 0,1,2,3,4"
BASE_PORT=$((29500 + (SLURM_JOB_ID % 500) * 10))

echo "=== [1/6] 1 GPU Baseline (Single-GPU Sequential, No NCCL) ==="
MASTER_PORT=$((BASE_PORT + 1)) srun --nodes=1 --ntasks=1 --ntasks-per-node=1 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none \
    python "${STAGE4_DIR}/run_stage4.py" ${COMMON_ARGS} \
    --run-tag w1_sync --comm-mode private_excluded --batching-mode sync_all_subjects

echo "=== [2/6] 2 GPUs DDP (9 subjects/GPU, Private Excluded) ==="
MASTER_PORT=$((BASE_PORT + 2)) srun --nodes=1 --ntasks=2 --ntasks-per-node=2 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none \
    python "${STAGE4_DIR}/run_stage4.py" ${COMMON_ARGS} \
    --run-tag w2_sync_priv_excl --comm-mode private_excluded --batching-mode sync_all_subjects

echo "=== [3/6] 3 GPUs DDP (6 subjects/GPU, Private Excluded) ==="
MASTER_PORT=$((BASE_PORT + 3)) srun --nodes=1 --ntasks=3 --ntasks-per-node=3 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none \
    python "${STAGE4_DIR}/run_stage4.py" ${COMMON_ARGS} \
    --run-tag w3_sync_priv_excl --comm-mode private_excluded --batching-mode sync_all_subjects

echo "=== [4/6] 4 GPUs DDP ([5,5,4,4] subjects/GPU, Private Excluded) ==="
MASTER_PORT=$((BASE_PORT + 4)) srun --nodes=1 --ntasks=4 --ntasks-per-node=4 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none \
    python "${STAGE4_DIR}/run_stage4.py" ${COMMON_ARGS} \
    --run-tag w4_sync_priv_excl --comm-mode private_excluded --batching-mode sync_all_subjects

echo "=== [5/6] 4 GPUs DDP — Naive Full-Model All-Reduce Comparison ==="
MASTER_PORT=$((BASE_PORT + 5)) srun --nodes=1 --ntasks=4 --ntasks-per-node=4 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none \
    python "${STAGE4_DIR}/run_stage4.py" ${COMMON_ARGS} \
    --run-tag w4_sync_full_allreduce --comm-mode full_allreduce --batching-mode sync_all_subjects

echo "=== [6/6] 4 GPUs DDP — Subject-Sharded Round-Robin Batching Convergence Check ==="
MASTER_PORT=$((BASE_PORT + 6)) srun --nodes=1 --ntasks=4 --ntasks-per-node=4 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none \
    python "${STAGE4_DIR}/run_stage4.py" ${COMMON_ARGS} \
    --run-tag w4_round_robin --comm-mode private_excluded --batching-mode round_robin_shard

python "${STAGE4_DIR}/analyze_stage4.py"
echo "[$(date)] Stage 4 scaling & communication benchmark completed."
