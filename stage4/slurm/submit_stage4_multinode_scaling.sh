#!/bin/bash
# ============================================================================
# Stage 4 — Multi-Node Strong Scaling, Slingshot-11 Comm & Convergence Suite
#
# Extends the 1-node NVLink scaling curve (`W = 1, 2, 3, 4` in `results/stage4_scaling/`)
# across multiple Perlmutter A100 nodes interconnected via HPE Slingshot 11:
#   - W = 6   (2 nodes x 3 GPUs/node -> 3 subjects/GPU, exact divisor)
#   - W = 8   (2 nodes x 4 GPUs/node -> [3,3,2,2,2,2,2,2] subjects/GPU)
#   - W = 9   (3 nodes x 3 GPUs/node -> 2 subjects/GPU, exact divisor)
#   - W = 12  (3 nodes x 4 GPUs/node -> [2x6, 1x6] subjects/GPU)
#   - W = 16  (4 nodes x 4 GPUs/node -> [2,2, 1x14] subjects/GPU)
#   - W = 18  (5 nodes, [4,4,4,4,2]  -> 1 subject/GPU, exact divisor & max sharding):
#       * `w18_sync_priv_excl`      (Federated DDP, private params excluded)
#       * `w18_sync_full_allreduce` (Naive full-model AllReduce over Slingshot 11)
#       * `w18_round_robin`         (High-frequency 1-subj/GPU sharded SGD)
#
# Default submission (5 nodes, regular QOS, ~20-25 min runtime):
#   sbatch /pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI/stage4/slurm/submit_stage4_multinode_scaling.sh
#
# Fast-queue alternative (4 nodes, Perlmutter debug QOS max, <=30 min):
#   sbatch --qos=debug --nodes=4 --time=00:30:00 \
#     /pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI/stage4/slurm/submit_stage4_multinode_scaling.sh
# ============================================================================
#SBATCH --job-name=mi_s4_mnode
#SBATCH --account=m4431_g
#SBATCH --qos=regular
#SBATCH --constraint="gpu&hbm40g"
#SBATCH --nodes=5
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:45:00
#SBATCH --output=/pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI/stage4/logs/stage4_multinode_scaling_%j.out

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

# Use Perlmutter's container-backed pytorch/2.8.0 module directly (do NOT activate
# a Lustre venv here — 18 concurrent ranks importing torch from Lustre adds ~10 min skew).
module load pytorch/2.8.0

mapfile -t ALL_HOSTS < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
ALLOC_NODES=${#ALL_HOSTS[@]}
HEAD_NODE=${ALL_HOSTS[0]}
BASE_PORT=$((28500 + (SLURM_JOB_ID % 500) * 15))

join_hosts() {
    local k=$1
    printf "%s," "${ALL_HOSTS[@]:0:k}" | sed 's/,$//'
}

echo "============================================================================"
echo "[$(date)] Multi-Node Stage 4 Scaling Job ${SLURM_JOB_ID}"
echo "Allocated nodes (${ALLOC_NODES}): ${ALL_HOSTS[*]} | Head node=${HEAD_NODE}"
echo "============================================================================"

GPU_LOG="${STAGE4_DIR}/logs/gpu_usage_multinode_${SLURM_JOB_ID}.csv"
nvidia-smi \
  --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
  --format=csv,nounits -l 10 > "${GPU_LOG}" &
GPU_MON_PID=$!
trap 'kill "${GPU_MON_PID}" 2>/dev/null || true' EXIT

# Match exact variant, window (4000 ms), and 5 outer folds of `submit_stage4_scaling.sh`
# (`w1_sync`..`w4_*`) so all speedups & parallel efficiencies are 100% apples-to-apples.
# Completed runs (such as `w6_sync_priv_excl`) automatically skip their saved fold_*.pt files.
COMMON_ARGS="--variant full --out-root ${OUT_SCALING} --windows 4000 --folds 0,1,2,3,4"

if [ "${ALLOC_NODES}" -ge 2 ]; then
    HOSTS_2=$(join_hosts 2)
    echo "=== [Multi-Node 1] W=6 GPUs across 2 Nodes (${HOSTS_2}; 3 GPUs/node, 3 subjects/GPU) ==="
    MASTER_ADDR="${HEAD_NODE}" MASTER_PORT=$((BASE_PORT + 1)) \
        srun --nodes=2 --nodelist="${HOSTS_2}" --ntasks=6 --ntasks-per-node=3 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none \
        python "${STAGE4_DIR}/run_stage4.py" ${COMMON_ARGS} \
        --run-tag w6_sync_priv_excl --comm-mode private_excluded --batching-mode sync_all_subjects

    echo "=== [Multi-Node 2] W=8 GPUs across 2 Nodes (${HOSTS_2}; 4 GPUs/node, [3,3,2,2,2,2,2,2] subjects/GPU) ==="
    MASTER_ADDR="${HEAD_NODE}" MASTER_PORT=$((BASE_PORT + 2)) \
        srun --nodes=2 --nodelist="${HOSTS_2}" --ntasks=8 --ntasks-per-node=4 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none \
        python "${STAGE4_DIR}/run_stage4.py" ${COMMON_ARGS} \
        --run-tag w8_sync_priv_excl --comm-mode private_excluded --batching-mode sync_all_subjects
fi

if [ "${ALLOC_NODES}" -ge 3 ]; then
    HOSTS_3=$(join_hosts 3)
    echo "=== [Multi-Node 3] W=9 GPUs across 3 Nodes (${HOSTS_3}; 3 GPUs/node, 2 subjects/GPU) ==="
    MASTER_ADDR="${HEAD_NODE}" MASTER_PORT=$((BASE_PORT + 3)) \
        srun --nodes=3 --nodelist="${HOSTS_3}" --ntasks=9 --ntasks-per-node=3 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none \
        python "${STAGE4_DIR}/run_stage4.py" ${COMMON_ARGS} \
        --run-tag w9_sync_priv_excl --comm-mode private_excluded --batching-mode sync_all_subjects

    echo "=== [Multi-Node 4] W=12 GPUs across 3 Nodes (${HOSTS_3}; 4 GPUs/node, [2x6, 1x6] subjects/GPU) ==="
    MASTER_ADDR="${HEAD_NODE}" MASTER_PORT=$((BASE_PORT + 4)) \
        srun --nodes=3 --nodelist="${HOSTS_3}" --ntasks=12 --ntasks-per-node=4 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none \
        python "${STAGE4_DIR}/run_stage4.py" ${COMMON_ARGS} \
        --run-tag w12_sync_priv_excl --comm-mode private_excluded --batching-mode sync_all_subjects
fi

if [ "${ALLOC_NODES}" -ge 4 ]; then
    HOSTS_4=$(join_hosts 4)
    echo "=== [Multi-Node 5] W=16 GPUs across 4 Nodes (${HOSTS_4}; 4 GPUs/node, [2,2, 1x14] subjects/GPU) ==="
    MASTER_ADDR="${HEAD_NODE}" MASTER_PORT=$((BASE_PORT + 5)) \
        srun --nodes=4 --nodelist="${HOSTS_4}" --ntasks=16 --ntasks-per-node=4 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none \
        python "${STAGE4_DIR}/run_stage4.py" ${COMMON_ARGS} \
        --run-tag w16_sync_priv_excl --comm-mode private_excluded --batching-mode sync_all_subjects
fi

if [ "${ALLOC_NODES}" -ge 5 ]; then
    HOSTS_5=$(join_hosts 5)
    # Unset SLURM_NTASKS_PER_NODE inside subshell so 18 tasks distribute cleanly
    # in block order as [4, 4, 4, 4, 2] across the 5 nodes (32 CPUs/task => max 4 tasks/node).
    echo "=== [Multi-Node 6] W=18 GPUs across 5 Nodes (${HOSTS_5}; 1 subject/GPU — Federated Private-Excluded) ==="
    (
        unset SLURM_NTASKS_PER_NODE SLURM_NTASKS
        MASTER_ADDR="${HEAD_NODE}" MASTER_PORT=$((BASE_PORT + 6)) \
            srun --nodes=5 --nodelist="${HOSTS_5}" --ntasks=18 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none --distribution=block:block \
            python "${STAGE4_DIR}/run_stage4.py" ${COMMON_ARGS} \
            --run-tag w18_sync_priv_excl --comm-mode private_excluded --batching-mode sync_all_subjects
    )

    echo "=== [Multi-Node 7] W=18 GPUs across 5 Nodes — Naive Full-Model AllReduce over Slingshot 11 ==="
    (
        unset SLURM_NTASKS_PER_NODE SLURM_NTASKS
        MASTER_ADDR="${HEAD_NODE}" MASTER_PORT=$((BASE_PORT + 7)) \
            srun --nodes=5 --nodelist="${HOSTS_5}" --ntasks=18 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none --distribution=block:block \
            python "${STAGE4_DIR}/run_stage4.py" ${COMMON_ARGS} \
            --run-tag w18_sync_full_allreduce --comm-mode full_allreduce --batching-mode sync_all_subjects
    )

    echo "=== [Multi-Node 8] W=18 GPUs across 5 Nodes — Sharded Round-Robin SGD (1 subject/GPU) ==="
    (
        unset SLURM_NTASKS_PER_NODE SLURM_NTASKS
        MASTER_ADDR="${HEAD_NODE}" MASTER_PORT=$((BASE_PORT + 8)) \
            srun --nodes=5 --nodelist="${HOSTS_5}" --ntasks=18 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none --distribution=block:block \
            python "${STAGE4_DIR}/run_stage4.py" ${COMMON_ARGS} \
            --run-tag w18_round_robin --comm-mode private_excluded --batching-mode round_robin_shard
    )
elif [ "${ALLOC_NODES}" -eq 4 ]; then
    HOSTS_4=$(join_hosts 4)
    echo "=== [Multi-Node 6-debug] W=16 GPUs across 4 Nodes — Naive Full-Model AllReduce ==="
    MASTER_ADDR="${HEAD_NODE}" MASTER_PORT=$((BASE_PORT + 6)) \
        srun --nodes=4 --nodelist="${HOSTS_4}" --ntasks=16 --ntasks-per-node=4 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none \
        python "${STAGE4_DIR}/run_stage4.py" ${COMMON_ARGS} \
        --run-tag w16_sync_full_allreduce --comm-mode full_allreduce --batching-mode sync_all_subjects

    echo "=== [Multi-Node 7-debug] W=16 GPUs across 4 Nodes — Sharded Round-Robin SGD ==="
    MASTER_ADDR="${HEAD_NODE}" MASTER_PORT=$((BASE_PORT + 7)) \
        srun --nodes=4 --nodelist="${HOSTS_4}" --ntasks=16 --ntasks-per-node=4 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none \
        python "${STAGE4_DIR}/run_stage4.py" ${COMMON_ARGS} \
        --run-tag w16_round_robin --comm-mode private_excluded --batching-mode round_robin_shard
fi

echo "=== Regenerating Stage 4 Tables & Multi-Node Scaling Figures ==="
python "${STAGE4_DIR}/analyze_stage4.py"
echo "[$(date)] Multi-node Stage 4 scaling benchmark completed successfully."
