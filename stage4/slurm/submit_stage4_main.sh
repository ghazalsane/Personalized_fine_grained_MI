#!/bin/bash
# ============================================================================
# Stage 4 — Main Multi-GPU DDP Study, Ablations & Controls on NERSC Perlmutter
#
# Uses 1 full Perlmutter GPU node (4 x NVIDIA A100-SXM4-40GB GPUs) via PyTorch
# DDP (`srun --ntasks=4 --gpus-per-task=1`). Subjects (18) are sharded [5,5,4,4]
# across the 4 ranks; only the shared ShallowConvNet backbone is all-reduced,
# while per-subject adapters and latency offsets remain strictly rank-local.
#
# Submit from anywhere:
#   sbatch /pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI/stage4/slurm/submit_stage4_main.sh
#
# Safe to resubmit: completed (fold) checkpoints are skipped automatically.
# ============================================================================
#SBATCH --job-name=mi_stage4_main
#SBATCH --account=m4431_g
#SBATCH --qos=regular
#SBATCH --constraint="gpu&hbm40g"
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=04:30:00
#SBATCH --output=/pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI/stage4/logs/stage4_main_%j.out

set -euo pipefail

REPO_ROOT=/pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI
STAGE4_DIR=${REPO_ROOT}/stage4
mkdir -p "${STAGE4_DIR}/logs"
cd "${STAGE4_DIR}"

export MI_DRIVE_ROOT=${REPO_ROOT}/Data
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8

module load pytorch/2.8.0

# Record 10-second GPU utilization, VRAM, power, and temperature across all 4 A100s
GPU_LOG="${STAGE4_DIR}/logs/gpu_usage_main_${SLURM_JOB_ID}.csv"
nvidia-smi \
  --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
  --format=csv,nounits -l 10 > "${GPU_LOG}" &
GPU_MON_PID=$!
trap 'kill "${GPU_MON_PID}" 2>/dev/null || true' EXIT

# Ordered list of baselines, Stage 4 ablations, headline model (Arm A3), and shuffled controls
VARIANTS=(
  single_subject_noea
  single_subject_ea
  shared_only
  adapter_only
  offset_only
  film_only
  full
  full_noea
  shuffled_film
  shuffled_film_only
  full_theta
  shuffled_theta
  full_sparsity
)

for idx in "${!VARIANTS[@]}"; do
    VAR="${VARIANTS[$idx]}"
    STEP_PORT=$((29500 + (SLURM_JOB_ID % 500) * 20 + idx))
    echo "======================================================================"
    echo "[$(date)] Starting Stage 4 variant: ${VAR}"
    echo "======================================================================"
    MASTER_PORT=${STEP_PORT} srun --nodes=1 --ntasks=4 --ntasks-per-node=4 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none \
        python "${STAGE4_DIR}/run_stage4.py" \
        --variant "${VAR}" \
        --comm-mode private_excluded \
        --batching-mode sync_all_subjects
done

echo "[$(date)] Generating summary tables and figures..."
python "${STAGE4_DIR}/analyze_stage4.py"
echo "[$(date)] Stage 4 main suite completed successfully."
