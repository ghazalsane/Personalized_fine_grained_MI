#!/bin/bash
# ============================================================================
# Stage 4 (Optional) — Binary Pairwise Head Fine-Tuning from Stage 4 Checkpoints
#
# In addition to the instant 28-pair marginal readout produced by `submit_stage4_main.sh`,
# this optional job fine-tunes 28 separate binary ShallowConvNet models per
# (subject, fold, window) initialized from the trained Stage 4 shared backbone +
# frozen per-subject adapter/offset/FiLM (direct counterpart to Arm B `--init 8class`).
#
# Submit:
#   sbatch /pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI/stage4/slurm/submit_stage4_pair_finetune.sh
# ============================================================================
#SBATCH --job-name=mi_stage4_pairft
#SBATCH --account=m4431_g
#SBATCH --qos=regular
#SBATCH --constraint="gpu&hbm40g"
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=03:00:00
#SBATCH --output=/pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI/stage4/logs/stage4_pairft_%j.out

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
source /pscratch/sd/s/s_ahmed/warmup_assignment/dist_dl/bin/activate
GPU_LOG="${STAGE4_DIR}/logs/gpu_usage_pairft_${SLURM_JOB_ID}.csv"
nvidia-smi \
  --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
  --format=csv,nounits -l 10 > "${GPU_LOG}" &
GPU_MON_PID=$!
trap 'kill "${GPU_MON_PID}" 2>/dev/null || true' EXIT

VAR=${1:-full_noea}
TAG="${VAR}_with_pairft"

srun --nodes=1 --ntasks=4 --ntasks-per-node=4 --cpus-per-task=32 --gpus-per-node=4 --gpu-bind=none \
    python "${STAGE4_DIR}/run_stage4.py" \
    --variant "${VAR}" \
    --run-tag "${TAG}" \
    --pair-finetune \
    --comm-mode private_excluded \
    --batching-mode sync_all_subjects

python "${STAGE4_DIR}/analyze_stage4.py"
echo "[$(date)] Stage 4 binary pair fine-tuning completed."
