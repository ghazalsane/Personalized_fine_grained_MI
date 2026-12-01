#!/bin/bash
# run_personalized.py on 10 GPUs (10 independent jobs, one GPU each; 9 units/GPU).
#
#   sbatch submit_personalized.sh --arm fixed --no-ea     # sanity check arm
#   sbatch submit_personalized.sh                         # arm A (personalized)
#   sbatch submit_personalized.sh --init 8class           # arm B (personalized + 8-class init)
#
# Anything after the script name is passed to run_personalized.py.
# Safe to resubmit: finished (subject, fold) units are skipped.
#SBATCH --job-name=mi_personalized
#SBATCH --account=m4431_g
#SBATCH --qos=shared
#SBATCH --constraint="gpu&hbm40g"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=03:30:00
#SBATCH --array=0-9
#SBATCH --output=mi_personalized_%A_%a.out

cd /pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI/personalized

NUM_SHARDS=10         # must equal the number of array tasks above (0-9 = 10 -> 9 units/GPU)

# Folder that contains the three band folders AND mi_cmp_baseline/
export MI_DRIVE_ROOT=/pscratch/sd/s/s_ahmed/Personalized_fine_grained_MI/Data

export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# Save per-unit section timings (Stage 1, Stage 2, Stage 3 prep/8-class/pairs/eval, cascade)
export MI_TIMING_CSV="section_timings_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.csv"

module load pytorch/2.8.0
source /pscratch/sd/s/s_ahmed/warmup_assignment/dist_dl/bin/activate
# Record GPU utilization, VRAM, power, and temperature every 10 seconds
GPU_LOG="gpu_usage_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.csv"
nvidia-smi \
  --query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
  --format=csv,nounits -l 10 > "$GPU_LOG" &
GPU_MON_PID=$!
trap 'kill "$GPU_MON_PID" 2>/dev/null || true' EXIT

srun python profile_run.py "$@" --shard $SLURM_ARRAY_TASK_ID --num-shards $NUM_SHARDS
