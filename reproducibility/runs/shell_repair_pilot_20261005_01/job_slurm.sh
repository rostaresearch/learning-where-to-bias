#!/bin/bash
#SBATCH --job-name=mgshell
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=02:00:00
#SBATCH --array=0-11
# Edit TASKS as needed (ARM START SEED). Activate your OpenMM environment first.
TASKS=("PG learned_0 1" "PG learned_0 2" "PG learned_0 3" "PG learned_1 1" "PG learned_1 2" "PG endpoint_100ns 1"
       "P learned_0 1" "P learned_0 2" "EW learned_1 1" "EW endpoint_100ns 1" "B0 learned_0 1" "B0 learned_0 2")
export PILOT_PLATFORM=CUDA
cd "$(dirname "$0")"
python run_pilot.py job ${TASKS[$SLURM_ARRAY_TASK_ID]}
