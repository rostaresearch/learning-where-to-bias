#!/bin/bash -l
#$ -N mgshell
#$ -l gpu=1
#$ -l h_rt=2:00:00
#$ -l mem=8G
#$ -t 1-12
#$ -cwd
# Myriad-style SGE array. Edit TASKS (ARM START SEED). Load/activate your OpenMM environment first.
TASKS=("PG learned_0 1" "PG learned_0 2" "PG learned_0 3" "PG learned_1 1" "PG learned_1 2" "PG endpoint_100ns 1"
       "P learned_0 1" "P learned_0 2" "EW learned_1 1" "EW endpoint_100ns 1" "B0 learned_0 1" "B0 learned_0 2")
export PILOT_PLATFORM=CUDA
python run_pilot.py job ${TASKS[$((SGE_TASK_ID-1))]}
