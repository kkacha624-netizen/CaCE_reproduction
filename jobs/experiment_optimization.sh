#!/bin/bash
#PBS -A EDU6
#PBS -q edu1
#PBS -l select=1
#PBS -l walltime=1:00:00

set -ex
trap 'echo "ERROR: line=$LINENO, exit_code=$?, command=$BASH_COMMAND" >&2' ERR
cd ${PBS_O_WORKDIR}
LOG="/home/EDU6/de_yuto/CaCE_reproduction/jobs/execution.log"
exec >> "$LOG" 2>&1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate CaCE_Experiment
export PYTHONPATH=src
echo "=====================START====================="
BATCHES="128 256 512" bash scripts/sirius.sh data --mode benchmark --pairs 1024 --check-pairs 8 --warmup 5 --repeat 15


echo "=====================END====================="
