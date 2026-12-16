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
OMP_NUM_THREADS=1 python -m cace --sirius --device cuda \
  --pairs 64 --batch 128 --mode benchmark \
  --trace runs/sirius.8207bG/trace-batch128.json
OMP_NUM_THREADS=1 python -m cace --sirius --device cuda \
  --pairs 64 --batch 256 --mode benchmark \
  --trace runs/sirius.8207bG/trace-batch256.json
OMP_NUM_THREADS=1 python -m cace --sirius --device cuda \
  --pairs 64 --batch 512 --mode benchmark \
  --trace runs/sirius.8207bG/trace-batch512.json

echo "=====================END====================="
