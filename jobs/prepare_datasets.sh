#!/bin/bash
#PBS -A EDU6
#PBS -q edu1
#PBS -l select=1
#PBS -l walltime=1:00:00

set -e

cd ${PBS_O_WORKDIR}

source ~/miniconda3/etc/profile.d/conda.sh
conda activate CaCE_Experiment
export PYTHONPATH=src
python -u -m  cace.prepare --check >> jobs/execution.log 2>&1
python -u -m cace.bundle --output sirius-it.zip >> jobs/execution.log 2>&1
