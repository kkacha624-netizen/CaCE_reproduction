#!/bin/bash
# Supply the project and queue at submission or in a private copy.
#PBS -A EDU6
#PBS -q edu1
#PBS -l select=1
#PBS -l walltime=1:00:00

set -ex
trap 'echo "ERROR: line=$LINENO, exit_code=$?, command=$BASH_COMMAND" >&2' ERR
cd "${PBS_O_WORKDIR:?}"
mkdir -p runs
CACE_RUN_DIR=$(mktemp -d "$PWD/runs/job.XXXXXXXX")
export CACE_RUN_DIR
echo "Job output: $CACE_RUN_DIR"
exec > >(tee -a "$CACE_RUN_DIR/execution.log") 2>&1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate CaCE_Experiment
export PYTHONPATH=src
echo "=====================START====================="


echo "=====================END====================="
