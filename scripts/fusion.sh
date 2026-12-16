#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 PYTHONPATH=src
python scripts/study.py fusion
