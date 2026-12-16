#!/usr/bin/env bash
# Run once inside an allocated GPU job, from the repository root.
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1
python -m cace.prepare --check
python -c 'import torch
if not torch.version.hip or torch.cuda.device_count() != 1:
    raise SystemExit("Expected one visible ROCm GPU")'

python -m cace --sirius --device cuda --pairs 17 --batch 7 --repeat 2 --order batch-first

for order in "128 256 512 1024" "1024 512 256 128"; do
    echo "Batch order: $order"
    BATCHES="$order" bash scripts/sirius.sh data --mode benchmark \
        --pairs 1024 --check-pairs 8 --warmup 5 --repeat 15 --seed 42
done
