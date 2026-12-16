#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 PYTHONPATH=src
python -m cace.prepare --check
python -c 'import torch
if not torch.version.hip or torch.cuda.device_count() != 1:
    raise SystemExit("Expected one visible ROCm GPU")'
out=$(mktemp -d ./fusion.XXXXXX)
echo "Results: $out"
run_case() {
    local label=$1 order=$2
    shift 2
    python -m cace --dataset colored-mnist --model resnet100 --device cuda --mode benchmark --seed 42 \
        --fusion-order "$order" "$@" > "$out/$label.tmp"
    mv "$out/$label.tmp" "$out/$label.json"
}
run_case smoke original-first --pairs 17 --check-pairs 17 --batch 7 --repeat 2
for order in original-first fused-first; do
    run_case "$order" "$order" --pairs 1024 --check-pairs 1024 --batch 512 --warmup 5 --repeat 15
done
python - "$out" <<'PY'
import json
import sys
from pathlib import Path

rows = [json.loads((Path(sys.argv[1]) / f"{order}.json").read_text())
        for order in ("original-first", "fused-first")]
for key in ("input_sha256", "model_sha256", "fused_sha256"):
    if rows[0][key] != rows[1][key]:
        raise SystemExit(f"inconsistent {key}")
for row in rows:
    print(row["options"]["fusion_order"], "speedup", row["speedup"], "fold_s", row["fold_s"])
    for key in ("batch", "fused"):
        stats = row[key]
        print(key, "ms", stats["median_s"] * 1000, "images/s", stats["images_s"],
              "CaCE", stats["cace"], "peak bytes", stats["peak_bytes"])
    print(row["fusion_errors"])
PY
