#!/usr/bin/env bash
# From the checkout root on a single allocated MI300A.
set -euo pipefail
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1
python -c 'import torch
if not torch.version.hip or not torch.cuda.is_available():
    raise SystemExit("Expected ROCm PyTorch and an allocated GPU")
print(torch.version.hip, torch.cuda.get_device_name())'
mkdir -p runs
out=$(mktemp -d runs/sirius.XXXXXX)
echo "Reports in $out"
data_dir=${1:-data}
if (( $# )); then shift; fi
read -r -a batches <<< "${BATCHES:-16 32 64 128}"
(( ${#batches[@]} )) || exit 2
for batch in "${batches[@]}"; do
    [[ $batch =~ ^[1-9][0-9]*$ ]] || exit 2
    [[ ! -e "$out/$batch.json" ]] || exit 2
    python -m cace --sirius --data-dir "$data_dir" --device cuda \
        --pairs 64 --repeat 3 "$@" --batch "$batch" > "$out/$batch.tmp"
    mv "$out/$batch.tmp" "$out/$batch.json"
done
python - "$out" <<'PY'
import json, sys
from pathlib import Path

runs = [json.loads(p.read_text()) for p in Path(sys.argv[1]).glob("*.json")]
for key in ("input_sha256", "model_sha256"):
    if len({r[key] for r in runs}) != 1:
        raise SystemExit(f"inconsistent {key}")
print("batch  images/s  peak_MiB  max_abs")
for r in sorted(runs, key=lambda x: x["options"]["batch"]):
    print("%5d %9.1f %9.2f %.3g" % (r["options"]["batch"], r["batch"]["images_s"],
                                    r["batch"]["peak_bytes"]/2**20, r["max_abs"]))
PY
