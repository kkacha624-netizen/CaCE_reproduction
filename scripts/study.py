"""Run each comparison in a fresh process on one allocated GPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch


def run_case(folder, label, args, smoke=False, *, batch=512):
    tmp = folder / (label + ".tmp")
    pairs, warmup, repeat = (17, 1, 2) if smoke else (1024, 5, 15)
    if smoke:
        batch = 7
    cmd = [sys.executable, "-m", "cace", "--dataset", "colored-mnist", "--model", "resnet100",
           "--device", "cuda", "--mode", "benchmark", "--seed", "42", "--pairs", str(pairs),
           "--check-pairs", str(pairs), "--batch", str(batch), "--warmup", str(warmup),
           "--repeat", str(repeat), *args]
    print(label, flush=True)
    with tmp.open("x") as output:
        subprocess.run(cmd, stdout=output, check=True)
    row = json.loads(tmp.read_text())
    tmp.rename(tmp.with_suffix(".json"))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=["fusion", "compile", "combined"])
    variant = parser.parse_args().variant
    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise SystemExit("Expected one visible ROCm GPU")
    subprocess.run([sys.executable, "-m", "cace.prepare", "--check"], check=True)
    folder = Path(tempfile.mkdtemp(prefix=variant + ".", dir=os.getenv("CACE_RUN_DIR", ".")))
    print("Results:", folder, flush=True)
    key = "fused" if variant == "fusion" else "compiled"
    option = "--fusion-order" if variant == "fusion" else "--compile-order"
    extra = ["--fold-before-compile"] if variant == "combined" else []
    run_case(folder, "smoke", [option, "original-first", *extra], smoke=True)
    rows = []
    for order in ("original-first", key + "-first"):
        row = run_case(folder, order, [option, order, *extra])
        rows.append(row)
        print(order, "speedup", row["speedup"], "fold_s", row.get("fold_s"),
              "compile_first_s", row.get("compile_first_s"))
        for method in ("batch", key):
            stats = row[method]
            print(method, "ms", stats["median_s"] * 1000, "images/s", stats["images_s"],
                  "CaCE", stats["cace"], "peak bytes", stats["peak_bytes"])
        print(row["fusion_errors" if variant == "fusion" else "compile_errors"], flush=True)
    for field in ("input_sha256", "model_sha256", "fused_sha256", "hardware", "torch", "commit"):
        if rows[0].get(field) != rows[1].get(field):
            raise SystemExit(f"inconsistent {field}")


if __name__ == "__main__":
    main()
