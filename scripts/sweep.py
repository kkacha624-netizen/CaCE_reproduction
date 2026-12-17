"""One allocation: balanced batch sweep followed by paired GPU diagnostics."""
import csv
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from .profile_summary import analyze
from .study import run_case

SIZES = (128, 256, 512, 1024, 2048)
IDENTITY = ("input_sha256", "model_sha256", "hardware", "torch", "hip", "commit", "dtype")


def schedule():
    for direction, order in (("up", "original-first"), ("down", "compiled-first"),
                             ("up", "compiled-first"), ("down", "original-first")):
        for size in SIZES if direction == "up" else reversed(SIZES):
            yield direction + "-" + order, size


def rank(rows):
    """Prefer lower peak memory among candidates within 1% of the fastest worst case."""
    scores = {}
    for size, trials in rows.items():
        if len(trials) == 4 and all(c < b for b, c, _ in trials):
            scores[size] = (max(c for _, c, _ in trials), max(p for _, _, p in trials))
    ranked = []
    while scores:
        limit = min(t for t, _ in scores.values()) * 1.01
        tied = [size for size, (t, _) in scores.items() if t <= limit]
        best = min(tied, key=lambda size: (scores[size][1], size))
        ranked.append(best)
        del scores[best]
    return ranked


def save_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def validate(row, size, identity):
    current = tuple(row[k] for k in IDENTITY)
    if identity is not None and current != identity:
        raise ValueError("input, weights or environment changed")
    options = row["options"]
    if (row["images"], row["checked_pairs"], options["batch"], options["warmup"],
            options["repeat"], options["seed"]) != (2048, 1024, size, 5, 15, 42):
        raise ValueError("unexpected benchmark configuration")
    errors = [row["max_abs"], row["effect_error"], *row.get("compile_errors", {}).values()]
    if not all(0 <= error <= 1e-5 for error in errors):
        raise ValueError("accuracy check failed")
    return current


def compare(label, size, row):
    base, candidate = row["batch"], row["compiled"]
    for stats in (base, candidate):
        times = stats["seconds"]
        if len(times) != 15 or not all(t > 0 for t in times) or statistics.median(times) != stats["median_s"]:
            raise ValueError("invalid timing sample")
    return dict(case=label, batch=size, calls=row["batch"]["calls"],
                original_ms=1000 * base["median_s"], compiled_ms=1000 * candidate["median_s"],
                speedup=row["speedup"], original_sd_ms=1000 * base["stdev_s"],
                compiled_sd_ms=1000 * candidate["stdev_s"], pairs_s=candidate["images_s"]/2,
                original_MiB=base["peak_bytes"]/2**20, compiled_MiB=candidate["peak_bytes"]/2**20,
                first_s=row["compile_first_s"], cace=candidate["cace"], **row["compile_errors"])


def run(folder):
    identity = None
    measurements, failures, profiles = [], [], []
    scores = {}
    for block, size in schedule():
        label = f"{block}-{size}"
        try:
            order = block.split("-", 1)[1]
            row = run_case(folder, label, ["--compile-order", order], batch=size)
            identity = validate(row, size, identity)
            item = compare(label, size, row)
        except (subprocess.CalledProcessError, ValueError, KeyError) as exc:
            failures.append(label)
            print("Excluded", label, exc, flush=True)
            continue
        measurements.append(item)
        scores.setdefault(size, []).append((item["original_ms"], item["compiled_ms"], item["compiled_MiB"]))
        print(label, "speedup", item["speedup"], flush=True)
        save_csv(folder / "sweep.csv", measurements)

    ranked = rank(scores)
    complete = [size for size, trials in scores.items() if len(trials) == 4]
    targets = list(dict.fromkeys([*ranked[:1], 512, *ranked[1:], *complete]))
    targets = [size for size in targets if size in complete][:2]
    selection = dict(ranked=ranked, profile_batches=targets, missing=failures.copy())
    print("Selection", selection, flush=True)
    (folder / "selection.json").write_text(json.dumps(selection, indent=2))

    for size in targets:
        for method in ("original", "compiled"):
            label = f"profile-{size}-{method}"
            trace = folder / (label + ".trace.json")
            args = ["--trace", str(trace), "--pipeline-repeat", "15"]
            if method == "compiled":
                args.extend(["--compile-order", "original-first"])
            try:
                row = run_case(folder, label, args, batch=size)
                validate(row, size, identity)
                phases = row["pipeline_s"]
                times = {key + "_ms": 1000 * statistics.median(p[key] for p in phases)
                         for key in ("transfer", "predict", "readback", "contrast", "total")}
                metrics = analyze(trace)
                profiles.append(dict(batch=size, method=method, **times, gpu_status=metrics["gpu_status"],
                                     trace_predict_ms=metrics["predict_ms"], kernels=metrics["kernels"],
                                     busy_ms=metrics["busy_ms"], gaps_ms=metrics["gaps_ms"],
                                     longest_gap_ms=metrics["longest_gap_ms"], streams=metrics["streams"],
                                     sync_ms=metrics.get("cpu_sync_ms"), conv_sizes=metrics["conv_sizes"]))
                save_csv(folder / "profiles.csv", profiles)
                print(label, profiles[-1], flush=True)
            except (subprocess.CalledProcessError, ValueError, KeyError, OSError) as exc:
                failures.append(label)
                print("Diagnostic failed", label, exc, flush=True)
    if failures:
        raise SystemExit(f"Incomplete run: {failures}")


if __name__ == "__main__":
    import torch

    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise SystemExit("Expected one visible ROCm GPU")
    subprocess.run([sys.executable, "-m", "cace.prepare", "--check"], check=True)
    output = Path(tempfile.mkdtemp(prefix="sweep.", dir=os.environ["CACE_RUN_DIR"]))
    print("Results:", output, flush=True)
    run(output)
