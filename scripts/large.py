"""Large paired inference study on one allocated GPU."""
import json
import os
import statistics
import subprocess
import time
from functools import partial
from pathlib import Path

import torch

from cace.__main__ import contrast, digest, measure
from cace.engine import _forward, predict, serial
from cace.profiling import capture, pipeline
from cace.workloads import build, load
from .profile_summary import analyze
from .sweep import save_csv


def batches():
    sizes = [512, 1024, 2048, 4096, 8192, 16384]
    for pairs, choices in [(8192, sizes), (10000, sizes + [20000])]:
        for order, sequence in [("original", choices), ("compiled", reversed(choices))]:
            for size in sequence:
                yield pairs, size, order


def window(rows, start, count):
    red, green = rows.chunk(2)
    return torch.cat([part.narrow(0, start, count) for part in (red, green)])


def check(ref, out):
    error = (ref - out).abs().max().item()
    if not error <= 1e-5:
        raise ValueError(f"probability mismatch {error}")
    delta = abs(contrast(ref) - contrast(out))
    if not delta <= 1e-5:
        raise ValueError(f"CaCE mismatch {delta}")
    return error, delta


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def compare(model, x, reference, size, order, compiled):
    stats = {}
    outputs = {}
    errors = []
    methods = [("original", _forward), ("compiled", compiled)]
    if order == "compiled":
        methods.reverse()
    for name, forward in methods:
        fn = partial(predict, model, x, size, 10, forward=forward)
        output, timing = measure(fn, 1, True, 0)
        errors.append(check(reference, output))
        outputs[name], stats[name] = measure(fn, 15, True, 5)
        stats[name]["first_s"] = timing["median_s"]
        errors.append(check(reference, outputs[name]))
    errors.append(check(outputs["original"], outputs["compiled"]))
    return stats, max(e[0] for e in errors), max(e[1] for e in errors)


def reuse(folder, model, host, reference, compiled):
    # Fixed shapes and different matched windows. No model rebuild in the loop.
    rows = []
    for i in range(12):
        start = i * 1808 // 11
        x = window(host, start, 8192).cuda()
        ref = window(reference, start, 8192)
        methods = [("original", _forward), ("compiled", compiled)]
        if i % 2:
            methods.reverse()
        row = dict(start=start)
        for name, forward in methods:
            fn = partial(predict, model, x, 2048, 10, forward=forward)
            out, stats = measure(fn, 1, True, 0)
            row[name + "_ms"] = stats["median_s"] * 1000
            row[name + "_cace"] = stats["cace"]
            row[name + "_max_abs"], row[name + "_effect_error"] = check(ref, out)
        rows.append(row)
        save_csv(folder / "reuse.csv", rows)
    print("Reuse totals (ms)", {name: sum(r[name] for r in rows)
                                for name in ("original_ms", "compiled_ms")}, flush=True)


def diagnose(folder, model, host, ref, size, name, forward, *, validate=check):
    label = f"profile-{size}-{name}"
    x = host.cuda()
    fn = partial(predict, model, x, size, 10, forward=forward)
    validate(ref, fn().cpu())
    events = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        events.append(start.elapsed_time(end))
    phases = pipeline(model, host, "cuda", size, 10, 15, forward=forward)
    data = dict(event_ms=events, pipeline_s=phases)
    path = folder / (label + ".json")
    save(path, data)
    trace = folder / (label + ".trace.json")
    try:
        capture(model, host, "cuda", size, 10, trace, forward=forward)
        metrics = analyze(trace)
    except (RuntimeError, ValueError, KeyError, OSError) as exc:
        metrics = dict(gpu_status="error", error=str(exc))
    data["trace"] = metrics
    if metrics["gpu_status"] in ("missing", "error"):
        retry = folder / (label + ".isolated.json")
        try:
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiler:
                fn()
                torch.cuda.synchronize()
            profiler.export_chrome_trace(str(retry))
            metrics = analyze(retry, isolated=True)
        except (RuntimeError, ValueError, KeyError, OSError, AssertionError) as exc:
            metrics = dict(gpu_status="error", error=str(exc))
        data["isolated"] = metrics
    save(path, data)
    times = {key + "_ms": statistics.median(p[key] for p in phases)*1000 for key in phases[0]}
    return dict(batch=size, method=name, **times, event_ms=statistics.median(events),
                gpu_status=metrics["gpu_status"], kernels=metrics.get("kernels"),
                busy_ms=metrics.get("busy_ms"), gaps_ms=metrics.get("gaps_ms"))


def run(folder):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    inputs, classes = load("colored-mnist", 10000, 44, "data")
    host = torch.cat(inputs)
    del inputs
    model = build("resnet100", 28, classes).eval()
    metadata = dict(model_sha256=digest(model.state_dict()), input_sha256=digest(host),
                    torch=torch.__version__, hip=torch.version.hip, hardware=torch.cuda.get_device_name(),
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    seed=42, warmup=5, repeat=15, activities=sorted(map(str, torch.profiler.supported_activities())))
    save(folder / "environment.json", metadata)
    model.cuda()
    print("Serial reference for 10000 pairs", flush=True)
    ref = serial(model, host.cuda(), classes).cpu()
    start = time.perf_counter()
    compiled = torch.compile(_forward, backend="inductor", fullgraph=True)
    metadata["wrapper_s"] = time.perf_counter() - start
    save(folder / "environment.json", metadata)
    rows, failed = [], []
    for pairs, size, order in batches():
        label = f"{pairs}-{size}-{order}"
        print(label, flush=True)
        try:
            stats, error, delta = compare(model, window(host, 0, pairs).cuda(),
                                          window(ref, 0, pairs), size, order, compiled)
        except (RuntimeError, ValueError) as exc:
            print(label, exc, flush=True)
            failed.append(label)
            continue
        base, candidate = stats["original"], stats["compiled"]
        row = dict(pairs=pairs, batch=size, first=order, tail=2*pairs % size,
                   original_ms=base["median_s"]*1000, compiled_ms=candidate["median_s"]*1000,
                   speedup=base["median_s"]/candidate["median_s"], pairs_s=candidate["images_s"]/2,
                   first_compiled_s=candidate["first_s"], original_MiB=base["peak_bytes"]/2**20,
                   compiled_MiB=candidate["peak_bytes"]/2**20, max_abs=error, effect_error=delta)
        save(folder / (label + ".json"), dict(summary=row, measurements=stats))
        rows.append(row)
        save_csv(folder / "large.csv", rows)
        print(row, flush=True)

    winners = {}
    for count in (8192, 10000):
        scores = {}
        for size in sorted({r["batch"] for r in rows if r["pairs"] == count}):
            times = [r["compiled_ms"] for r in rows if r["pairs"] == count and r["batch"] == size]
            if len(times) == 2:
                scores[size] = max(times)
        if scores:
            winners[count] = min(scores, key=scores.get)
    save(folder / "selection.json", dict(winners=winners, missing=failed.copy()))
    try:
        reuse(folder, model, host, ref, compiled)
    except (RuntimeError, ValueError) as exc:
        print("Reuse failed", exc, flush=True)
        failed.append("reuse")
    profiles = []
    for size in sorted({2048, 4096, winners.get(10000, 2048)}):
        for name, forward in [("original", _forward), ("compiled", compiled)]:
            try:
                result = diagnose(folder, model, host, ref, size, name, forward)
                profiles.append(result)
                save_csv(folder / "profiles.csv", profiles)
                print(result, flush=True)
            except (RuntimeError, ValueError) as exc:
                failed.append(f"profile-{size}-{name}")
                print("Profile failed", exc, flush=True)
    save(folder / "status.json", dict(failed=failed, gpu_traces=[r["gpu_status"] for r in profiles]))
    if failed:
        raise SystemExit(f"Incomplete: {failed}")


if __name__ == "__main__":
    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise SystemExit("Expected one visible ROCm GPU")
    output = Path(os.environ["CACE_RUN_DIR"]) / "large"
    output.mkdir()
    run(output)
