"""Fixed B=4096 factorial study. Run each configuration in a fresh process."""
import argparse
from functools import partial
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import torch

from cace.__main__ import contrast, digest, measure
from cace.engine import _forward, predict, serial
from cace.workloads import build, load
from .large import diagnose, save
from .mapped_input import mapped_input
from .sweep import save_csv

BATCH = 4096


def cases():
    return ["-".join(parts) for parts in product(
        ("default", "normal"), ("nchw", "nhwc"), ("fp32", "bf16"), ("copy", "mapped"))]


def mixed(model, x, classes):
    with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
        logits = model(x)
    if logits.shape != (len(x), classes):
        raise ValueError("unexpected logits shape")
    return logits.float().softmax(1)


def accuracy(ref, out):
    diff = (ref - out).abs()
    error = diff.max().item()
    delta = abs(contrast(ref) - contrast(out))
    return dict(max_abs=error, mean_abs=diff.mean().item(), effect_error=delta,
                passed=error <= 1e-5 and delta <= 1e-5)


def inputs():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    images, classes = load("colored-mnist", 10000, 44, "data")
    host = torch.cat(images)
    model = build("resnet100", 28, classes).eval()
    identity = dict(input_sha256=digest(host), model_sha256=digest(model.state_dict()),
                    hardware=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    hip=torch.version.hip)
    return model, host, identity


def worker(folder, reference, label, *, transform=None, evidence=False):
    model, host, identity = inputs()
    if label == "reference":
        ref = serial(model.cuda(), host.cuda(), 10).cpu()
        save(reference, dict(identity=identity, probabilities=ref.tolist()))
        save(folder / "environment.json", dict(**identity, seed=42, pairs=10000, batch=BATCH,
             warmup=5, repeat=15, reference_cace=contrast(ref),
             commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()))
        return
    source = json.loads(reference.read_text())
    if source["identity"] != identity:
        raise ValueError("reference and worker identity mismatch")
    ref = torch.tensor(source["probabilities"], dtype=torch.float32)
    if transform is not None:
        model = transform(model)
    mode, layout, precision, memory = label.split("-")
    torch.backends.cudnn.benchmark = mode == "normal"
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unavailable")
    if layout == "nhwc":
        host = host.contiguous(memory_format=torch.channels_last)
        model.to(memory_format=torch.channels_last)
    model.cuda()
    torch.cuda.synchronize()
    start = time.perf_counter()
    host = host.pin_memory()
    pin_s = time.perf_counter() - start
    start = time.perf_counter()
    x = mapped_input(host) if memory == "mapped" else host.cuda()
    torch.cuda.synchronize()
    setup_s = time.perf_counter() - start
    if layout == "nhwc" and not x.is_contiguous(memory_format=torch.channels_last):
        raise ValueError("lost channels-last input")
    forward = mixed if precision == "bf16" else _forward
    start = time.perf_counter()
    compiled = torch.compile(forward, backend="inductor", fullgraph=True)
    wrapper_s = time.perf_counter() - start
    methods = {"original": forward, "compiled": compiled}
    results = {}
    if evidence:
        from cace.evidence import record
    for method, call in methods.items():
        fn = partial(predict, model, x, BATCH, 10, forward=call)
        out, timing = measure(fn, 1, True, 0)
        results[method] = dict(first_s=timing["median_s"], first_error=accuracy(ref, out))
        if evidence:
            record(folder, f"{label}-initial-{method}", ref, out,
                   dict(cace=timing["cace"], **results[method]["first_error"]))
    for order in (list(methods), list(reversed(methods))):
        for method in order:
            fn = partial(predict, model, x, BATCH, 10, forward=methods[method])
            out, timing = measure(fn, 15, True, 5)
            results[method][order[0] + "_first"] = dict(**timing, **accuracy(ref, out))
            if evidence:
                record(folder, f"{label}-{order[0]}-first-{method}", ref, out,
                       results[method][order[0] + "_first"])
    save(folder / (label + ".json"), dict(results=results, wrapper_s=wrapper_s,
         pin_s=pin_s, setup_s=setup_s, memory=memory, alias_verified=memory == "mapped",
         find_mode=os.getenv("MIOPEN_FIND_MODE"), benchmark=torch.backends.cudnn.benchmark,
         strides=list(x.stride())))
    # For mapped input, .to("cuda") in pipeline and capture returns the same view.
    source_input = x if memory == "mapped" else host
    del fn, x
    for method, call in methods.items():
        name = label + "-" + method
        profile = diagnose(folder, model, source_input, ref, BATCH, name, call, validate=accuracy)
        save(folder / (name + "-profile.json"), profile)
    torch.cuda.synchronize()


def memory_pairs(rows, profiles):
    totals = {p["method"]: p["total_ms"] for p in profiles}
    index = {r["case"] + "-" + r["method"]: r for r in rows}
    pairs = []
    for key, copy in index.items():
        if not copy["case"].endswith("-copy"):
            continue
        other = key.replace("-copy-", "-mapped-")
        if other not in index or other not in totals or key not in totals:
            continue
        mapped = index[other]
        pairs.append(dict(case=copy["case"][:-5], method=copy["method"],
                          passed=copy["passed"] and mapped["passed"] and mapped["alias_verified"],
                          copy_total_ms=totals[key], mapped_total_ms=totals[other],
                          pipeline_speedup=totals[key] / totals[other],
                          inference_speedup=copy["worst_ms"] / mapped["worst_ms"]))
    return pairs


def summarize(folder, labels=None):
    rows, profiles = [], []
    for label in cases() if labels is None else labels:
        path = folder / (label + ".json")
        if not path.exists():
            continue
        report = json.loads(path.read_text())
        for method, data in report["results"].items():
            trials = [data["original_first"], data["compiled_first"]]
            errors = [*trials, data["first_error"]]
            rows.append(dict(case=label, method=method, passed=all(e["passed"] for e in errors),
                             pin_s=report["pin_s"], setup_s=report["setup_s"],
                             alias_verified=report["alias_verified"],
                             max_abs=max(e["max_abs"] for e in errors),
                             effect_error=max(e["effect_error"] for e in errors),
                             cace=trials[0]["cace"], first_s=data["first_s"],
                             original_first_ms=1000*trials[0]["median_s"],
                             compiled_first_ms=1000*trials[1]["median_s"],
                             worst_ms=1000*max(t["median_s"] for t in trials),
                             peak_MiB=max(t["peak_bytes"] for t in trials)/2**20))
            profile = folder / (label + "-" + method + "-profile.json")
            if profile.exists():
                profiles.append(json.loads(profile.read_text()))
    save_csv(folder / "comparison.csv", rows)
    save_csv(folder / "profiles.csv", profiles)
    save_csv(folder / "memory.csv", memory_pairs(rows, profiles))
    kernels = []
    for profile in profiles:
        name = profile["method"]
        data = json.loads((folder / f"profile-{BATCH}-{name}.json").read_text())
        metrics = data.get("isolated", data["trace"])
        for kernel, stats in metrics.get("kernel_breakdown", {}).items():
            kernels.append(dict(method=name, kernel=kernel, **stats))
    save_csv(folder / "kernels.csv", kernels)
    eligible = [row for row in rows if row["passed"]]
    return min(eligible, key=lambda r: r["worst_ms"], default=None)


def run(folder):
    folder.mkdir()
    failures = []
    with TemporaryDirectory(dir=folder) as temp:
        reference = Path(temp) / "reference.json"
        for label in ["reference", *cases()]:
            env = os.environ.copy()
            env.pop("MIOPEN_FIND_MODE", None)
            if label.startswith("normal-"):
                env["MIOPEN_FIND_MODE"] = "NORMAL"
            print("Running", label, flush=True)
            cmd = [sys.executable, "-m", "scripts.layout", "--worker", label,
                   "--reference", str(reference)]
            result = subprocess.run(cmd, env=env, check=False)
            if result.returncode:
                failures.append(label)
                if label == "reference":
                    raise SystemExit("FP32 reference failed")
            best = summarize(folder)
            save(folder / "status.json", dict(last=label, failed=failures, best=best))
            print("Best so far", best, flush=True)
    if failures:
        raise SystemExit(f"Incomplete: {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["reference", *cases()])
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise SystemExit("Expected one visible ROCm GPU")
    root = Path(os.environ["CACE_RUN_DIR"]) / "layout"
    if args.worker:
        worker(root, args.reference, args.worker)
    else:
        run(root)
