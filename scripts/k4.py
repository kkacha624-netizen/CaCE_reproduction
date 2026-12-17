"""K4: serial, isolated ROCm experiments. All times in integer nanoseconds unless labeled."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import torch

from cace.__main__ import contrast
from cace.engine import _forward, predict
from cace.evidence import bits, record, write
from .large import diagnose, save
from .layers import names, selected
from .layout import BATCH, inputs, accuracy, worker
from .residual import replace_blocks
from .sweep import save_csv


def front(rows):
    good = [r for r in rows if r["passed"] and r["ids"]]

    def dominates(a, b):
        keys = ("ns", "max_abs", "effect_error")
        return all(a[k] <= b[k] for k in keys) and any(a[k] < b[k] for k in keys)

    return sorted((b for b in good if not any(dominates(a, b) for a in good)),
                  key=lambda r: r["ns"])


def beam(evaluate):
    seeds = [[]] + [[i] for i in range(34)] + [[i, i+1] for i in range(0,34,2)]
    rows = [evaluate(ids) for ids in seeds]
    if not rows[0]["passed"]:
        raise ValueError("ineligible baseline")
    moves = []
    for size, key in [(1, "max_abs"), (2, "ns")]:
        good = [r for r in rows if r["passed"] and len(r["ids"]) == size]
        moves.extend(sorted(good, key=lambda r: r[key])[:4])
    seen = {tuple(ids) for ids in seeds}
    for _ in range(2):
        for parent in front(rows)[:4]:
            for move in moves:
                if not set(parent["ids"]).isdisjoint(move["ids"]):
                    continue
                ids = sorted(parent["ids"] + move["ids"])
                if tuple(ids) not in seen:
                    rows.append(evaluate(ids))
                    seen.add(tuple(ids))
    return dict(rows=rows, selected=[r["ids"] for r in front(rows)[:8]])


def summary(samples):
    ordered = sorted(samples)
    if len(ordered) != 51 or ordered[0] <= 0:
        raise ValueError("expected 51 positive measurements")
    return dict(p50=ordered[25], p95=ordered[48], p99=ordered[50], total=sum(samples),
                outliers=[i for i, t in enumerate(samples) if 10*t > 11*ordered[25]])


def counters():
    # Optional diagnostics only. A missing counter must not look like zero events.
    try:
        from torch._dynamo.utils import counters as counts
        return dict(graphs=counts["stats"].get("unique_graphs"),
                    breaks=sum(counts["graph_break"].values()) if "graph_break" in counts else None)
    except (ImportError, AttributeError, KeyError):
        return None


def timed(call, n, diagnostics):
    samples, gpu, snapshots = [], [], []
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.synchronize()
    for i in range(n):
        if diagnostics:
            snapshots.append(counters())
            events[0].record()
        start = perf_counter_ns()
        out = call()
        if diagnostics:
            events[1].record()
        torch.cuda.synchronize()
        samples.append(perf_counter_ns() - start)
        if diagnostics:
            gpu.append(events[0].elapsed_time(events[1]))
        if i < n-1:
            del out
    return out, dict(samples=samples, event_ms=gpu, counters=snapshots + [counters()] if diagnostics else [])


def locate(model, ids):
    keys = names(model)
    if len(keys) != 99 or ids != sorted(set(ids)) or any(not 0 <= i < 34 for i in ids):
        raise ValueError("unexpected topology or layer id")
    return [keys[65+i] for i in ids]


def search(root, model, x, ref, planner=beam):
    folder = root / "trials"
    folder.mkdir()
    write(folder / "serial.evidence.json", bits(ref))
    rows = []

    def evaluate(ids):
        keys = locate(model, ids)
        m = selected(model, keys).cuda()

        def call():
            return predict(m, x, BATCH, 10)

        call()
        out, stats = timed(call, 3, False)
        y = out.cpu()
        row = dict(ids=ids, layers=keys, samples=stats["samples"], ns=sorted(stats["samples"])[1],
                   cace=contrast(y), **accuracy(ref, y))
        write(folder / f"{len(rows)}.evidence.json", dict(trial=row, output=bits(y)))
        rows.append(row)
        save(root / "progress.json", rows)
        return row

    result = planner(evaluate)
    save(root / "beam.json", result)
    print("Shortlist", result["selected"])


def rounds(root, label, calls, ref=None):
    micro = ref is None
    first = {}
    for name, call in calls.items():
        y, stat = timed(call, 1, not micro)
        first[name] = stat
        if not micro:
            first[name]["accuracy"] = accuracy(ref, y.cpu())
        else:
            first[name]["max_abs"] = (calls["library"]()-y).abs().max().item()
        del y
        for _ in range(5):
            call()
        torch.cuda.synchronize()
    save(root / f"{label}-initial.json", first)
    rows = []
    for cycle, order in enumerate([list(calls), list(reversed(calls))]):
        for name in order:
            print(label, cycle, name, flush=True)
            torch.cuda.reset_peak_memory_stats()
            out, raw = timed(calls[name], 51, True)
            peak = torch.cuda.max_memory_allocated()
            stats = summary(raw["samples"])
            stem = f"{label}-{cycle}-{name}"
            if micro:
                base = calls["library"]()
                err = (base-out).abs().max().item()
                result = dict(max_abs=err, passed=err <= 1e-5)
                del base
            else:
                y = out.cpu()
                result = dict(cace=contrast(y), **accuracy(ref, y))
                record(root, stem, ref, y, result)
            del out
            save(root / (stem + ".round.json"), dict(**raw, stats=stats, peak_bytes=peak,
                 label=label, method=name, cycle=cycle, **result))
            rows.append(dict(method=name, cycle=cycle, **stats, **result, peak_bytes=peak))
            save_csv(root / (label + ".csv"), rows)
    return rows


@torch.inference_mode()
def microbench(root, model, x):
    from .k4_conv import conv
    model.cuda()
    layer = model[3].path[0]
    for size in (BATCH, len(x)%BATCH):
        z = model[:3](x[-size:]).contiguous()
        for tile in (64,128):
            small = torch.randn_like(z[:2])
            torch.testing.assert_close(conv(small, layer.weight, tile), layer(small),
                                       atol=1e-5, rtol=0)
        calls = {"library": lambda: layer(z)}
        for tile in (64,128):
            calls[str(tile)] = lambda t=tile: conv(z, layer.weight, t)
        rounds(root, f"micro{size}", calls)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def experiment(root, reference, label):
    model, host, identity = inputs()
    source = read(reference)
    if identity != source["identity"]:
        raise ValueError("input, weights, or environment mismatch")
    ref = torch.tensor(source["probabilities"], dtype=torch.float32)
    torch.backends.cudnn.benchmark = label not in ("fusion", "micro")
    x = host.pin_memory().cuda()
    if label == "beam":
        return search(root, model, x, ref)
    if label == "micro":
        return microbench(root, model, x)
    if label == "fusion":
        from .residual_triton import fused
        alt = replace_blocks(deepcopy(model), fused)
        keys = []
    else:
        if label.startswith("pick"):
            ids = read(root / "beam.json")["selected"][int(label[4:])]
        else:
            ids = {"block44":[18,19], "block45":[20,21]}[label]
        keys = locate(model, ids)
        alt = selected(model, keys)
    model.cuda()
    alt.cuda()
    save(root / (label + "-config.json"), dict(**identity, layers=keys,
         find=os.getenv("MIOPEN_FIND_MODE"), benchmark=torch.backends.cudnn.benchmark))
    start = perf_counter_ns()
    forward = torch.compile(_forward, backend="inductor", fullgraph=True)
    wrapper = perf_counter_ns()-start
    save(root / (label + "-wrapper.json"), dict(wrapper_ns=wrapper))
    calls = {key: (lambda m=m: predict(m, x, BATCH, 10, forward=forward))
             for key,m in [("fp32",model),("variant",alt)]}
    rounds(root, label, calls, ref)
    if label in ("block45", "fusion"):
        for name, candidate in [("fp32", model), ("variant", alt)]:
            key = label + "-" + name
            report = diagnose(root, candidate, host, ref, BATCH, key, forward, validate=accuracy)
            save(root / (key + "-profile.json"), report)


def collect(root):
    rows = []
    for path in sorted(root.glob("*.round.json")):
        data = read(path)
        rows.append(dict(case=data["label"], method=data["method"], cycle=data["cycle"],
                         passed=data["passed"], max_abs=data["max_abs"],
                         effect_error=data.get("effect_error"), **data["stats"],
                         median_gpu_ms=sorted(data["event_ms"])[25],
                         peak_MiB=data["peak_bytes"]/2**20))
    save_csv(root / "rounds.csv", rows)


def run(root):
    root.mkdir()
    failures = []
    start = perf_counter_ns()
    with TemporaryDirectory(dir=root) as temp:
        ref = Path(temp)/"ref.json"
        tasks = ["reference", "block45", "micro", "fusion", "block44", "beam"]
        for label in tasks:
            env = os.environ.copy()
            for key in ["MIOPEN_FIND_MODE","MIOPEN_DEBUG_CONV_IMPLICIT_GEMM","MIOPEN_DEBUG_CONV_WINOGRAD"]:
                env.pop(key,None)
            if label not in ("reference","fusion","micro"):
                env["MIOPEN_FIND_MODE"] = "NORMAL"
            if label not in ("reference","micro","beam"):
                env["TORCH_LOGS"] = "recompiles,graph_breaks"
            cmd = [sys.executable, "-m", "scripts.k4", label, str(ref)]
            print("Running", label, flush=True)
            code = subprocess.run(cmd, env=env, check=False).returncode
            if code:
                failures.append(label)
            elif label == "beam":
                for i, ids in enumerate(read(root/"beam.json")["selected"]):
                    if ids not in ([18,19],[20,21]):
                        tasks.append(f"pick{i}")
            collect(root)
            save(root / "status.json", dict(last=label, tasks=tasks, failed=failures,
                 elapsed_ns=perf_counter_ns()-start))
            if label == "reference" and code:
                raise SystemExit("reference failed")
    if failures:
        raise SystemExit(f"Incomplete: {failures}")


if __name__ == "__main__":
    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise SystemExit("Expected one visible ROCm GPU")
    folder = Path(os.environ["CACE_RUN_DIR"]) / "k4"
    if len(sys.argv) == 1:
        run(folder)
    elif sys.argv[1] == "reference":
        worker(folder, Path(sys.argv[2]), "reference")
        save(folder / "environment.json", dict(read(folder / "environment.json"),
             repeat=51, search_repeat=3, search_warmup=1, rounds=2))
    else:
        experiment(folder, Path(sys.argv[2]), sys.argv[1])
