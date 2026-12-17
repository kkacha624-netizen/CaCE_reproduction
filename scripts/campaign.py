"""K3. One serial queue of isolated workers on one allocated GPU."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import torch

from cace.__main__ import measure
from cace.engine import _forward, predict
from cace.evidence import bits, record, write
from .large import diagnose, save
from .layers import names, report, selected
from .layout import BATCH, accuracy, inputs, summarize, worker
from .residual import replace_blocks
from .sweep import save_csv


def candidates(keys):
    if len(keys) != 99:
        raise ValueError("expected ResNet100")
    late = keys[-34:]
    return [[k] for k in late] + [late[i:i+2] for i in range(0, 34, 2)]


def choose(base, trials):
    if not base["passed"]:
        raise ValueError("invalid starting point")
    for trial in trials:
        if trial["passed"] and trial["ms"] < base["ms"]:
            base = trial
    return base


def explore(keys, evaluate):
    base = evaluate([], "base")
    initial = [evaluate(g, "initial") for g in candidates(keys)]
    current = choose(base, initial)
    ranked = sorted((r for r in initial if r["passed"]), key=lambda r: r["ms"])
    for step in range(3):
        options = [r["keys"] for r in ranked if set(r["keys"]).isdisjoint(current["keys"])]
        trials = [evaluate(current["keys"] + g, f"add{step}") for g in options[:8]]
        best = choose(current, trials)
        if best is current:
            break
        current = best
    return current


def chunked(model, x, batch=BATCH, forward=_forward):
    return torch.cat([forward(model, part, 10) for part in x.split(batch)])


@torch.inference_mode()
def capture_graph(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = fn()

    def replay():
        graph.replay()
        return output

    return replay


def benchmark(folder, name, ref, calls):
    rows = []
    for order in [list(calls), list(reversed(calls))]:
        for method in order:
            output, stats = measure(calls[method], 15, True, 5)
            rows.append(dict(method=method, first=order[0], **stats, **accuracy(ref, output)))
            save(folder / (name + ".json"), rows)
            record(folder, f"{name}-{order[0]}-first-{method}", ref, output, rows[-1])
    return rows


def search(folder, model, x, ref):
    trials = []
    evidence = folder / "trials"
    evidence.mkdir()
    write(evidence / "serial.evidence.json", bits(ref))

    def evaluate(keys, phase):
        candidate = selected(model, keys).cuda()
        out, stats = measure(lambda: predict(candidate, x, BATCH, 10), 3, True, 1)
        row = dict(phase=phase, keys=keys, ms=1000*stats["median_s"], cace=stats["cace"],
                   seconds=stats["seconds"], **accuracy(ref, out))
        row["mean_abs"] = (ref.double() - out.double()).abs().mean().item()
        write(evidence / f"{len(trials)}.evidence.json", dict(trial=row, output=bits(out)))
        trials.append(row)
        save(folder / "search-history.json", trials)
        return row

    best = explore(names(model), evaluate)
    save(folder / "chosen.json", best)
    return selected(model, best["keys"]).cuda()


def experiment(folder, ref_path, label):
    model, host, identity = inputs()
    source = json.loads(ref_path.read_text())
    if source["identity"] != identity:
        raise ValueError("reference mismatch")
    ref = torch.tensor(source["probabilities"], dtype=torch.float32)
    torch.backends.cudnn.benchmark = label == "search"
    x = host.pin_memory().cuda()
    if label == "search":
        base = model
        model = search(folder, model, x, ref)
        base.cuda()
        compiled = torch.compile(_forward, fullgraph=True)
        methods = {"eager": _forward, "compiled": compiled}
        calls = {
            prefix + key: (lambda m=m, f=f: predict(m, x, BATCH, 10, forward=f))
            for prefix, m in [("fp32_", base), ("", model)] for key, f in methods.items()}
        benchmark(folder, label, ref, calls)
        for key, f in methods.items():
            diagnose(folder, model, host, ref, BATCH, label + key, f, validate=accuracy)
    elif label == "fusion":
        from .residual_triton import fused
        from .residual import reference
        # Partial final tile and non-identity parameters exercise indexing and masking.
        a = torch.randn(3, 16, 7, 7, device="cuda")
        args = [a, torch.randn_like(a)] + [
            torch.randn(1, 16, 1, 1, device="cuda") for _ in range(3)]
        torch.testing.assert_close(fused(*args), reference(*args), atol=1e-5, rtol=1e-5)
        base = model.cuda()
        from copy import deepcopy
        candidate = replace_blocks(deepcopy(base), fused)
        benchmark(folder, label, ref, {
            "eager": lambda: predict(base, x, BATCH, 10),
            "triton": lambda: predict(candidate, x, BATCH, 10)})
        diagnose(folder, candidate, host, ref, BATCH, label, _forward, validate=accuracy)
    else:
        model.cuda()
        forward = torch.compile(_forward, fullgraph=True) if label == "graphcompiled" else _forward

        @torch.inference_mode()
        def direct():
            return chunked(model, x, forward=forward)

        expected = direct().clone()
        torch.cuda.synchronize()
        start = time.perf_counter()
        replay = capture_graph(direct)
        torch.cuda.synchronize()
        setup = time.perf_counter() - start
        # Fixed resident input. Do not time a host scalar read inside capture.
        with torch.inference_mode():
            torch.testing.assert_close(replay(), expected, rtol=0, atol=1e-5)
            rows = benchmark(folder, label, ref, {"direct": direct, "replay": replay})
        times = [max(r["median_s"] for r in rows if r["method"] == m)
                 for m in ("direct", "replay")]
        gain = times[0] - times[1]
        save(folder / (label + "-cost.json"), dict(setup_s=setup, gain_s=gain,
             break_even=int(setup/gain)+1 if gain > 0 else None))


SOLVERS = ["default-nchw-fp32-copy", "normal-nchw-bf16-copy",
           "default-nchw-bf16-copy", "find-nchw-bf16-copy", "noigemm-nchw-bf16-copy"]
TASKS = [SOLVERS[0], "search", "fusion", "graphcompiled", "graph", *SOLVERS[1:]]


def update(folder):
    rows = []
    for label in TASKS:
        path = folder / (label + ".json")
        if label in SOLVERS or not path.exists():
            continue
        trials = json.loads(path.read_text())
        for method in sorted({t["method"] for t in trials}):
            pair = [t for t in trials if t["method"] == method]
            rows.append(dict(case=label, method=method,
                             passed=len(pair) == 2 and all(t["passed"] for t in pair),
                             worst_ms=1000*max(t["median_s"] for t in pair),
                             max_abs=max(t["max_abs"] for t in pair),
                             effect_error=max(t["effect_error"] for t in pair),
                             peak_MiB=max(t["peak_bytes"] for t in pair)/2**20))
    save_csv(folder / "paired.csv", rows)
    summarize(folder, SOLVERS)


def run(folder):
    folder.mkdir()
    failures = []
    with TemporaryDirectory(dir=folder) as temp:
        ref = Path(temp) / "reference.json"
        for label in ["reference", *TASKS]:
            env = os.environ.copy()
            for key in ["MIOPEN_FIND_MODE", "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM",
                        "MIOPEN_DEBUG_CONV_WINOGRAD"]:
                env.pop(key, None)
            if label.startswith(("normal-", "find-", "noigemm-")) or label == "search":
                env["MIOPEN_FIND_MODE"] = "NORMAL"
            if label.startswith("noigemm-"):
                env["MIOPEN_DEBUG_CONV_IMPLICIT_GEMM"] = "0"
            print("Running", label, flush=True)
            cmd = [sys.executable, "-m", "scripts.campaign", label, str(ref)]
            if subprocess.run(cmd, env=env, check=False).returncode:
                failures.append(label)
                if label == "reference":
                    raise SystemExit("Missing reference")
            save(folder / "status.json", dict(last=label, failed=failures))
            update(folder)
    from cace.workloads import build
    report(folder, SOLVERS, build("resnet100", 28, 10))
    if failures:
        raise SystemExit(f"Incomplete: {failures}")


if __name__ == "__main__":
    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise SystemExit("Expected one visible ROCm GPU")
    root = Path(os.environ["CACE_RUN_DIR"]) / "campaign"
    if len(sys.argv) == 1:
        run(root)
    else:
        task, path = sys.argv[1:]
        if task in SOLVERS or task == "reference":
            worker(root, Path(path), task, evidence=True)
        else:
            experiment(root, Path(path), task)
