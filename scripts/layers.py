"""K2: layer attribution, selective BF16 and FP32 solver experiments."""
from collections import Counter
from copy import deepcopy
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from torch import nn

from cace.engine import predict
from cace.workloads import build
from .layout import BATCH, accuracy, inputs, save, save_csv, summarize, worker


def names(model):
    return [n for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]


class Cast(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.dtype = dtype

    def forward(self, x):
        return x.to(self.dtype)


def selected(model, keys):
    result = deepcopy(model)
    for key in keys:
        parent, _, leaf = key.rpartition(".")
        conv = result.get_submodule(key)
        if not isinstance(conv, nn.Conv2d):
            raise ValueError(key)
        setattr(result.get_submodule(parent), leaf, nn.Sequential(
            Cast(torch.bfloat16), conv.bfloat16(), Cast(torch.float32)).eval())
    return result


def configurations(keys):
    return {
        "default-nchw-fp32-copy": [],
        "normal-nchw-bf16-copy": [],
        "normal-nchw-fp32-copy": [],
        "find-nchw-fp32-copy": [],
        "nowino-nchw-fp32-copy": [],
        "normal-nchw-early-copy": keys[1:33],
        "normal-nchw-middle-copy": keys[33:65],
        "normal-nchw-late-copy": keys[65:],
    }


def shapes(model):
    expected = []
    for batch in (BATCH,)*4 + (3616,):
        side = 28
        for key in names(model):
            conv = model.get_submodule(key)
            expected.append((key, [batch, conv.in_channels, side, side], list(conv.weight.shape)))
            side //= conv.stride[0]
    return expected


def attribute(events, expected):
    ops = sorted((e for e in events if e.get("cat") == "cpu_op"
                  and e["name"] == "aten::miopen_convolution"), key=lambda e: e["ts"])
    ids = Counter(e.get("args", {}).get("External id") for e in events
                  if e.get("cat") == "cpu_op")
    links = {}
    if len(ops) == len(expected):
        for i, (op, (key, x, w)) in enumerate(zip(ops, expected)):
            args = op.get("args", {})
            ident = args.get("External id")
            if args.get("Input Dims", [])[:2] != [x, w]:
                links.clear()
                break
            if ident and ids[ident] == 1:
                links[ident] = (key, i // 99, x, args.get("Input type", ["?"])[0])
    launches = [e["args"] for e in events if e.get("cat") == "cuda_runtime"
                and e.get("args", {}).get("correlation")]
    counts = Counter(a["correlation"] for a in launches)
    runtime = {a["correlation"]: a.get("External id") for a in launches
               if counts[a["correlation"]] == 1}
    rows = {}
    for e in events:
        if e.get("cat") != "kernel":
            continue
        args = e.get("args", {})
        ident = args.get("External id") or runtime.get(args.get("correlation"))
        key, chunk, dims, dtype = links.get(ident, ("?", -1, [], "?"))
        kernel = e["name"]
        if key == "?" and "transpose" not in kernel.lower():
            continue
        row = rows.setdefault((key, chunk, kernel), dict(
            layer=key, chunk=chunk, shape=dims, dtype=dtype, kernel=kernel,
            transpose="transpose" in kernel.lower(), calls=0, ms=0.0))
        row["calls"] += 1
        row["ms"] += e["dur"] / 1000
    return list(rows.values())


def report(folder, labels, model):
    rows = []
    coverage = {}
    expected = shapes(model)
    for label in labels:
        for method in ("original", "compiled"):
            name = label + "-" + method
            path = folder / f"profile-{BATCH}-{name}.trace.json"
            coverage[name] = 0
            if not path.exists():
                continue
            try:
                events = json.loads(path.read_text(encoding="utf8"))["traceEvents"]
                result = attribute(events, expected)
            except (ValueError, KeyError, OSError) as exc:
                print(name, exc)
                continue
            coverage[name] = len({(r["layer"], r["chunk"]) for r in result if r["layer"] != "?"})
            rows.extend(dict(method=name, **r) for r in result)
    save_csv(folder / "layers.csv", rows)
    save(folder / "coverage.json", coverage)
    return coverage


def screen(folder, reference):
    model, host, identity = inputs()
    source = json.loads(reference.read_text())
    if source["identity"] != identity:
        raise ValueError("reference mismatch")
    ref = torch.tensor(source["probabilities"], dtype=torch.float32)
    model.cuda()
    x = host.cuda()
    rows = []

    def check(keys, phase):
        out = predict(selected(model, keys), x, BATCH, 10).cpu()
        row = dict(phase=phase, layer=keys[-1], count=len(keys), **accuracy(ref, out))
        rows.append(row)
        save_csv(folder / "screen.csv", rows)
        return row

    singles = [check([key], "single") for key in names(model)]
    chosen = []
    for row in sorted(singles, key=lambda r: max(r["max_abs"], r["effect_error"])):
        if row["passed"] and check(chosen + [row["layer"]], "add")["passed"]:
            chosen.append(row["layer"])
    save(folder / "chosen.json", chosen)


def run(folder):
    folder.mkdir()
    model = build("resnet100", 28, 10)
    configs = configurations(names(model))
    failures = []
    with TemporaryDirectory(dir=folder) as temp:
        ref = Path(temp) / "ref.json"
        for label in ["reference", "screen", *configs, "normal-nchw-greedy-copy"]:
            if "greedy" in label:
                path = folder / "chosen.json"
                if not path.exists() or not (keys := json.loads(path.read_text())):
                    print("No eligible greedy selection")
                    break
                configs[label] = keys
            save(folder / "configs.json", configs)
            env = os.environ.copy()
            env.pop("MIOPEN_FIND_MODE", None)
            env.pop("MIOPEN_DEBUG_CONV_WINOGRAD", None)
            if label.startswith(("normal-", "find-", "nowino-")) or label == "screen":
                env["MIOPEN_FIND_MODE"] = "NORMAL"
            if label.startswith("nowino-"):
                env["MIOPEN_DEBUG_CONV_WINOGRAD"] = "0"
            print("Running", label)
            cmd = [sys.executable, "-m", "scripts.layers", label, str(ref)]
            if subprocess.run(cmd, env=env).returncode:
                failures.append(label)
                if label == "reference":
                    raise SystemExit("Missing reference")
            best = summarize(folder, configs)
            save(folder / "status.json", dict(last=label, failed=failures, best=best))
    coverage = report(folder, configs, model)
    if any(n != 495 for n in coverage.values()):
        print("Partial attribution, inspect coverage.json", coverage)
    if failures or not all(coverage.values()):
        raise SystemExit(f"Check status.json and coverage.json: {failures}, {coverage}")


if __name__ == "__main__":
    root = Path(os.environ["CACE_RUN_DIR"]) / "layers"
    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise SystemExit("Expected one visible ROCm GPU")
    if len(sys.argv) == 1:
        run(root)
    else:
        label, ref = sys.argv[1:]
        if label == "screen":
            screen(root, Path(ref))
        else:
            keys = json.loads((root / "configs.json").read_text()).get(label)
            worker(root, Path(ref), label, transform=partial(selected, keys=keys) if keys else None)
