"""K5: fixed-shape convolution, compiled feedback and diagnostic probes."""
from itertools import product
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import traceback

import torch
from torch import nn

from cace.engine import _forward, predict
from .k4 import (accuracy, BATCH, collect, diagnose, front, inputs, locate, read,
                 replace_blocks, rounds, save, search, selected, timed, worker)

GRID = [list(t) for t in product((32,64,128,256), (2,4,8), (1,2,3))]
PICKS = [[2,16,17,18,19], [2,6,7,16,17], [2,9,16,17], [2,3,16,17],
         [2,16,17], [2], [3], [10]]
SEEDS = ["C2","C3","E1","E2","E3","E4"]
# B0/C0 are paired controls. B5 is also C1.
CASES = {f"B{i}": (n, [], False) for i,n in enumerate([1,2,16,32], 1)}
CASES.update(C1=(32,[],False), C2=(0,PICKS[0],False), C3=(0,PICKS[6],False),
             C4=(32,PICKS[0],False), C5=(32,PICKS[6],False), C6=(32,[],True),
             C7=(32,PICKS[0],True), C8=(32,PICKS[6],True))
CASES.update({f"E{i}": (0,PICKS[i],False) for i in range(1,5)})


def launch(x, weight, config):
    from .k4_conv import _conv
    import triton
    tile, warps, stages = config
    if (not x.is_cuda or x.device != weight.device or x.dtype != torch.float32
            or weight.dtype != torch.float32 or weight.shape != (16,16,3,3)
            or x.shape[1:] != (16,28,28) or not 0 < len(x) <= 4096):
        raise ValueError("expected GPU FP32 16x28x28 and 16x16x3x3")
    z = x.contiguous()
    out = torch.empty_like(z)
    _conv[(triton.cdiv(784,tile), len(x))](z, weight.contiguous(), out, tile,
                                           num_warps=warps, num_stages=stages)
    return out


class Direct(nn.Module):
    def __init__(self, layer, config):
        super().__init__()
        if (config not in GRID or layer.bias is not None or layer.groups != 1
                or layer.padding_mode != "zeros" or layer.padding != (1,1)
                or layer.dilation != (1,1) or layer.stride != (1,1)
                or layer.weight.shape != (16,16,3,3)):
            raise ValueError("unsupported layer or tuning")
        self.weight = layer.weight
        self.config = config

    def forward(self, x):
        return launch(x, self.weight, self.config)


def transform(model, ids, count, fusion, config):
    if not 0 <= count <= 32:
        raise ValueError("prefix")
    alt = selected(model, locate(model, ids))
    for i in range(count):
        path = alt[3+i//2].path
        j = 3*(i%2)
        path[j] = Direct(path[j], config).eval()
    if fusion:
        from .residual_triton import fused
        alt = replace_blocks(alt, fused)
    return alt.eval()


def choose(rows):
    valid = [r for r in rows if "error" not in r and len(r["errors"]) == 2
             and all(0 <= e <= 1e-5 for e in r["errors"])]
    def score(row):
        full, tail = (sorted(s)[3] for s in row["samples"])
        return 4*full + tail
    return min(valid, key=score)["config"]


@torch.inference_mode()
def tune(root, model, x):
    model.cuda()
    layer = model[3].path[0]
    batches = [model[:3](x[-n:]).contiguous() for n in (BATCH, len(x)%BATCH)]
    refs = [layer(z) for z in batches]
    rows = []
    for config in GRID:
        row = dict(config=config, samples=[], errors=[])
        try:
            for z, base in zip(batches,refs):
                def call():
                    return launch(z, layer.weight, config)
                call()
                out, stats = timed(call, 7, False)
                err = (base-out).abs().max().item()
                if not math.isfinite(err):
                    raise ValueError("nonfinite convolution")
                row["samples"].append(stats["samples"])
                row["errors"].append(err)
        except Exception as exc:
            traceback.print_exc()
            row["error"] = type(exc).__name__
        rows.append(row)
        save(root/"grid.json", rows)
    best = choose(rows)
    save(root/"winner.json", best)
    print("Selected", best)


@torch.inference_mode()
def micro(root, model, x, normal):
    model.cuda()
    layer = model[3].path[0]
    best = read(root/"winner.json")
    compiled = torch.compile(layer, fullgraph=True)
    for n in (BATCH,len(x)%BATCH):
        z = model[:3](x[-n:]).contiguous()
        calls = {"library":lambda: layer(z), "compiled":lambda: compiled(z),
                 "direct":lambda: launch(z, layer.weight, best)}
        rounds(root, f"A{int(normal)}b{n}", calls)


def expand(parents):
    adds = [[0,1],[4,5],[14,15],[20,21],[22,23],[16,17,20],[10],[3]] + parents
    result = []
    for p in parents:
        raw = [p+a for a in adds] + [[j for j in p if j != i] for i in p]
        raw += [[j for j in p if j != i]+[(i+2)%34] for i in p]
        for ids in raw:
            c = sorted(set(ids))
            if 0 < len(c) <= 8 and c not in PICKS and c not in result:
                result.append(c)
    return result


def feedback(root, evaluate):
    parents = []
    for case in SEEDS:
        rows = [read(root/f"{case}-{i}-variant.round.json") for i in range(2)]
        bases = [read(root/f"{case}-{i}-fp32.round.json") for i in range(2)]
        if all(r["passed"] for r in rows+bases):
            parents.append((sum(r["stats"]["p50"] for r in rows), CASES[case][1]))
    ps = [p for _,p in sorted(parents,key=lambda t:t[0])[:2]]
    if not ps:
        raise RuntimeError("no compiled parents")
    rows = [evaluate(ids) for ids in expand(ps)]
    return dict(parents=ps, rows=rows, selected=[r["ids"] for r in front(rows)[:4]])


def capture(model, x):
    states = []
    for i, layer in enumerate(model):
        x = layer(x)
        if 3 <= i < 52:
            states.append(x)
    return x.softmax(1), states


def delta(a,b):
    err = (a-b).abs()
    return dict(max_abs=err.max().item(), mean_abs=err.mean().item(),
                worst=int(err.flatten(1).amax(1).argmax()))


@torch.inference_mode()
def probe(root, label, model, alt, x, ref):
    # Inspect the full original chunk containing the largest compiled error.
    data = read(root/f"{label}-0-variant.evidence.json")
    def matrix(bits):
        return torch.tensor(bits, dtype=torch.int64).int().view(torch.float32)
    target = matrix(data["output"])
    offset = delta(target,ref)["worst"]//BATCH*BATCH
    part = x[offset:offset+BATCH]
    compiled = torch.compile(capture, fullgraph=True)
    results, checks = {}, {}
    for mode, net, fn in [("fp",model,capture),("bf",alt,capture),
                          ("fp_c",model,compiled),("bf_c",alt,compiled)]:
        y, states = fn(net, part)
        results[mode] = states
        if mode.endswith("_c"):
            method = "fp32" if mode == "fp_c" else "variant"
            normal = matrix(read(root/f"{label}-0-{method}.evidence.json")["output"])
            expected = normal[offset:offset+len(part)]
        else:
            expected = _forward(net,part,10).cpu()
        checks[mode] = delta(y.cpu(), expected)
    layers = []
    for i in range(49):
        row = {"block":3+i}
        for a,b in [("fp","bf"),("fp_c","bf_c"),("fp","fp_c"),("bf","bf_c")]:
            row[a+"-vs-"+b] = delta(results[a][i], results[b][i])
        layers.append(row)
    save(root/f"{label}-probe.json",dict(offset=offset, count=len(part), checks=checks,
         exact=all(r["max_abs"] == 0 for r in checks.values()), layers=layers))

def experiment(root, source, label):
    if label == "reference":
        worker(root, source, label)
        save(root/"environment.json", dict(read(root/"environment.json"),
             repeat=51, rounds=2, search_repeat=3, tune_repeat=7))
        return
    model, host, identity = inputs()
    reference = read(source)
    if identity != reference["identity"]:
        raise ValueError("reference mismatch")
    ref = torch.tensor(reference["probabilities"],dtype=torch.float32)
    normal = label != "A0"
    torch.backends.cudnn.benchmark = normal
    x = host.pin_memory().cuda()
    if label == "tune":
        return tune(root, model, x)
    if label in ("A0","A1"):
        return micro(root, model, x, normal)
    if label == "beam":
        return search(root, model, x, ref, lambda evaluate: feedback(root,evaluate))
    if label.startswith("probe"):
        case = label[5:]
        alt = transform(model, CASES[case][1], 0, False, None)
        return probe(root, case, model.cuda(), alt.cuda(), x, ref)
    if label.startswith("D"):
        n, ids, fusion = 0, read(root/"beam.json")["selected"][int(label[1:])], False
    else:
        n, ids, fusion = CASES[label]
    config = read(root/"winner.json") if n else None
    alt = transform(model, ids, n, fusion, config).cuda()
    model.cuda()
    compiled = not label.startswith("B")
    save(root/f"{label}-config.json",dict(**identity, layers=locate(model,ids),
         prefix=n, config=config, fusion=fusion, compiled=compiled,
         find=os.getenv("MIOPEN_FIND_MODE"), benchmark=normal))
    start = perf_counter_ns()
    forward = torch.compile(_forward, fullgraph=True) if compiled else _forward
    save(root/f"{label}-wrapper.json",dict(wrapper_ns=perf_counter_ns()-start))
    calls = {name:(lambda m=m: predict(m,x,BATCH,10,forward=forward))
             for name,m in [("fp32",model),("variant",alt)]}
    rounds(root,label,calls,ref)
    if label in ("B1","B2","B3","B4","C1","C4","C7"):
        for name,net in [("fp32",model),("variant",alt)]:
            key = label+"-"+name
            report = diagnose(root,net,host,ref,BATCH,key,forward,validate=accuracy)
            save(root/f"{key}-profile.json",report)


def run(root):
    root.mkdir()
    tasks = ["reference","tune","C1","C2","C3","C4","A0","A1",
             "B1","B2","B3","B4","C5","C6","C7","C8","E1","E2","E3","E4","beam",
             "probeE1","probeE2","probeE3","probeE4"]
    start = perf_counter_ns()
    budget = int(os.getenv("CACE_BUDGET_S","0"))
    failed, done, skipped = [], [], []

    def checkpoint():
        save(root/"status.json",dict(tasks=tasks,done=done,failed=failed,skipped=skipped,
                                     elapsed_ns=perf_counter_ns()-start))

    with TemporaryDirectory(dir=root) as temp:
        source = Path(temp)/"reference.json"
        for i,label in enumerate(tasks):
            left = budget - (perf_counter_ns()-start)/1e9
            if budget and left < 60:
                skipped.extend(tasks[i:])
                checkpoint()
                break
            checkpoint()
            env = os.environ.copy()
            for key in ("MIOPEN_FIND_MODE","MIOPEN_DEBUG_CONV_IMPLICIT_GEMM",
                        "MIOPEN_DEBUG_CONV_WINOGRAD"):
                env.pop(key,None)
            if label not in ("reference","A0"):
                env["MIOPEN_FIND_MODE"] = "NORMAL"
            if label[0] in "CDE" or label.startswith("probe"):
                env["TORCH_LOGS"] = "recompiles,graph_breaks"
            print("Running",label,flush=True)
            try:
                subprocess.run([sys.executable,"-m","scripts.k5",label,str(source)],
                               env=env,check=True,timeout=left if budget else None)
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
                traceback.print_exc()
                failed.append(label)
            else:
                done.append(label)
                if label == "beam":
                    for j,_ in enumerate(read(root/"beam.json")["selected"]):
                        tasks.insert(i+1+2*j, f"D{j}")
            checkpoint()
            collect(root)
            if "reference" in failed:
                raise SystemExit("reference failed")
    if failed or skipped:
        raise SystemExit(f"Partial run: failed={failed} skipped={skipped}")


if __name__ == "__main__":
    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise SystemExit("Expected one visible ROCm GPU")
    folder = Path(os.environ["CACE_RUN_DIR"])/"k5"
    if len(sys.argv) == 1:
        run(folder)
    else:
        experiment(folder, Path(sys.argv[2]), sys.argv[1])
