"""K6. Isolated one-device workers; all artifacts belong to the private run."""
from copy import deepcopy
from collections import Counter
import hashlib
from itertools import product
import math
import os
import re
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import traceback

import torch
from torch import nn

from cace.engine import predict, _forward
from cace.evidence import record, bits, write
from cace.__main__ import contrast
from .k4 import (BATCH, accuracy, collect, diagnose, inputs, locate, read, rounds,
                 save, selected, timed, worker)
from .k5 import PICKS, choose

GRID = dict(A=["flat","pair"], B=["flat","wide"], L=["flat","wide"],
            C=["flat","pair"])
FINAL = ["F"+str(i) for i in range(7)]
# benchmark / isolated cache / tail first / repetition
REPRO = ["D"+str(b)+str(c)+str(t)+str(r) for r,t,c,b in product(range(2),repeat=4)]
MODES = {"fp32":[], "pick0":PICKS[0], "pick6":PICKS[6]}


def launch(*args):
    if args[4] == "base" and not args[5]:
        from .k5 import launch as original
        return original(args[0],args[1],[128,4,2])
    from .k6_conv import launch as execute
    return execute(*args)


class Conv(nn.Module):
    def __init__(self, layer, cfg, bn=None):
        super().__init__()
        c = layer.in_channels
        if (layer.training or c not in (16,32,64) or layer.out_channels != c
                or layer.bias is not None or layer.stride != (1,1) or layer.groups != 1
                or layer.kernel_size != (3,3) or layer.dilation != (1,1)
                or layer.padding != (1,1) or layer.padding_mode != "zeros"
                or cfg not in (("pair","flat","base") if c == 16 else ("flat","wide"))):
            raise ValueError("unsupported convolution")
        self.cfg = cfg
        self.fused = bn is not None
        w = layer.weight.detach()
        if cfg != "base":
            w = w.flatten(2).permute(2,1,0)
        self.register_buffer("packed",w.contiguous())
        if bn is not None:
            if bn.training or bn.num_features != c or c != 16:
                raise ValueError("incompatible BN")
            scale = bn.weight.detach()*torch.rsqrt(bn.running_var+bn.eps)
            bias = bn.bias.detach()-bn.running_mean*scale
        else:
            scale, bias = torch.ones(c), torch.zeros(c)
        self.register_buffer("scale",scale)
        self.register_buffer("bias",bias)

    def forward(self,x):
        return launch(x,self.packed,self.scale,self.bias,self.cfg,self.fused)


def plan(label, winners):
    if label not in FINAL:
        raise ValueError(label)
    improved = label in ("F1","F4","F5","F6")
    later = label in ("F2","F4","F6")
    fused = label in ("F3","F5","F6")
    early = winners["A"] if improved else "base"
    return dict(first=(winners["C"] if fused and improved else early),
                second=early, middle=winners["B"] if later else None,
                late=winners["L"] if later else None, fused=fused)


def convert(model,label,winners):
    p = plan(label,winners)
    alt = deepcopy(model)
    for i in range(3,52):
        path = alt[i].path
        for j in (0,3):
            if i < 19:
                cfg = p["first" if j == 0 else "second"]
            else:
                cfg = p["middle" if i < 35 else "late"]
            if cfg is None or path[j].stride != (1,1):
                continue
            fuse = p["fused"] and i < 19 and j == 0
            path[j] = Conv(path[j],cfg,path[1] if fuse else None)
            if fuse:
                path[1],path[2] = nn.Identity(),nn.Identity()
    return alt.eval()


@torch.inference_mode()
def tune(root,key,model,x):
    index = dict(A=3,B=20,L=36,C=3)[key]
    path = model[index].path
    base = path[:3] if key == "C" else path[0]
    prefix = model[:index].cuda()
    batches = [prefix(x[-n:]).contiguous() for n in (BATCH,len(x)%BATCH)]
    candidates = [(cfg,Conv(path[0],cfg,path[1] if key=="C" else None).eval().cuda())
                  for cfg in GRID[key]]
    # The two controls are measured independently of the candidate ranking.
    base = base.cuda()
    controls = [("library",base)]
    if key in ("A","C"):
        controls.append(("base",Conv(path[0],"base",path[1] if key=="C" else None).eval().cuda()))
    refs = [base(z) for z in batches]
    rows = []
    for cfg,fn in candidates+controls:
        row = dict(config=cfg,errors=[],samples=[])
        try:
            for z,y in zip(batches,refs):
                fn(z)
                out,stat = timed(lambda:fn(z),7,False)
                err = (out-y).abs().max().item()
                if not math.isfinite(err):
                    raise ValueError("nonfinite output")
                row["samples"].append(stat["samples"])
                row["errors"].append(err)
        except Exception as exc:
            traceback.print_exc()
            row["error"] = type(exc).__name__
        rows.append(row)
        save(root/f"{key}-progress.json",rows)
    winner = choose(rows[:len(candidates)])
    save(root/f"{key}.json",dict(rows=rows[:len(candidates)],controls=rows[len(candidates):],
                                 winner=winner))
    print(key,winner)


def distribution(ref,y):
    diff = (y.double()-ref.double()).abs()
    ordered = diff.flatten().sort().values
    over = diff > 1e-5
    return dict(images=int(over.any(1).sum()),elements=int(over.sum()),
                quantiles=[ordered[(len(ordered)*q+999)//1000-1].item()
                           for q in (950,990,999)],
                sha256=hashlib.sha256(bytes(y.contiguous().view(torch.uint8).flatten().tolist())).hexdigest())


@torch.inference_mode()
def reproduce(root,label,model,x,ref):
    forward = torch.compile(_forward,fullgraph=True)
    tail = bool(int(label[3]))
    for name,ids in MODES.items():
        print("K6 MODEL",name,file=sys.stderr,flush=True)
        net = selected(model,locate(model,ids)).cuda()
        first = x[-(len(x)%BATCH):] if tail else x[:BATCH]
        start = perf_counter_ns()
        forward(net,first,10)
        y = predict(net,x,BATCH,10,forward=forward).cpu()
        elapsed = perf_counter_ns()-start
        stats = dict(**accuracy(ref,y),cace=contrast(y))
        stem = f"{label}-{name}"
        record(root,stem,ref,y,stats)
        data = dict(**distribution(ref,y),**stats,first_ns=elapsed,ids=ids,
                    benchmark=bool(int(label[1])),isolated=bool(int(label[2])),tail=tail)
        save(root/f"{stem}.json",data)
        # Collect the actual kernels on a separate, unchanged forward.
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                repeat = predict(net,x,BATCH,10,forward=forward)
                torch.cuda.synchronize()
            path = root/f"{stem}.trace.json"
            prof.export_chrome_trace(str(path))
            events = [e["name"] for e in read(path)["traceEvents"] if e.get("cat")=="kernel"]
            data.update(profile_equal=torch.equal(repeat.cpu(),y),kernels=events)
        except Exception as exc:
            traceback.print_exc()
            data["profile_error"] = type(exc).__name__
        save(root/f"{stem}.json",data)
        print(stem,data["images"],data["sha256"],"kernels",len(data.get("kernels",[])))


def execute(root,source,label):
    if label == "reference":
        worker(root,source,label)
        data = read(source)
        write(root/"serial.evidence.json",bits(torch.tensor(data["probabilities"],dtype=torch.float32)))
        save(root/"environment.json",dict(read(root/"environment.json"),repeat=51,rounds=2))
        return
    model,host,identity = inputs()
    data = read(source)
    if identity != data["identity"]:
        raise ValueError("identity mismatch")
    ref = torch.tensor(data["probabilities"],dtype=torch.float32)
    x = host.pin_memory().cuda()
    torch.backends.cudnn.benchmark = label not in REPRO or label[1]=="1"
    if label in GRID:
        return tune(root,label,model,x)
    if label in REPRO:
        return reproduce(root,label,model,x,ref)
    from . import k6_conv  # load Triton definitions before Dynamo starts
    winners = {k:read(root/f"{k}.json")["winner"] for k in GRID if (root/f"{k}.json").exists()}
    alt = convert(model,label,winners).cuda()
    model.cuda()
    save(root/f"{label}-config.json",dict(**identity,**plan(label,winners)))
    forward = torch.compile(_forward,fullgraph=True)
    calls = {key:(lambda m=m:predict(m,x,BATCH,10,forward=forward))
             for key,m in [("fp32",model),("variant",alt)]}
    rounds(root,label,calls,ref)
    for key,m in [("fp32",model),("variant",alt)]:
        stem = label+"-"+key
        report = diagnose(root,m,host,ref,BATCH,stem,forward,validate=accuracy)
        save(root/f"{stem}-profile.json",report)


def environment(label,tmp):
    env = os.environ.copy()
    for key in ("MIOPEN_FIND_MODE","MIOPEN_DEBUG_CONV_IMPLICIT_GEMM","MIOPEN_DEBUG_CONV_WINOGRAD"):
        env.pop(key,None)
    if label != "reference" and (label not in REPRO or label[1]=="1"):
        env["MIOPEN_FIND_MODE"] = "NORMAL"
    if label in REPRO:
        folder = tmp/(label if label[2]=="1" else "shared")
        env.update(TORCHINDUCTOR_CACHE_DIR=str(folder/"inductor"),
                   TRITON_CACHE_DIR=str(folder/"triton"),TORCH_LOGS="output_code,recompiles")
    return env


def compare_code(root, labels):
    rows = []
    for label in labels:
        if label not in REPRO:
            continue
        code = {name:[] for name in MODES}
        current = None
        with (root/f"{label}.log").open(encoding="utf8",errors="replace") as log:
            for line in log:
                if line.startswith("K6 MODEL "):
                    current = line.split()[-1]
                elif current in code and "[__output_code]" in line:
                    body = line.split("[__output_code]",1)[1].strip()
                    if body and not body.startswith(("#","Output code")):
                        code[current].append(re.sub(r"0x[0-9a-fA-F]+","ADDR",body))
        for name,lines in code.items():
            data = read(root/f"{label}-{name}.json")
            kernels = Counter(data.get("kernels",[]))
            digest = hashlib.sha256("\n".join(lines).encode()).hexdigest() if lines else None
            rows.append(dict(label=label,model=name,output=data["sha256"],passed=data["passed"],
                             images=data["images"],code_sha256=digest,code_lines=len(lines),
                             bf16_lines=sum("bfloat16" in s for s in lines) if lines else None,
                             kernels=dict(kernels),profile_equal=data.get("profile_equal")))
    for row in rows:
        baseline = next(r for r in rows if r["model"] == row["model"])
        row["vs"] = baseline["label"]
        for key in ("output","code_sha256","kernels"):
            row[key+"_equal"] = (row[key] == baseline[key] if row[key] and baseline[key] else None)
    save(root/"comparison.json",rows)


def run(root):
    root.mkdir()
    budget = int(os.environ.get("CACE_BUDGET_S","0"))
    start = perf_counter_ns()
    tasks = ["reference",*GRID,"F0","F1","F3","F2","D1000","D1001","F6","F4","F5"]
    tasks += [k for k in REPRO if k not in tasks]
    done,failed,skipped = [],[],[]

    def checkpoint():
        save(root/"status.json",dict(tasks=tasks,done=done,failed=failed,
                                      skipped=skipped,elapsed_ns=perf_counter_ns()-start))

    with TemporaryDirectory(dir=root) as folder:
        tmp = Path(folder)
        for i,label in enumerate(tasks):
            left = budget-(perf_counter_ns()-start)/1e9
            if budget and left < 60:
                skipped.extend(tasks[i:])
                break
            print("Running",label,flush=True)
            checkpoint()
            try:
                with (root/f"{label}.log").open("w") as err:
                    subprocess.run([sys.executable,"-m","scripts.k6",label,str(tmp/"ref.json")],
                                   env=environment(label,tmp),stderr=err,check=True,
                                   timeout=left if budget else None)
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
                failed.append(label)
                print("Failed",label,"see",label+".log",flush=True)
                if label == "reference":
                    skipped.extend(tasks[i+1:])
                    break
            else:
                done.append(label)
            checkpoint()
            collect(root)
            if label in REPRO:
                compare_code(root,done)
    checkpoint()
    if failed or skipped:
        raise SystemExit(f"Partial run: failed={failed}, skipped={skipped}")


if __name__ == "__main__":
    if not torch.version.hip or torch.cuda.device_count()!=1:
        raise SystemExit("Expected one visible ROCm GPU")
    directory = Path(os.environ["CACE_RUN_DIR"])/"k6"
    if len(sys.argv)==1:
        run(directory)
    else:
        execute(directory,Path(sys.argv[2]),sys.argv[1])
