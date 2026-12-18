"""One serial K10 study. Run with python -m scripts.k10 in a single GPU allocation."""
from copy import deepcopy
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import torch
from torch import nn

from cace.__main__ import digest
from cace.engine import _forward, predict, serial
from cace.evidence import bits, write
from . import k7,k8,k9
from .k4 import inputs,locate,read,save,selected,timed
from .k6 import MODES
from .k9_runtime import Runner
from .k9_search import Tile,block,choose

NAME = "k10"
TASKS = ["reference","A0","A1","B","A2","C","A3","E","A4","F","A5","D0","D1"]
GRID = {"linear128":(4,2),"warp2":(2,2),"stage1":(4,1),"stage3":(4,3),"warp8":(8,2)}
OPTIONS = [*GRID,"compact","alt","pair"]


def policy(k):
    if k in ("A2","A3","D0"):
        return "B0"
    return "B2" if k in ("A4","A5") else "normal"


def cache_key(k):
    return k if k in ("A1","A3","A5","D0","D1","F","CM") else "shared"


def family(name):
    return "custom" if "_k10" in name.lower() else k9.family(name)


class Candidate(Tile):
    def __init__(self,w,s,b,key):
        super().__init__(w,s,b,"linear128")
        self.key = key
        if key in GRID:
            self.cfg = (128,*GRID[key],False,False)
        elif key == "alt":
            self.w = self.w.transpose(1,2).contiguous()
        elif key not in ("compact","pair"):
            raise ValueError(key)

    def forward(self,x,r=None,resources=None):
        if (x.shape[1:] != (16,28,28) or not 0 < len(x) <= 4096 or
                x.dtype != torch.float32 or (r is not None and
                (r.shape != x.shape or r.dtype != x.dtype or r.device != x.device))):
            raise ValueError("expected a matching 16x28x28 FP32 residual block")
        if self.key in GRID:
            return super().forward(x,r,resources)
        from .k10_conv import launch
        return launch(x,self.w,self.s,self.b,r,self.key,resources)


class Packed(nn.Module):
    def __init__(self,f,a,b):
        super().__init__()
        self.first = Candidate(f.first.packed,f.first.scale,f.first.bias,a)
        self.second = Candidate(f.second.packed,f.scale,f.bias,b)

    def forward(self,x):
        return self.second(self.first(x),x)


def linear(model,a="linear128",b="linear128"):
    net = k7.both(model)
    for i in range(3,19):
        net[i] = Packed(net[i],a,b)
    return net.eval()


class LinearRunner(Runner):
    transform = staticmethod(linear)


def later(model,mid,late,winners=None):
    net = linear(model)
    for i in range(19,52):
        key = winners[i]["winner"] if winners is not None else (mid if i<35 else late)
        if key != "base":
            net[i] = block(model[i],key)
    return net.eval()


@torch.no_grad()
def combinations(root,model,x):
    net = deepcopy(model).cuda()
    zs = [net[:19](part) for part in [x[:4096],x[-3616:]]]
    rows = {}
    for i in range(19,52):
        layer = net[i]
        keys = ["base","fold"] if layer.down else ["base","fold","post"]
        batches = [((z,),layer(z)) for z in zs]
        rows[i] = choose({m:block(model[i],m).cuda() for m in keys},batches)
        zs = [y for _,y in batches]
        save(root/"B-search.json",rows)
    stages = [("base","base"),("post","post"),("fold","fold"),("post","fold"),("fold","post")]
    return {**{f"B{i}":later(model,*s) for i,s in enumerate(stages)},
            "B5":later(model,None,None,rows)}


@torch.no_grad()
def tune(root,model,x):
    from . import k10_conv
    f = k7.both(model).cuda()[3]
    net = deepcopy(model[:4]).cuda()
    zs = [net[:3](part) for part in [x[:4096],x[-3616:]]]
    ys = [net[3].path[:3](z) for z in zs]
    rows = {}
    for i in (0,1):
        args = [(z,) for z in zs] if i==0 else list(zip(ys,zs))
        params = (f.first.packed,f.first.scale,f.first.bias) if i==0 else (
            f.second.packed,f.scale,f.bias)
        candidates = {k:Candidate(*params,k) for k in OPTIONS}
        batches = [(a,candidates["linear128"](*a)) for a in args]
        rows[i] = choose(candidates,batches)
        save(root/"C-search.json",rows)
    return {"linear":linear(model),"tuned":linear(model,rows[0]["winner"],rows[1]["winner"])}


def precision(model):
    p6 = selected(model,locate(model,MODES["pick6"]))
    p0 = selected(model,locate(model,MODES["pick0"]))
    return {"linear":linear(model),"pick6":linear(p6),"post6":later(p6,"post","post"),
            "pick0":linear(p0)}


def reverse_pairs(x):
    return torch.cat([part.flip(0) for part in x.chunk(2)])


def reuse(root,model,host,ref):
    k9.swap(root,model,host,ref,LinearRunner)
    start = perf_counter_ns()
    reordered = reverse_pairs(host)
    runner = LinearRunner(model,reordered)
    torch.cuda.synchronize()
    row = dict(load_ns=perf_counter_ns()-start,input_sha256=digest(reordered))
    for phase,n in [("first",1),("warm",11)]:
        (y,v),row[phase] = timed(runner,n,True)
        k7.evidence(root,f"F-reorder-{phase}","reordered",reverse_pairs(ref),y,v)
    save(root/"F-reorder.json",row)


def execute(root,source,label):
    if label == "reference":
        return k7.execute(root,source,label)
    benchmark,flags = k8.settings(policy(label))
    torch.backends.cudnn.benchmark = benchmark
    model,host,identity = inputs()
    data = read(source)
    if identity != data["identity"] or any(os.getenv(k)!=v for k,v in flags.items()):
        raise ValueError("reference or settings mismatch")
    ref = torch.tensor(data["probabilities"],dtype=torch.float32)
    cfg = dict(**identity,policy=policy(label),flags=flags,cache=cache_key(label),
               benchmark=torch.backends.cudnn.benchmark)
    if label == "CM":
        state = torch.load(os.environ["K10_STATE_DICT"],map_location="cpu",weights_only=True)
        model.load_state_dict(state,strict=True)
        cfg["checkpoint_sha256"] = digest(model.state_dict())
        ref = serial(model.cuda(),host.cuda(),10).cpu()
        model.cpu()
        write(root/"CM.ref.json",bits(ref))
    save(root/f"{label}-config.json",cfg)
    from . import k9_conv
    if label == "F":
        return reuse(root,model,host,ref)
    pipeline = label.startswith("A") or label == "CM"
    if pipeline:
        from . import k7_conv
        runner = LinearRunner(model,host)
        if not runner.fast:
            raise ValueError("unexpected fallback")
        x,forward = runner.x,runner.forward
        nets = {"fp32":model} if label=="CM" else {"both":k7.both(model),"linear":runner.net}
    else:
        x = host.cuda()
        forward = torch.compile(_forward,fullgraph=True)
        if label == "B":
            nets = combinations(root,model,x)
        elif label == "C":
            nets = tune(root,model,x)
        elif label.startswith("D"):
            nets = precision(model)
        elif label == "E":
            nets = {"linear":linear(model)}
        else:
            raise ValueError(label)
    nets = {k:m.cuda().eval() for k,m in nets.items()}
    calls = {k:(lambda m=m:predict(m,x,4096,10,forward=forward)) for k,m in nets.items()}
    if pipeline:
        calls.update(C4=lambda:runner("C4"),C5=lambda:runner("C5"))
        if label != "CM" and int(label[1])%2:
            calls = dict(reversed(list(calls.items())))
    if label == "E":
        calls["preheat"] = calls["linear"]
    last = {}
    k7.benchmark(root,label,calls,ref,"CM" if label=="CM" else "serial",last,preheat=("preheat",))
    if label == "E":
        k9.idle(root,calls["linear"],ref)
        k9.block_times(root,nets["linear"],x)
    for m,net in nets.items():
        if pipeline and m!="linear":
            continue
        for i in range(3 if label=="E" else 1):
            k8.trace(root,f"{label}-{m}-{i}",net,host,forward,last[m],classify=family)


def run(root):
    k9.run(root,sys.modules[__name__])


if __name__ == "__main__":
    if not torch.version.hip or torch.cuda.device_count()!=1:
        raise SystemExit("Expected one visible ROCm GPU")
    folder = Path(os.environ["CACE_RUN_DIR"])/NAME
    if len(sys.argv)==1:
        run(folder)
    else:
        execute(folder,Path(sys.argv[2]),sys.argv[1])
