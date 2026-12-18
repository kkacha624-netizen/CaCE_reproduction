"""Use the same FP32 activation for all candidates of each local experiment."""
from copy import deepcopy
import math
from statistics import median
import torch
from torch import nn

from cace.fusion import fold
from . import k6,k7
from .k4 import save,timed

GRID = {"linear64":(64,2,2,False,False), "linear128":(128,4,2,False,False),
        "wide":(256,4,3,False,False), "tile":(64,2,2,True,False),
        "inside":(64,2,2,True,True)}


class Tile(nn.Module):
    def __init__(self,w,s,b,key):
        super().__init__()
        self.cfg = GRID[key]
        self.register_buffer("w",w.flatten(2).permute(2,1,0).contiguous())
        self.register_buffer("s",s.contiguous())
        self.register_buffer("b",b.contiguous())

    def forward(self,x,r=None,resources=None):
        from .k9_conv import launch
        return launch(x,self.w,self.s,self.b,r,self.cfg,resources)


class Second(nn.Module):
    def __init__(self,fused):
        super().__init__()
        self.layer = fused

    def forward(self,x,r):
        f = self.layer
        return k7.residual(x,f.second.packed,f.scale,f.bias,r)


class Early(nn.Module):
    def __init__(self,fused,a,b):
        super().__init__()
        f = fused.first
        self.first = f if a == "base" else Tile(f.packed,f.scale,f.bias,a)
        self.second = Second(fused) if b == "base" else Tile(
            fused.second.packed,fused.scale,fused.bias,b)

    def forward(self,x):
        return self.second(self.first(x),x)


class Post(nn.Module):
    def __init__(self,original,custom):
        super().__init__()
        b = deepcopy(original)
        if custom:
            for i in [0,3]:
                b.path[i] = k6.Conv(b.path[i],"flat")
        self.path = b.path[:4]
        bn = b.path[4]
        s = bn.weight.detach()*torch.rsqrt(bn.running_var+bn.eps)
        self.register_buffer("s",s.contiguous())
        self.register_buffer("b",(bn.bias.detach()-bn.running_mean*s).contiguous())

    def forward(self,x):
        from .k9_conv import post
        return post(self.path(x),self.s,self.b,x)


def block(original,mode):
    if mode == "base" or (original.down and mode in ("post","custom")):
        return deepcopy(original)
    if mode == "fold":
        return fold(original)
    if mode not in ("post","custom"):
        raise ValueError(mode)
    return Post(original,mode=="custom").eval()


def choose(candidates,inputs):
    rows = {}
    best = None
    for key,fn in candidates.items():
        row = {}
        score = 0
        ok = True
        for args,ref in inputs:
            n = len(args[0])
            resources = {}
            if isinstance(fn,Tile):
                fn(*args,resources=resources)
            else:
                fn(*args)
            y,t = timed(lambda:fn(*args),11,False)
            err = (y-ref).abs().max().item()
            if not math.isfinite(err):
                raise ValueError("nonfinite output")
            row[str(n)] = dict(**t,error=err,resources=resources)
            score += (4 if n==4096 else 1)*median(t["samples"])
            ok &= err <= 1e-5
        rows[key] = row
        if ok and (best is None or score < best[0]):
            best = score,key
    if best is None:
        raise ValueError("no eligible implementation")
    return dict(**rows,winner=best[1])


@torch.no_grad()
def tune(root,label,model,x):
    from . import k9_conv
    net = deepcopy(model).cuda()
    rows = {}
    if label == "B":
        f = k7.both(model).cuda()[3]
        zs = [net[:3](part) for part in [x[:4096],x[-3616:]]]
        ys = [net[3].path[:3](z) for z in zs]
        for i,base in enumerate([f.first,Second(f)]):
            args = [(z,) for z in zs] if i==0 else list(zip(ys,zs))
            inputs = [(a,base(*a)) for a in args]
            params = (f.first.packed,f.first.scale,f.first.bias) if i==0 else (
                f.second.packed,f.scale,f.bias)
            rows[i] = choose(dict(base=base,**{k:Tile(*params,k) for k in GRID}),inputs)
        alt = k7.both(model)
        for i in range(3,19):
            alt[i] = Early(alt[i],rows[0]["winner"],rows[1]["winner"])
        result = {"tuned":alt.eval()}
    else:
        zs = [net[:19](part) for part in [x[:4096],x[-3616:]]]
        modes = ["fold","post","custom","mixed"]
        result = {m:k7.both(model) for m in modes}
        for i in range(19,52):
            layer = net[i]
            keys = ["base","fold"] if layer.down else ["base","fold","post","custom"]
            inputs = [((z,),layer(z)) for z in zs]
            rows[i] = choose({m:block(model[i],m).cuda() for m in keys},inputs)
            for m in modes:
                result[m][i] = block(model[i],rows[i]["winner"] if m=="mixed" else m)
            zs = [y for _,y in inputs]
            save(root/"C-search.json",rows)
    save(root/f"{label}-search.json",rows)
    return result
