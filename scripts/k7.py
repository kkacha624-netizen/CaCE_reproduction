"""One sequential K7 campaign. Raw evidence never goes into the repository."""
from copy import deepcopy
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import traceback

import torch
from torch import nn

from cace.__main__ import contrast, digest
from cace.bars import classifier, pairs, train
from cace.engine import _forward, predict, serial
from cace.evidence import bits, write
from cace.profiling import capture
from .k4 import (BATCH, accuracy, counters, inputs, locate, read, save, selected,
                 summary, timed, worker)
from .k6 import convert, MODES
from .profile_summary import analyze
from .sweep import save_csv

TASKS = ["reference","A0","C","B","E","D0","F","A1","A2","D1","A3","A4","D2","D3"]
PIPE = ["host","gpu","block","pinned","overlap","resident_cpu","resident_gpu","resident_block"]


def residual(*args):
    from .k7_conv import residual as kernel
    return kernel(*args)


class Fused(nn.Module):
    def __init__(self, block):
        super().__init__()
        if block.down or block.training:
            raise ValueError("expected eval identity skip")
        self.first = block.path[0]
        self.second = block.path[3]
        bn = block.path[4]
        scale = bn.weight.detach()*torch.rsqrt(bn.running_var+bn.eps)
        self.register_buffer("scale",scale)
        self.register_buffer("bias",bn.bias.detach()-bn.running_mean*scale)

    def forward(self,x):
        return residual(self.first(x),self.second.packed,self.scale,self.bias,x)


def both(model):
    alt = convert(model,"F3",{})
    for i in range(3,19):
        alt[i] = Fused(alt[i])
    return alt.eval()


def reduce64(y,mode):
    if y.ndim != 2 or len(y)==0 or len(y)%2:
        raise ValueError("expected red and green halves")
    r,g = y[:,0].double().chunk(2)
    d = g-r
    if mode == "block":
        if len(d)%100:
            raise ValueError("expected complete blocks of 100")
        return (d.reshape(-1,100).sum(1).sum()/len(d)).item()
    if mode != "sum":
        raise ValueError(mode)
    return (d.sum()/len(d)).item()


def raw64(x):
    return struct.unpack(">Q",struct.pack(">d",x))[0]


class Buffered:
    """One producer and one consumer. Each slot is released after forward."""
    def __init__(self,host,net,forward):
        if not host.is_pinned():
            raise ValueError("pinned host required")
        self.host,self.net,self.forward = host,net,forward
        self.stream = torch.cuda.Stream()
        self.slots = [torch.empty_like(host[:BATCH],device="cuda") for _ in range(2)]
        self.stream.wait_stream(torch.cuda.current_stream())
        self.free = [None,None]

    @torch.inference_mode()
    def __call__(self):
        consumer = torch.cuda.current_stream()
        out = []
        for i,chunk in enumerate(self.host.split(BATCH)):
            j = i%2
            slot = self.slots[j][:len(chunk)]
            with torch.cuda.stream(self.stream):
                if self.free[j] is not None:
                    self.stream.wait_event(self.free[j])
                slot.copy_(chunk,non_blocking=True)
                ready = self.stream.record_event()
            consumer.wait_event(ready)
            out.append(self.forward(self.net,slot,10))
            self.free[j] = consumer.record_event()
        y = torch.cat(out)
        if not y.isfinite().all():
            raise ValueError("nonfinite probabilities")
        return y


def pipeline_calls(net,host,x,forward):
    pinned = host.pin_memory()
    buffered = Buffered(pinned,net,forward)

    def step(mode):
        if mode == "overlap":
            y = buffered()
        else:
            if mode == "pinned":
                data = pinned.cuda(non_blocking=True)
            else:
                data = x if mode.startswith("resident") else host.cuda()
            y = predict(net,data,BATCH,10,forward=forward)
        if mode in ("host","resident_cpu"):
            value = contrast(y.cpu())
        else:
            value = reduce64(y,"block" if mode.endswith("block") else "sum")
        return y,value
    return {mode:(lambda mode=mode:step(mode)) for mode in PIPE}


def evidence(root,stem,reference,ref,y,value=None,**info):
    y = y.cpu()
    result = dict(reference=reference,cace=contrast(y),**accuracy(ref,y),**info)
    if value is not None:
        result.update(value=raw64(value),aggregate=value)
    write(root/f"{stem}.evidence.json",dict(output=bits(y),claim=result))
    return result


def benchmark(root,label,calls,ref,reference="serial",last=None,preheat=()):
    initial,rows = {},[]
    for name,fn in calls.items():
        _,data = timed(fn,1,True)
        initial[name] = data
        timed(fn,5,False)
        save(root/f"{label}-initial.json",initial)
    for cycle,order in enumerate([list(calls),list(reversed(calls))]):
        for name in order:
            stem = f"{label}-{cycle}-{name}"
            print(stem,flush=True)
            torch.cuda.reset_peak_memory_stats()
            if name in preheat:
                _,pre = timed(calls[name],1,True)
                del _
            out,raw = timed(calls[name],51,True)
            if name in preheat:
                raw["pre"] = pre
            peak = torch.cuda.max_memory_allocated()
            y,value = out if isinstance(out,tuple) else (out,None)
            metrics = evidence(root,stem,reference,ref,y,value)
            # Prediction-only rows may precede reductions in the same CSV.
            # Keep the evidence schema unchanged and leave those CSV cells empty.
            metrics.setdefault("value", None)
            metrics.setdefault("aggregate", None)
            if cycle and last is not None:
                last[name] = y.cpu()
            stats = summary(raw["samples"])
            save(root/f"{stem}.round.json",dict(**raw,stats=stats,peak=peak,stem=stem))
            rows.append(dict(case=label,method=name,cycle=cycle,**metrics,**stats,peak=peak))
            save_csv(root/f"{label}.csv",rows)
            del out,y
    return rows


def profile(root,name,model,host,forward,expected):
    path = root/f"{name}.trace.json"
    x = host.cuda()
    _,events = timed(lambda:predict(model,x,BATCH,10,forward=forward),5,True)
    event = round(sorted(events["event_ms"])[2]*1e6)
    actual = capture(model,host,"cuda",BATCH,10,path,forward=forward)
    metrics = analyze(path)
    busy = round((metrics.get("busy_ms") or 0)*1e6)
    n = metrics.get("kernels") or 0
    same = torch.equal(actual.view(torch.int32),expected.view(torch.int32))
    credible = n>=500 and event>0 and 8*event<=10*busy<=12*event
    save(root/f"{name}.profile.json",dict(events=events,event_ns=event,busy_ns=busy,
         count=n,coverage=credible,same=same,metrics=metrics))
    write(root/f"{name}.capture.json",bits(actual))
    print(name,"coverage",credible,"same",same,"kernels",n,flush=True)


def trained(root, seeds=(42,43), count=256, conditions=((0.9,0.1),(0.5,0.5),(0.1,0.9)),
            eval_offset=2):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    forward = torch.compile(_forward,fullgraph=True)
    shared = classifier(128).eval().cuda()
    for seed in seeds:
        red,green,_ = pairs(count,seed+eval_offset)
        host = torch.cat([red,green])
        x = host.cuda()
        for index,probs in enumerate(conditions):
            tag = f"C{seed}-{index}"
            torch.manual_seed(seed)
            net = classifier(128)
            counts = train(net,seed,*probs)
            config = dict(red_counts=counts,seed=seed,red=probs,
                          input_sha256=digest(host),model_sha256=digest(net.state_dict()))
            ref = serial(net.cuda(),x,2).cpu()
            write(root/f"{tag}.ref.json",bits(ref))
            start = perf_counter_ns()
            shared.load_state_dict(net.state_dict(),strict=True)
            torch.cuda.synchronize()
            config["load_ns"] = perf_counter_ns()-start
            save(root/f"{tag}-config.json",config)
            for mode,fn in [("eager",_forward),("compiled",forward)]:
                def call():
                    return predict(shared,x,128,2,forward=fn)
                first,cold = timed(call,1,True)
                out,warm = timed(call,11,True)
                for phase,y in [("first",first),("warm",out)]:
                    evidence(root,f"{tag}-{mode}-{phase}",tag,ref,y,**config)
                save(root/f"{tag}-{mode}.json",dict(first=cold,warm=warm))


def checkpoint(root,path):
    model,host,identity = inputs()
    state = torch.load(path,map_location="cpu",weights_only=True)
    model.load_state_dict(state,strict=True)
    identity["model_sha256"] = digest(model.state_dict())
    save(root/"CM-config.json",identity)
    x = host.cuda()
    ref = serial(model.cuda(),x,10).cpu()
    write(root/"CM.ref.json",bits(ref))
    alt = convert(model.cpu(),"F3",{}).cuda()
    model.cuda()
    forward = torch.compile(_forward,fullgraph=True)
    calls = {k:(lambda m=m:predict(m,x,BATCH,10,forward=forward))
             for k,m in [("fp32",model),("F3",alt)]}
    benchmark(root,"CM",calls,ref,"CM")


def reuse(root,model,x,forward,ref):
    net = convert(model,"F3",{}).cuda()
    # Same shapes and module instance, independent state change.
    changed = deepcopy(model)
    with torch.no_grad():
        changed[-1].bias[0].add_(0.25)
    alt = convert(changed,"F3",{}).cuda()
    other = serial(changed.cuda(),x,10).cpu()
    write(root/"changed.ref.json",bits(other))
    states = {"initial":convert(model,"F3",{}).state_dict(),"changed":alt.state_dict()}
    for phase,key,batch in [("cold","initial",4096),("resize","initial",2048),
                            ("swap","changed",4096),("restore","initial",4096)]:
        start = perf_counter_ns()
        net.load_state_dict(states[key],strict=True)
        torch.cuda.synchronize()
        load_ns = perf_counter_ns()-start
        def call():
            return predict(net,x,batch,10,forward=forward)
        y,cold = timed(call,1,True)
        out,warm = timed(call,11,True)
        for kind,z in [("first",y),("warm",out)]:
            evidence(root,f"F-{phase}-{kind}","changed" if key=="changed" else "serial",
                     other if key=="changed" else ref,z,batch=batch)
        save(root/f"F-{phase}.json",dict(first=cold,warm=warm,batch=batch,load_ns=load_ns))

def cache_key(label):
    return label if label in ("A2","A3","D2","D3") else "shared"


def execute(root,source,label):
    if label=="reference":
        worker(root,source,label)
        data = read(source)
        write(root/"serial.ref.json",bits(torch.tensor(data["probabilities"],dtype=torch.float32)))
        save(root/"environment.json",dict(read(root/"environment.json"),repeat=51,cycles=2))
        return
    if label=="C":
        return trained(root)
    torch.backends.cudnn.benchmark = label not in ("D0","D2")
    if label=="CM":
        return checkpoint(root,os.environ["K7_STATE_DICT"])
    model,host,identity = inputs()
    src = read(source)
    if identity != src["identity"]:
        raise ValueError("reference mismatch")
    ref = torch.tensor(src["probabilities"],dtype=torch.float32)
    start = perf_counter_ns()
    x = host.cuda()
    torch.cuda.synchronize()
    upload = perf_counter_ns()-start
    start = perf_counter_ns()
    forward = torch.compile(_forward,fullgraph=True)
    wrapper = perf_counter_ns()-start
    save(root/f"{label}-config.json",dict(**identity,cache=cache_key(label),
         upload_ns=upload,wrapper_ns=wrapper,benchmark=torch.backends.cudnn.benchmark))
    if label=="F":
        return reuse(root,model,x,forward,ref)
    if label=="B":
        net = convert(model,"F3",{}).cuda()
        return benchmark(root,label,pipeline_calls(net,host,x,forward),ref)
    if label.startswith("D"):
        for key,ids in MODES.items():
            tag = f"{label}-{key}"
            net = selected(model,locate(model,ids)).cuda()
            def call():
                return predict(net,x,BATCH,10,forward=forward)
            timed(call,3,False)
            y,stats = timed(call,5,True)
            y = y.cpu()
            evidence(root,tag,"serial",ref,y,ids=ids)
            save(root/f"{tag}.timing.json",stats)
            profile(root,tag,net,host,forward,y)
        return
    if label=="E":
        from . import k7_conv  # load the Triton kernel before tracing
        nets = {"F3":convert(model,"F3",{}).cuda(),"both":both(model).cuda()}
    else:
        nets = {"F0":convert(model,"F0",{}).cuda(),"F3":convert(model,"F3",{}).cuda(),
                "fp32":model.cuda()}
        keys = list(nets)
        offset = int(label[1])%3
        nets = {k:nets[k] for k in keys[offset:]+keys[:offset]}
    calls = {k:(lambda m=m:predict(m,x,BATCH,10,forward=forward)) for k,m in nets.items()}
    last = {}
    benchmark(root,label,calls,ref,last=last if label=="E" else None)
    if label=="E":
        for k,m in nets.items():
            profile(root,f"E-{k}",m,host,forward,last[k])


def run(root):
    root.mkdir()
    tasks = list(TASKS)
    if os.environ.get("K7_STATE_DICT"):
        tasks.insert(4,"CM")
    budget = int(os.environ.get("CACE_BUDGET_S","0"))
    start = perf_counter_ns()
    done,failed,skipped = [],[],[]

    def report():
        save(root/"status.json",dict(tasks=tasks,done=done,failed=failed,skipped=skipped,
             checkpoint="requested" if "CM" in tasks else "not supplied",
             elapsed_ns=perf_counter_ns()-start))

    with TemporaryDirectory(dir=root) as name:
        tmp = Path(name)
        for i,label in enumerate(tasks):
            left = budget-(perf_counter_ns()-start)/1e9
            if budget and left < 60:
                skipped.extend(tasks[i:])
                break
            report()
            env = os.environ.copy()
            for key in ("MIOPEN_FIND_MODE","MIOPEN_DEBUG_CONV_IMPLICIT_GEMM","MIOPEN_DEBUG_CONV_WINOGRAD"):
                env.pop(key,None)
            if label not in ("reference","C","D0","D2"):
                env["MIOPEN_FIND_MODE"]="NORMAL"
            cache = tmp/cache_key(label)
            env.update(TORCHINDUCTOR_CACHE_DIR=str(cache/"inductor"),
                       TRITON_CACHE_DIR=str(cache/"triton"),
                       TORCH_LOGS="recompiles,graph_breaks")
            print("Running",label,flush=True)
            try:
                with (root/f"{label}.log").open("w") as log:
                    subprocess.run([sys.executable,"-m","scripts.k7",label,str(tmp/"ref.json")],
                                   check=True,timeout=left if budget else None,env=env,stderr=log)
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
                traceback.print_exc()
                failed.append(label)
                if label=="reference":
                    skipped.extend(tasks[i+1:])
                    break
            else:
                done.append(label)
            report()
    report()
    if failed or skipped:
        raise SystemExit(f"Partial K7: failed={failed}, skipped={skipped}")


if __name__ == "__main__":
    if not torch.version.hip or torch.cuda.device_count()!=1:
        raise SystemExit("Expected one visible ROCm GPU")
    folder = Path(os.environ["CACE_RUN_DIR"])/"k7"
    if len(sys.argv)==1:
        run(folder)
    else:
        execute(folder,Path(sys.argv[2]),sys.argv[1])
