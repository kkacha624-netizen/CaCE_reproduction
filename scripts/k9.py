"""K9 workers. Run once with python -m scripts.k9 under one GPU allocation."""
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, sleep
import traceback

import torch
from torch.profiler import profile, ProfilerActivity

from cace.engine import _forward, predict, serial
from cace.evidence import bits, write
from cace.__main__ import digest
from . import k7,k8
from .k4 import inputs,locate,selected,read,save,timed
from .k6 import MODES
from .k9_search import block, tune
from .k9_runtime import Runner
from .profile_summary import analyze

TASKS = ["reference","A0","A1","E","B","A2","C","A3","D0","A4","F","D1","A5","D2"]
NAME = "k9"


def policy(k):
    if k in ("A2","A3"):
        return "B0"
    if k in ("A4","A5"):
        return "B2"
    return k if k.startswith("D") else "normal"


def cache_key(k):
    return "shared" if k in ("A0","A2","A4","F","E","B","C") else k


def prepare_cache(tmp,k,info,*,name=NAME,key=cache_key):
    cache = tmp/key(k)
    cache.mkdir(exist_ok=True)
    variable = f"CACE_{name.upper()}_CACHE_ROOT"
    if (k == "A0" or (name == "k10" and k == "F")) and os.environ.get(variable):
        import triton
        root = Path(os.environ[variable])
        root.mkdir(mode=0o700,parents=True,exist_ok=True)
        if root.is_symlink() or root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
            raise ValueError("private cache root required")
        spec = (str(torch.__version__),torch.version.hip,triton.__version__,sys.version,
                torch.cuda.get_device_name(),getattr(torch.cuda.get_device_properties(0),"gcnArchName",None))
        h = hashlib.sha256(repr(spec).encode())
        for folder in [Path("scripts"),Path("src/cace")]:
            for f in sorted(folder.glob("*.py")):
                h.update(f.name.encode()+b"\0"+f.read_bytes())
        dest = root/h.hexdigest()
        info.update(key=dest.name,origin="cold")
        size = k8.cache_size(root)
        if dest.is_dir() and size <= k8.LIMIT:
            shutil.copytree(dest,cache,dirs_exist_ok=True)
            info["origin"] = "previous" if k == "A0" else "snapshot"
        elif k == "A0" and size < k8.LIMIT:
            return cache,dest
    return cache,None


def family(name):
    if any(k in name.lower() for k in ("_conv.kd","_k9tile","_k9post")):
        return "custom"
    return k8.family(name)


@torch.inference_mode()
def layers(root,tmp,label,model,x):
    for idx in MODES["pick0"]:
        name = locate(model,[idx])[0]
        i,_,j = name.split(".")
        file = tmp/f"layer-{idx}.pt"
        if not file.exists():
            prefix = deepcopy(model[:int(i)]).cuda()
            path = deepcopy(model[int(i)].path[:int(j)]).cuda()
            xs = [path(prefix(z)).contiguous() for z in [x[:4096],x[-3616:]]]
            torch.save([v.cpu() for v in xs],file.with_suffix(".tmp"))
            file.with_suffix(".tmp").replace(file)
            del prefix,path,xs
        full,tail = torch.load(file,weights_only=True,map_location="cpu")
        conv = deepcopy(model.get_submodule(name)).cuda()
        low = deepcopy(conv).bfloat16()
        for shape,z in [("full",full),("tail",tail),("pad",tail)]:
            tag = f"{label}-{idx}-{shape}"
            key = digest(z)
            n = len(z)
            if shape == "pad":
                z = torch.cat([z,z.new_zeros((480,*z.shape[1:]))])
            z = z.cuda()
            b = z.bfloat16()
            conv(z)
            low(b)
            ref,fp = timed(lambda:conv(z),11,False)
            out,bf = timed(lambda:low(b),11,False)
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True) as prof:
                captured = low(b)
                torch.cuda.synchronize()
            trace = root/f"{tag}.trace.json"
            prof.export_chrome_trace(str(trace))
            expected,actual = ref[:n],out[:n].float()
            def sample(v):
                return [k7.raw64(a) for a in v.flatten()[::v.numel()//64][:64].tolist()]
            save(root/f"{tag}.json",dict(layer=name,input_sha256=key,fp32=fp,bf16=bf,
                 error=(expected-actual).double().abs().max().item(),
                 same=torch.equal(out,captured),reference=sample(expected),out=sample(actual),
                 metrics=analyze(trace,isolated=True)))


def swap(root,model,host,ref,runner_type=Runner):
    runner = runner_type(model,host)
    if not runner.fast:
        raise ValueError("expected fast path")
    changed = deepcopy(model)
    with torch.no_grad():
        changed[3].path[1].bias.add_(0.05)
        changed[4].path[4].running_mean.add_(0.02)
        changed[-1].bias[0].add_(0.25)
    other = serial(changed.cuda(),host.cuda(),10).cpu()
    changed.cpu()
    write(root/"changed.ref.json",bits(other))
    for stage in ["initial","swap","restore"]:
        start = perf_counter_ns()
        if stage != "initial":
            runner.reload(changed if stage=="swap" else model)
        torch.cuda.synchronize()
        row = dict(load_ns=perf_counter_ns()-start)
        for phase,n in [("first",1),("warm",11)]:
            (y,v),row[phase] = timed(runner,n,True)
            k7.evidence(root,f"F-{stage}-{phase}","changed" if stage=="swap" else "serial",
                        other if stage=="swap" else ref,y,v)
        save(root/f"F-{stage}.json",row)


def idle(root,call,ref):
    rows = []
    for rep in range(3):
        for delay in (0,50,500):
            for warm in (0,1):
                sleep(delay/1000)
                pre = None
                if warm:
                    _,pre = timed(call,1,False)
                    del _
                y,t = timed(call,5,True)
                tag = f"idle-{rep}-{delay}-{warm}"
                k7.evidence(root,tag,"serial",ref,y)
                rows.append(dict(tag=tag,pre=pre,**t))
    save(root/"E-idle.json",rows)


@torch.inference_mode()
def block_times(root,net,x):
    rows = {}
    for n in (4096,3616):
        z = net[:3](x[-n:])
        for i in range(3,52):
            layer = net[i]
            layer(z)
            z,stats = timed(lambda:layer(z),11,True)
            rows[f"{i}-{n}"] = stats
    save(root/"E-blocks.json",rows)


def execute(root,source,label):
    if label=="reference":
        return k7.execute(root,source,label)
    benchmark,flags = k8.settings(policy(label))
    torch.backends.cudnn.benchmark = benchmark
    model,host,identity = inputs()
    data = read(source)
    if identity != data["identity"] or any(os.getenv(k)!=v for k,v in flags.items()):
        raise ValueError("reference or settings mismatch")
    ref = torch.tensor(data["probabilities"],dtype=torch.float32)
    cfg = dict(**identity,benchmark=torch.backends.cudnn.benchmark,flags=flags,
               policy=policy(label),cache=cache_key(label))
    x = host.cuda()
    if label=="CM":
        model.load_state_dict(torch.load(os.environ["K9_STATE_DICT"],weights_only=True,
                                         map_location="cpu"),strict=True)
        cfg["checkpoint_sha256"] = digest(model.state_dict())
        ref = serial(model.cuda(),x,10).cpu()
        model.cpu()
        write(root/"CM.ref.json",bits(ref))
    save(root/f"{label}-config.json",cfg)
    if label=="F":
        return swap(root,model,host,ref)
    if label.startswith("D"):
        layers(root,source.parent,label,model,x)
    from . import k7_conv
    if label.startswith("A") or label=="CM":
        del x
        runner = Runner(model,host)
        if not runner.fast:
            raise ValueError("unexpected fallback")
        forward,x = runner.forward,runner.x
        nets = {"both":runner.net}
    else:
        forward = torch.compile(_forward,fullgraph=True)
        nets = {"both":k7.both(model)}
    if label in ("B","C"):
        nets.update(tune(root,label,model,x))
    if label.startswith("D"):
        nets["pick6"] = selected(nets["both"],locate(model,MODES["pick6"]))
    if label=="E":
        nets["F3"] = k7.convert(model,"F3",{})
    if label=="CM":
        nets = {"fp32":model}
    nets = {k:v.cuda().eval() for k,v in nets.items()}
    calls = {k:(lambda net=net:predict(net,x,4096,10,forward=forward)) for k,net in nets.items()}
    if label.startswith("A") or label=="CM":
        calls.update(C4=lambda:runner("C4"),C5=lambda:runner("C5"))
        if label.startswith("A") and int(label[1])%2:
            calls = dict(reversed(list(calls.items())))
    last = {}
    k7.benchmark(root,label,calls,ref,"CM" if label=="CM" else "serial",last)
    if label=="E":
        idle(root,calls["both"],ref)
        block_times(root,nets["both"],x)
    if label!="CM":
        for k,net in nets.items():
            k8.trace(root,f"{label}-{k}",net,host,forward,last[k],classify=family)


def run(root,campaign=None):
    if campaign is None:
        campaign = sys.modules[__name__]
    name = campaign.NAME
    root.mkdir()
    tasks = list(campaign.TASKS)
    if os.environ.get(f"{name.upper()}_STATE_DICT"):
        tasks.insert(9,"CM")
    budget = int(os.environ.get("CACE_BUDGET_S","0"))
    start = perf_counter_ns()
    done,failed,skipped = [],[],[]

    def report():
        save(root/"status.json",dict(tasks=tasks,done=done,failed=failed,skipped=skipped,
             checkpoint="requested" if "CM" in tasks else "not supplied",
             elapsed_ns=perf_counter_ns()-start))

    with TemporaryDirectory(dir=root.parent.parent, prefix=f".{name}-") as temp:
        tmp = Path(temp)
        for i,label in enumerate(tasks):
            left = budget-(perf_counter_ns()-start)/1e9
            if budget and left < 60:
                skipped.extend(tasks[i:])
                break
            report()
            env = os.environ.copy()
            for key in list(env):
                if key.startswith("MIOPEN_DEBUG_CONV_") or key in ("MIOPEN_FIND_MODE","MIOPEN_DEBUG_FIND_ONLY_SOLVER"):
                    env.pop(key)
            env.update(k8.settings(campaign.policy(label))[1])
            print("Running",label,flush=True)
            try:
                info = {}
                cache,dest = prepare_cache(tmp,label,info,name=name,key=campaign.cache_key)
                if label == "A0" or info:
                    save(root/f"{label}-cache.json",info)
                env.update(TORCHINDUCTOR_CACHE_DIR=str(cache/"inductor"),
                           TRITON_CACHE_DIR=str(cache/"triton"),
                           TORCH_LOGS="recompiles,graph_breaks")
                with (root/f"{label}.log").open("w") as log:
                    subprocess.run([sys.executable,"-m",f"scripts.{name}",label,str(tmp/"ref.json")],
                                   check=True,timeout=left if budget else None,env=env,stderr=log)
            except (subprocess.SubprocessError, OSError, ValueError):
                traceback.print_exc()
                failed.append(label)
                if label=="reference":
                    skipped.extend(tasks[i+1:])
                    break
            else:
                done.append(label)
                if dest is not None:
                    try:
                        info["published"] = k8.publish(cache,dest,k8.LIMIT-k8.cache_size(dest.parent))
                        save(root/"A0-cache.json",info)
                    except (OSError,ValueError):
                        traceback.print_exc()
            report()
    report()
    if failed or skipped:
        raise SystemExit(f"Partial {name.upper()}: failed={failed}, skipped={skipped}")


if __name__ == "__main__":
    if not torch.version.hip or torch.cuda.device_count()!=1:
        raise SystemExit("Expected one visible ROCm GPU")
    folder = Path(os.environ["CACE_RUN_DIR"])/"k9"
    if len(sys.argv)==1:
        run(folder)
    else:
        execute(folder,Path(sys.argv[2]),sys.argv[1])
