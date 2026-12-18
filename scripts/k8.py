"""Sequential K8 campaign. Run as python -m scripts.k8 on one ROCm device."""
import hashlib
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import traceback

import torch
from torch import nn

from cace.__main__ import contrast, digest
from cace.engine import _forward, predict, serial
from cace.evidence import bits, write
from . import k7
from .k4 import BATCH, inputs, locate, read, save, selected, timed
from .k6 import MODES, convert
from .sweep import save_csv

TASKS = ["reference","A0","G","C","B0","E","D0","A1","B1","D1","A2",
         "F","B2","A3","D2","A4","A5","B3"]
LIMIT = 512 * 1024**2


def settings(label):
    flags = {}
    if label not in ("reference","B0","B1","D0","F"):
        flags["MIOPEN_FIND_MODE"] = "NORMAL"
    if label in ("B2","B3"):
        flags["MIOPEN_DEBUG_CONV_IMPLICIT_GEMM"] = "0"
    if label == "B3":
        flags["MIOPEN_DEBUG_CONV_WINOGRAD"] = "1"
        flags["MIOPEN_DEBUG_CONV_DIRECT"] = "0"
    if label in ("D1","D2"):
        flags["MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_ASM_FWD_GTC_XDLOPS"] = "1" if label == "D1" else "0"
    return label not in ("reference","B0","D0","F"), flags


class Layout(nn.Module):
    def __init__(self, last):
        super().__init__()
        self.fmt = torch.channels_last if last else torch.contiguous_format

    def forward(self, x):
        return x.contiguous(memory_format=self.fmt)


def layout(model, middle, late):
    net = k7.both(model)
    for start, stop, previous, last in [(19,35,False,middle),(35,52,middle,late)]:
        if last:
            for i in range(start, stop):
                net[i].to(memory_format=torch.channels_last)
        if last != previous:
            net[start] = nn.Sequential(Layout(last), net[start])
    return net.eval()


def padded(forward):
    def call(model, part, classes):
        n = len(part)
        if n < BATCH:
            part = torch.cat([part, part.new_zeros((BATCH-n, *part.shape[1:]))])
        return forward(model, part, classes)[:n]
    return call


def family(name):
    key = name.lower()
    if "transpose" in key:
        return "transpose"
    if "asmconv" in key:
        return "AsmConv"
    if "igemm" in key:
        return "iGEMM-bf16" if "bf16" in key else "iGEMM"
    if "_zn2ck" in key or "ck::" in key:
        return "CK"
    if any(k in key for k in ("_linear", "_residual", "_pair")) and "fused" not in key:
        return "custom"
    return "other"


def trace(root, tag, net, host, forward, y, classify=family):
    k7.profile(root, tag, net, host, forward, y)
    data = read(root/f"{tag}.profile.json")
    groups = {}
    for name, item in data["metrics"].get("kernel_breakdown", {}).items():
        row = groups.setdefault(classify(name), dict(calls=0, ms=0.0))
        for key in row:
            row[key] += item[key]
    save(root/f"{tag}.groups.json", dict(groups=groups,
         usable=data["coverage"] and data["same"],
         total_kernel_ms=sum(v["ms"] for v in groups.values())))


def precision(root, label, model, host, x, forward, ref):
    rows = []
    for key, ids in MODES.items():
        net = selected(model, locate(model, ids)).cuda()
        for size, fn in [("natural",forward), ("padded",padded(forward))]:
            tag = f"{label}-{key}-{size}"
            def call():
                return predict(net, x, BATCH, 10, forward=fn)
            timed(call, 3, False)
            y, stats = timed(call, 5, True)
            y = y.cpu()
            result = k7.evidence(root, tag, "serial", ref, y, ids=ids)
            save(root/f"{tag}.timing.json", stats)
            trace(root, tag, net, host, fn, y)
            for i, (a,b) in enumerate(zip(ref.split(BATCH), y.split(BATCH))):
                d = (a.double()-b.double()).abs()
                rows.append(dict(tag=tag, batch=i, size=len(a), excess=int((d>1e-5).sum()),
                                 max_abs=d.max().item(), cace=result["cace"]))
            save_csv(root/f"{label}.csv", rows)


def bars(root):
    probs = [(p/10, (10-p)/10) for p in (9,7,5,3,1)]
    seeds = range(42,52)
    k7.trained(root, seeds, 1024, probs, eval_offset=1000)
    rows = []
    for i, pair in enumerate(probs):
        for mode in ("serial","eager","compiled"):
            values = []
            for seed in seeds:
                tag = f"C{seed}-{i}"
                if mode == "serial":
                    raw = read(root/f"{tag}.ref.json")
                    values.append(contrast(torch.tensor(raw,dtype=torch.int32).view(torch.float32)))
                else:
                    values.append(read(root/f"{tag}-{mode}-warm.evidence.json")["claim"]["cace"])
            mean = statistics.mean(values)
            half = 2.262157 * statistics.stdev(values) / len(values)**0.5
            rows.append(dict(red=pair[0], mode=mode, mean=mean, variance=statistics.variance(values),
                             lower=mean-half, upper=mean+half))
    save(root/"F.json", rows)
    save_csv(root/"F.csv", rows)


def execute(root, source, label):
    if label == "reference":
        return k7.execute(root, source, label)
    if label == "F":
        return bars(root)
    benchmark, flags = settings(label)
    torch.backends.cudnn.benchmark = benchmark
    model, host, identity = inputs()
    data = read(source)
    if identity != data["identity"]:
        raise ValueError("reference mismatch")
    ref = torch.tensor(data["probabilities"], dtype=torch.float32)
    x = host.cuda()
    if label == "CM":
        model.load_state_dict(torch.load(os.environ["K8_STATE_DICT"], map_location="cpu",
                                         weights_only=True), strict=True)
        identity["model_sha256"] = digest(model.state_dict())
        ref = serial(model.cuda(), x, 10).cpu()
        model.cpu()
        write(root/"CM.ref.json", bits(ref))
    start = perf_counter_ns()
    forward = torch.compile(_forward, fullgraph=True)
    actual = {key:os.environ.get(key) for key in flags}
    if actual != flags:
        raise ValueError("worker settings differ from campaign")
    save(root/f"{label}-config.json", dict(**identity, benchmark=torch.backends.cudnn.benchmark, flags=actual,
         wrapper_ns=perf_counter_ns()-start, cache=cache_key(label)))
    if label.startswith("D"):
        return precision(root, label, model, host, x, forward, ref)
    from . import k7_conv  # register before tracing
    if label == "E":
        nets = {f"E{i}":layout(model,*pair).cuda() for i,pair in enumerate(
                [(False,False),(True,True),(False,True),(True,False)])}
    else:
        nets = {"F3":convert(model,"F3",{}).cuda(), "both":k7.both(model).cuda()}
        if label == "CM":
            nets["fp32"] = model.cuda()
        if label in ("A1","A3","A5"):
            nets = dict(reversed(list(nets.items())))
    calls = {k:(lambda m=m:predict(m,x,BATCH,10,forward=forward)) for k,m in nets.items()}
    if label == "C":
        modes = ["host","gpu","pinned","overlap","resident_gpu","resident_block"]
        pipe = k7.pipeline_calls(nets["both"], host, x, forward)
        calls = {"C0":k7.pipeline_calls(nets["F3"],host,x,forward)["host"]}
        calls.update({f"C{i}":pipe[m] for i,m in enumerate(modes,1)})
    if label == "CM":
        calls["gpu"] = k7.pipeline_calls(nets["both"],host,x,forward)["resident_gpu"]
    last = {}
    k7.benchmark(root,label,calls,ref,"CM" if label == "CM" else "serial",last)
    if label not in ("C","CM"):
        for key, net in nets.items():
            trace(root,f"{label}-{key}",net,host,forward,last[key])


def cache_key(label):
    return "shared" if label in ("A0","A1","A2","C","E") else label


def cache_size(path):
    total = 0
    for p in path.rglob("*"):
        if p.is_symlink() or not (p.is_dir() or p.is_file()):
            raise ValueError("unexpected cache entry")
        total += p.stat().st_size
    return total


def publish(src, dest, limit):
    if cache_size(src) > limit or dest.exists():
        return False
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = shutil.copytree(src, Path(tmp)/"snapshot")
        stage.rename(dest)
    return True


def snapshot():
    import triton
    base = Path(os.environ["CACE_K8_CACHE_ROOT"])
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    if base.is_symlink() or base.stat().st_uid != os.getuid() or base.stat().st_mode & 0o077:
        raise ValueError("cache root must be private")
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    arch = getattr(torch.cuda.get_device_properties(0),"gcnArchName",None)
    spec = (commit,torch.__version__,torch.version.hip,triton.__version__,sys.version,
            torch.cuda.get_device_name(),arch)
    return base/hashlib.sha256(repr(spec).encode()).hexdigest()


def prepare_cache(tmp, label, info):
    cache = tmp/cache_key(label)
    if label == "G":
        source = tmp/"shared"
        info["origin"] = "current"
        if os.environ.get("CACE_K8_CACHE_ROOT"):
            dest = snapshot()
            size = cache_size(dest.parent)
            if dest.is_dir() and size <= LIMIT:
                source = dest
                info["origin"] = "previous"
            elif publish(source, dest, LIMIT-size):
                source = dest
                info["origin"] = "published"
        info["bytes"] = cache_size(source)
        shutil.copytree(source, cache)
    cache.mkdir(exist_ok=True)
    return cache


def run(root):
    root.mkdir()
    tasks = list(TASKS)
    if os.environ.get("K8_STATE_DICT"):
        tasks.insert(4,"CM")
    budget = int(os.environ.get("CACE_BUDGET_S","0"))
    start = perf_counter_ns()
    done,failed,skipped = [],[],[]

    def report():
        save(root/"status.json",dict(tasks=tasks,done=done,failed=failed,skipped=skipped,
             checkpoint="requested" if "CM" in tasks else "not supplied",
             elapsed_ns=perf_counter_ns()-start))

    with TemporaryDirectory(dir=root.parent.parent, prefix=".k8-") as name:
        tmp = Path(name)
        for i,label in enumerate(tasks):
            left = budget-(perf_counter_ns()-start)/1e9
            if budget and left < 60:
                skipped.extend(tasks[i:])
                break
            if label == "G" and "A0" not in done:
                skipped.append(label)
                continue
            report()
            env = os.environ.copy()
            for key in list(env):
                if key.startswith("MIOPEN_DEBUG_CONV_") or key in ("MIOPEN_FIND_MODE","MIOPEN_DEBUG_FIND_ONLY_SOLVER"):
                    env.pop(key)
            env.update(settings(label)[1])
            print("Running",label,flush=True)
            try:
                info = {}
                cache = prepare_cache(tmp,label,info)
                if label == "G":
                    save(root/"G-cache.json",info)
                env.update(TORCHINDUCTOR_CACHE_DIR=str(cache/"inductor"),
                           TRITON_CACHE_DIR=str(cache/"triton"),
                           TORCH_LOGS="recompiles,graph_breaks")
                with (root/f"{label}.log").open("w") as log:
                    subprocess.run([sys.executable,"-m","scripts.k8",label,str(tmp/"ref.json")],
                                   check=True,timeout=left if budget else None,env=env,stderr=log)
            except (subprocess.SubprocessError, OSError, ValueError):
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
        raise SystemExit(f"Partial K8: failed={failed}, skipped={skipped}")


if __name__ == "__main__":
    if not torch.version.hip or torch.cuda.device_count()!=1:
        raise SystemExit("Expected one visible ROCm GPU")
    folder = Path(os.environ["CACE_RUN_DIR"])/"k8"
    if len(sys.argv)==1:
        run(folder)
    else:
        execute(folder,Path(sys.argv[2]),sys.argv[1])
