import argparse
import hashlib
import io
import json
import platform
import subprocess
import shutil
import statistics
import time
from pathlib import Path

import torch

from .bars import train
from .workloads import build, load, resolve
from .engine import _forward, predict, serial
from .metrics import effect


def digest(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return hashlib.sha256(buf.getbuffer()).hexdigest()


def subset(rows, count):
    if len(rows) % 2 or not 1 <= count <= len(rows) // 2:
        raise ValueError("invalid number of pairs")
    red, green = rows.chunk(2)
    return torch.cat((red[:count], green[:count]))


def contrast(p):
    red, green = p[:, 0].chunk(2)
    return effect(red.tolist(), green.tolist())


def measure(fn, repeat, gpu, warmup):
    sync = torch.cuda.synchronize if gpu else lambda: None
    for _ in range(warmup):
        fn()
    sync()
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(repeat):
        start = time.perf_counter()
        out = fn()
        sync()
        times.append(time.perf_counter() - start)
        if i + 1 < repeat:
            del out
    peak = torch.cuda.max_memory_allocated() if gpu else None
    p = out.cpu()
    red, green = p[:, 0].chunk(2)
    return p, dict(seconds=times, images_s=len(p) / statistics.median(times),
                   peak_bytes=peak, red_mean=red.double().mean().item(),
                   green_mean=green.double().mean().item(),
                   median_s=statistics.median(times), min_s=min(times), max_s=max(times),
                   stdev_s=statistics.pstdev(times), cace=contrast(p))


def main():
    parser = argparse.ArgumentParser(description="Paired inference")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--sirius", action="store_true", help="Colored-MNIST + ResNet-100")
    parser.add_argument("--dataset", choices=["bars", "colored-mnist"])
    parser.add_argument("--model", choices=["mlp", "resnet100"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--heavy", action="store_true")
    parser.add_argument("--red", type=float, nargs=2, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pairs", type=int, default=512)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--trace", help="export one additional pass to a new Chrome Trace file")
    parser.add_argument("--evidence", help="write final FP32 outputs for Lean to a new *.evidence.json")
    parser.add_argument("--pipeline-repeat", type=int, default=0,
                        help="additional synchronized transfer-through-contrast trials")
    parser.add_argument("--mode", choices=["compare", "benchmark"], default="compare")
    parser.add_argument("--check-pairs", type=int)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--fusion-order", choices=["original-first", "fused-first"])
    variants.add_argument("--compile-order", choices=["original-first", "compiled-first"])
    parser.add_argument("--fold-before-compile", action="store_true")
    parser.add_argument("--order", choices=["serial-first", "batch-first"])
    a = parser.parse_args()
    evidence = a.evidence
    if evidence and (not evidence.endswith(".evidence.json") or Path(evidence).exists()):
        parser.error("expected a new *.evidence.json path")
    if a.pipeline_repeat < 0:
        parser.error("pipeline-repeat must be nonnegative")
    if a.warmup < 0:
        parser.error("warmup must be nonnegative")
    if a.mode == "compare":
        if a.check_pairs is not None:
            parser.error("--check-pairs requires benchmark")
        a.order = a.order or "serial-first"
        checked = a.pairs
    else:
        if a.order:
            parser.error("--order requires compare")
        checked = min(8, a.pairs) if a.check_pairs is None else a.check_pairs
        if not 1 <= checked <= a.pairs:
            parser.error("expected 1 <= check-pairs <= pairs")
    try:
        a.dataset, a.model = resolve(a.sirius, a.dataset, a.model)
        if a.fold_before_compile and not a.compile_order:
            parser.error("--fold-before-compile requires --compile-order")
        if (a.fusion_order or a.compile_order) and (a.model != "resnet100" or a.mode != "benchmark"):
            parser.error("optimization requires ResNet100 benchmark")
        bars_mlp = (a.dataset, a.model) == ("bars", "mlp")
        if a.heavy and not bars_mlp:
            parser.error("--heavy requires bars + mlp")
        trained = bars_mlp and not a.heavy
        if a.red and not trained:
            parser.error("--red requires training")
        a.red = a.red or ([.9, .1] if trained else [])
    except ValueError as exc:
        parser.error(str(exc))
    if min(a.pairs, a.batch, a.repeat) < 1 or not all(0 <= p <= 1 for p in a.red):
        parser.error("positive sizes and probabilities in [0,1] required")
    gpu = a.device == "cuda"
    if gpu and not torch.cuda.is_available():
        parser.error("GPU unavailable")
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        inputs, classes = load(a.dataset, a.pairs, a.seed + 2, a.data_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    x = torch.cat(inputs)
    width = (4096 if a.heavy else 128) if a.model == "mlp" else None
    model = build(a.model, x.shape[-1], classes, width)
    counts = train(model, a.seed, *a.red) if trained else None
    options = vars(a).copy()
    options.pop("data_dir")
    options.pop("trace")
    options.pop("evidence")
    report = dict(options=options, images=len(x), width=width, train_red_counts=counts,
                  classes=classes, dtype="float32", parameters=sum(t.numel() for t in model.parameters()),
                  trained=trained, model_sha256=digest(model.state_dict()),
                  input_sha256=digest(x), python=platform.python_version(),
                  system=platform.system(), torch=torch.__version__, cuda=torch.version.cuda,
                  hip=torch.version.hip, hardware=torch.cuda.get_device_name() if gpu else platform.machine())
    report.update(checked_pairs=checked, os_release=platform.release(),
                  visible_gpus=torch.cuda.device_count() if gpu else 0)
    try:
        git = shutil.which("git")
        if not git:
            raise FileNotFoundError("git")
        report["commit"] = subprocess.check_output(  # noqa: S603 - fixed Git metadata query
            [git, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        report["commit"] = None
    version = Path(__file__).resolve().parents[2] / "VERSION"
    if version.is_file():
        report["commit"] = version.read_text(encoding="ascii").strip()
    model.eval().to(a.device)
    host = x if a.trace or a.pipeline_repeat else None
    x = x.to(a.device)
    candidate_model = model
    forward = _forward

    def run_batch():
        return predict(model, x, a.batch, classes)

    def run_serial():
        return serial(model, x, classes)

    if a.mode == "benchmark":
        baseline = serial(model, subset(x, checked), classes).cpu()
        if a.fusion_order or a.fold_before_compile:
            from .fusion import fold

            if gpu:
                torch.cuda.synchronize()
                allocated = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            candidate_model = fold(model)
            if gpu:
                torch.cuda.synchronize()
            report["fold_s"] = time.perf_counter() - start
            report["fold_extra_peak_bytes"] = torch.cuda.max_memory_allocated() - allocated if gpu else None
            report["fused_sha256"] = digest(candidate_model.state_dict())

        if a.compile_order or a.fusion_order:
            def run_candidate():
                return predict(candidate_model, x, a.batch, classes, forward=forward)

            if a.compile_order:
                if gpu:
                    torch.cuda.synchronize()
                start = time.perf_counter()
                forward = torch.compile(_forward, backend="inductor", fullgraph=True)
                run_candidate()
                if gpu:
                    torch.cuda.synchronize()
                report["compile_first_s"] = time.perf_counter() - start
            variant = "compiled" if a.compile_order else "fused"
            methods = [("batch", run_batch), (variant, run_candidate)]
            if (a.compile_order or a.fusion_order) != "original-first":
                methods.reverse()
            outputs = {}
            for name, fn in methods:
                outputs[name], report[name] = measure(fn, a.repeat, gpu, a.warmup)
            full, candidate = outputs["batch"], outputs[variant]
            sample = subset(candidate, checked)
            errors = dict(max_abs=(full - candidate).abs().max().item(),
                          effect_error=abs(contrast(full) - contrast(candidate)),
                          serial_max_abs=(baseline - sample).abs().max().item(),
                          serial_effect_error=abs(contrast(baseline) - contrast(sample)))
            if max(errors.values()) > 1e-5:
                raise RuntimeError(f"{variant} mismatch: {errors}")
            report["compile_errors" if a.compile_order else "fusion_errors"] = errors
            report["speedup"] = report["batch"]["median_s"] / report[variant]["median_s"]
        else:
            full, report["batch"] = measure(run_batch, a.repeat, gpu, a.warmup)
        batched = subset(full, checked)
    else:
        methods = [("serial", run_serial), ("batch", run_batch)]
        if a.order == "batch-first":
            methods.reverse()
        outputs = {}
        for name, fn in methods:
            outputs[name], report[name] = measure(fn, a.repeat, gpu, a.warmup)
        baseline, batched = outputs["serial"], outputs["batch"]
        full = batched
        report["serial"]["calls"] = len(x)
    report["batch"]["calls"] = (len(x) + a.batch - 1) // a.batch
    report["max_abs"] = (baseline - batched).abs().max().item()
    report["effect_error"] = abs(contrast(baseline) - contrast(batched))
    if max(report["max_abs"], report["effect_error"]) > 1e-5:
        raise RuntimeError(f"inference mismatch: {report['max_abs']}, {report['effect_error']}")
    if a.pipeline_repeat:
        from .profiling import pipeline
        report["pipeline_s"] = pipeline(candidate_model, host, a.device, a.batch, classes,
                                        a.pipeline_repeat, forward=forward)
    if a.trace:
        from .profiling import capture
        capture(candidate_model, host, a.device, a.batch, classes, a.trace, forward=forward)
    if evidence:
        from .evidence import bits, write
        data = dict(schema="cace-v1", report=report, serial=bits(baseline), batch=bits(full))
        if a.compile_order or a.fusion_order:
            data[variant] = bits(candidate)
        write(Path(evidence), data)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except torch.OutOfMemoryError:
        raise SystemExit("OOM: discard run and reduce --pairs or --batch") from None
