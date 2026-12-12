import argparse
import hashlib
import io
import json
import platform
import statistics
import time

import torch

from .bars import classifier, pairs, train
from .engine import predict, serial
from .metrics import effect


def digest(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return hashlib.sha256(buf.getbuffer()).hexdigest()


def measure(fn, repeat, gpu):
    sync = torch.cuda.synchronize if gpu else lambda: None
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
                   cace=effect(red.tolist(), green.tolist()))


def main():
    parser = argparse.ArgumentParser(description="BARS paired inference")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--heavy", action="store_true")
    parser.add_argument("--red", type=float, nargs=2, default=[.9, .1])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pairs", type=int, default=512)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--repeat", type=int, default=3)
    a = parser.parse_args()
    if min(a.pairs, a.batch, a.repeat) < 1 or not all(0 <= p <= 1 for p in a.red):
        parser.error("positive sizes and probabilities in [0,1] required")
    gpu = a.device == "cuda"
    if gpu and not torch.cuda.is_available():
        parser.error("GPU unavailable")
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("highest")
    width = 4096 if a.heavy else 128
    model = classifier(width)
    counts = None if a.heavy else train(model, a.seed, *a.red)
    x = torch.cat(pairs(a.pairs, a.seed + 2)[:2])
    report = dict(options=vars(a), images=len(x), width=width, train_red_counts=counts,
                  trained=not a.heavy, model_sha256=digest(model.state_dict()),
                  input_sha256=digest(x), python=platform.python_version(),
                  system=platform.system(), torch=torch.__version__, cuda=torch.version.cuda,
                  hip=torch.version.hip, hardware=torch.cuda.get_device_name() if gpu else platform.machine())
    model.eval().to(a.device)
    x = x.to(a.device)
    baseline, report["serial"] = measure(lambda: serial(model, x), a.repeat, gpu)
    batched, report["batch"] = measure(lambda: predict(model, x, a.batch), a.repeat, gpu)
    report["max_abs"] = (baseline - batched).abs().max().item()
    report["effect_error"] = abs(report["serial"]["cace"] - report["batch"]["cace"])
    if max(report["max_abs"], report["effect_error"]) > 1e-5:
        raise RuntimeError(f"inference mismatch: {report['max_abs']}, {report['effect_error']}")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except torch.OutOfMemoryError:
        raise SystemExit("OOM: discard run and reduce --pairs or --batch") from None
