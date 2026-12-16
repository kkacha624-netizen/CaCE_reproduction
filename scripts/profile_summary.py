"""Summarize one CaCE trace per file without exposing raw event details."""
import json
import sys
from pathlib import Path


def summarize(path):
    events = json.loads(Path(path).read_text(encoding="utf-8"))["traceEvents"]
    region, = [e for e in events if e.get("cat") == "gpu_user_annotation"
               and e["name"] == "predict"]
    start = region["ts"]
    stop = start + region["dur"]
    kernels = sorted((e for e in events if e.get("cat") == "kernel"
                      and start <= e["ts"] < stop), key=lambda e: e["ts"])
    if not kernels or len({e["args"]["stream"] for e in kernels}) != 1:
        raise ValueError("Expected kernels on one stream")
    if any(e["ts"] + e["dur"] > stop + 0.01 for e in kernels):
        raise ValueError("Kernel crosses predict boundary")
    conv = [e for e in events if e.get("cat") == "cpu_op" and e["name"] == "aten::conv2d"]
    sizes = sorted({e["args"]["Input Dims"][0][0] for e in conv})
    print(f"{Path(path).name}: conv batch sizes={sizes}, conv calls={len(conv)}")
    print(f"predict={region['dur']/1000:.3f} ms")
    for label, group in [
        ("kernels", kernels),
        ("AsmConv", [e for e in kernels if "AsmConv" in e["name"]]),
        ("BatchNorm", [e for e in kernels if "MIOpenBatchNorm" in e["name"]]),
    ]:
        print(f"  {label}: {len(group)} events, {sum(e['dur'] for e in group)/1000:.3f} ms")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python scripts/profile_summary.py TRACE.json ...")
    for filename in sys.argv[1:]:
        summarize(filename)
