"""Summarize one CaCE trace per file without exposing raw event details."""
import json
import sys
from pathlib import Path


def coverage(intervals):
    """Union duration, internal gaps and longest gap in trace time units."""
    ordered = sorted(intervals)
    start, end = ordered[0]
    gaps = longest = 0
    for left, right in ordered[1:]:
        gap = max(0, left - end)
        gaps += gap
        longest = max(longest, gap)
        end = max(end, right)
    return end - start - gaps, gaps, longest


def analyze(path):
    events = json.loads(Path(path).read_text(encoding="utf-8"))["traceEvents"]
    region, = [e for e in events if e.get("cat") == "gpu_user_annotation"
               and e["name"] == "predict"]
    start = region["ts"]
    stop = start + region["dur"]
    kernels = sorted((e for e in events if e.get("cat") == "kernel"
                      and start <= e["ts"] < stop), key=lambda e: e["ts"])
    if not kernels:
        raise ValueError("No GPU kernels in predict")
    if any(e["ts"] + e["dur"] > stop + 0.01 for e in kernels):
        raise ValueError("Kernel crosses predict boundary")
    conv = [e for e in events if e.get("cat") == "cpu_op" and e["name"] == "aten::conv2d"]
    sizes = sorted({e["args"]["Input Dims"][0][0] for e in conv
                    if e.get("args", {}).get("Input Dims") and e["args"]["Input Dims"][0]})
    busy, gaps, longest = coverage((e["ts"], e["ts"] + e["dur"]) for e in kernels)
    result = dict(conv_sizes=sizes, conv_calls=len(conv), predict_ms=region["dur"]/1000,
                  busy_ms=busy/1000, gaps_ms=gaps/1000, longest_gap_ms=longest/1000,
                  streams=len({e["args"]["stream"] for e in kernels}))
    for event in events:
        if event.get("cat") == "user_annotation" and event["name"] in (
                "transfer", "predict", "sync", "readback", "contrast"):
            result["cpu_" + event["name"] + "_ms"] = event["dur"] / 1000
    for label, group in [
        ("kernels", kernels),
        ("AsmConv", [e for e in kernels if "AsmConv" in e["name"]]),
        ("BatchNorm", [e for e in kernels if "MIOpenBatchNorm" in e["name"]]),
    ]:
        result[label] = len(group)
        result[label + "_ms"] = sum(e["dur"] for e in group)/1000
    return result


def summarize(path):
    print(Path(path).name, json.dumps(analyze(path), indent=2))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python scripts/profile_summary.py TRACE.json ...")
    for filename in sys.argv[1:]:
        summarize(filename)
