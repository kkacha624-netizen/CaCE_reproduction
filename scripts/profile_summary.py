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


def analyze(path, *, isolated=False):
    events = json.loads(Path(path).read_text(encoding="utf-8"))["traceEvents"]
    cpu = {e["name"]: e for e in events if e.get("cat") == "user_annotation"}
    regions = [e for e in events if e.get("cat") == "gpu_user_annotation"
               and e["name"] == "predict"]
    region = cpu.get("predict")
    use_host = region is not None and not isolated
    if not region and len(regions) == 1:
        region = regions[0]
    if isolated:
        # Only for a dedicated capture enclosing exactly one synchronized predict.
        recorded = [e for e in events if e.get("cat") == "kernel"]
        if not recorded:
            return dict(gpu_status="missing", kernels=None)
        first = min(e["ts"] for e in recorded)
        last = max(e["ts"] + e["dur"] for e in recorded)
        region = dict(ts=first, dur=last-first)
    if not region:
        raise ValueError("Missing predict annotation")
    start = region["ts"]
    end = cpu.get("sync", region) if use_host else region
    stop = end["ts"] + end["dur"]
    kernels = sorted((e for e in events if e.get("cat") == "kernel"
                      and start <= e["ts"] < stop), key=lambda e: e["ts"])
    conv = [e for e in events if e.get("cat") == "cpu_op" and e["name"] == "aten::conv2d"]
    sizes = sorted({e["args"]["Input Dims"][0][0] for e in conv
                    if e.get("args", {}).get("Input Dims") and e["args"]["Input Dims"][0]})
    result = dict(conv_sizes=sizes, conv_calls=len(conv), predict_ms=None,
                  busy_ms=None, gaps_ms=None, longest_gap_ms=None, streams=None,
                  kernels=None, gpu_status="missing")
    for event in events:
        if event.get("cat") == "user_annotation" and event["name"] in (
                "transfer", "predict", "sync", "readback", "contrast"):
            result["cpu_" + event["name"] + "_ms"] = event["dur"] / 1000
    if not isolated:
        result["predict_ms"] = (stop - start) / 1000
    if not kernels:
        return result
    busy, gaps, longest = coverage((e["ts"], e["ts"] + e["dur"]) for e in kernels)
    result.update(busy_ms=busy/1000, gaps_ms=gaps/1000, longest_gap_ms=longest/1000,
                  streams=len({e["args"]["stream"] for e in kernels}),
                  gpu_status="host_window" if use_host else "gpu_region")
    if isolated:
        result["gpu_status"] = "isolated"
    by_name = {}
    for event in kernels:
        stats = by_name.setdefault(event["name"], dict(calls=0, ms=0.0))
        stats["calls"] += 1
        stats["ms"] += event["dur"] / 1000
    result["kernel_breakdown"] = dict(sorted(by_name.items(), key=lambda item: -item[1]["ms"]))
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
