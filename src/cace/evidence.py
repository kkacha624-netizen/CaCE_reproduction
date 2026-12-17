"""Lossless FP32 evidence for independent Lean checks, outside timing."""
import json

import torch


def bits(tensor):
    if tensor.dtype != torch.float32 or tensor.ndim != 2:
        raise ValueError("expected FP32 matrix")
    return tensor.detach().cpu().contiguous().view(torch.int32).long().bitwise_and(0xffffffff).tolist()


def write(path, data):
    with path.open("x", encoding="utf8") as out:
        json.dump(data, out, allow_nan=False, separators=(",", ":"))


def record(folder, name, ref, output, stats):
    claim = {k: stats[k] for k in ("max_abs", "effect_error", "cace", "passed")}
    write(folder / (name + ".evidence.json"),
          dict(schema="k3-v1", pairs=len(ref)//2, classes=ref.shape[1], claim=claim,
               serial=bits(ref), output=bits(output)))
