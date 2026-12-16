"""Capture one additional inference pass outside benchmark timings."""
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from .engine import _forward, predict
from .metrics import effect


def capture(model, host, device, batch, classes, path, *, forward=_forward):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    activities = [ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities, record_shapes=True) as prof:
        with record_function("transfer"):
            x = host.to(device)
        with record_function("predict"):
            out = predict(model, x, batch, classes, forward=forward)
        with record_function("sync"):
            if device == "cuda":
                torch.cuda.synchronize()
        with record_function("readback"):
            p = out.cpu()
        with record_function("contrast"):
            red, green = p[:, 0].chunk(2)
            effect(red.tolist(), green.tolist())
    # Kineto on Windows can fail to open paths containing Japanese characters.
    with TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(trace))
        with trace.open("rb") as source, path.open("xb") as target:
            copyfileobj(source, target)
