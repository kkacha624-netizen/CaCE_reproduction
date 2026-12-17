import json
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.large import batches, check, window
from scripts.profile_summary import analyze


class Large(unittest.TestCase):
    def test_windows(self):
        x = torch.arange(12).reshape(12, 1)
        self.assertEqual(window(x, 2, 3).flatten().tolist(), [2, 3, 4, 8, 9, 10])
        self.assertEqual(len(list(batches())), 26)
        with self.assertRaises(ValueError):
            check(x.float(), x.float() + 1)

    def test_missing_gpu(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.json"
            events = [dict(cat="user_annotation", name="predict", ts=0, dur=200)]
            path.write_text(json.dumps(dict(traceEvents=events)))
            summary = analyze(path)
            self.assertIsNone(summary["kernels"])
            self.assertEqual(summary["cpu_predict_ms"], 0.2)
            events.append(dict(cat="kernel", name="test", ts=20, dur=50, args={"stream": 0}))
            path.write_text(json.dumps(dict(traceEvents=events)))
            self.assertEqual(analyze(path)["kernels"], 1)
            path.write_text(json.dumps(dict(traceEvents=events[1:])))
            self.assertEqual(analyze(path, isolated=True)["gpu_status"], "isolated")
