import json
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.large import batches, check, window
from scripts.profile_summary import analyze
from tests.test_audit import audit


class Large(unittest.TestCase):
    def test_partial_gpu_annotation(self):
        events = [dict(cat="user_annotation", name="predict", ts=10, dur=35),
                  dict(cat="user_annotation", name="sync", ts=45, dur=5),
                  dict(cat="gpu_user_annotation", name="predict", ts=40, dur=5)]
        events.extend(dict(cat="kernel", name="conv", ts=t, dur=1, args={"stream": 1})
                      for t in (8, 10, 30, 42, 48, 50))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.json"
            path.write_text(json.dumps(dict(traceEvents=events)))
            result = analyze(path)
            lean = json.loads(audit("aggregate", path))
            self.assertEqual(lean["kernels"], 4)
            self.assertEqual(lean["predict_ms"], 0.04)
            self.assertEqual(result["kernels"], lean["kernels"])
            self.assertEqual(result["predict_ms"], lean["predict_ms"])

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
            self.assertIsNone(json.loads(audit("aggregate", path))["kernels"])
            self.assertEqual(summary["cpu_predict_ms"], 0.2)
            events.append(dict(cat="kernel", name="test", ts=20, dur=50, args={"stream": 0}))
            path.write_text(json.dumps(dict(traceEvents=events)))
            self.assertEqual(analyze(path)["kernels"], 1)
            path = Path(folder) / "demo.isolated.json"
            path.write_text(json.dumps(dict(traceEvents=events[1:])))
            self.assertEqual(analyze(path, isolated=True)["gpu_status"], "isolated")
            self.assertEqual(json.loads(audit("aggregate", path))["gpu_status"], "isolated")
