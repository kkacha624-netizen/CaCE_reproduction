import json
import subprocess
import sys
import unittest
import tempfile
from pathlib import Path
from tests.test_verify import verify


class CLI(unittest.TestCase):
    def checked_run(self, scope, *args):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.evidence.json"
            out = subprocess.check_output([sys.executable, "-m", "cace", *args,
                                           "--evidence", str(path)])
            report = json.loads(out)
            self.assertEqual(report, json.loads(path.read_text(encoding="utf8"))["report"])
            self.assertIn(scope, verify(path))
            return report

    def test_B1_report(self):
        report = self.checked_run("FULL serial=9/9", "--pairs", "9", "--batch", "4", "--repeat", "2")
        self.assertEqual(report["images"], 18)
        for key in ("serial", "batch"):
            self.assertEqual(len(report[key]["seconds"]), 2)
            self.assertIsNone(report[key]["peak_bytes"])

    def test_B2_subset(self):
        from cace.__main__ import subset
        import torch
        p = torch.tensor([[0.], [1.], [1.], [0.]])
        self.assertEqual(subset(p, 1).flatten().tolist(), [0., 1.])
        with self.assertRaises(ValueError):
            subset(p, 3)

    def test_B3_benchmark(self):
        report = self.checked_run("PARTIAL serial=2/9", "--mode", "benchmark",
                                  "--pairs", "9", "--check-pairs", "2", "--batch", "4",
                                  "--warmup", "0", "--repeat", "2")
        self.assertEqual(report["options"]["batch"], 4)
        self.assertEqual(len(report["batch"]["seconds"]), 2)
        self.assertGreaterEqual(report["batch"]["stdev_s"], 0)
