import json
import subprocess
import sys
import unittest


class CLI(unittest.TestCase):
    def test_B1_report(self):
        out = subprocess.check_output([sys.executable, "-m", "cace", "--pairs", "9",
                                       "--batch", "4", "--repeat", "2"])
        report = json.loads(out)
        self.assertEqual(report["images"], 18)
        self.assertLessEqual(report["max_abs"], 1e-5)
        self.assertLessEqual(report["effect_error"], 1e-5)
        for key in ("serial", "batch"):
            self.assertEqual(len(report[key]["seconds"]), 2)
            self.assertGreater(report[key]["images_s"], 0)
            self.assertIsNone(report[key]["peak_bytes"])

    def test_B2_subset(self):
        from cace.__main__ import subset
        import torch
        p = torch.tensor([[0.], [1.], [1.], [0.]])
        self.assertEqual(subset(p, 1).flatten().tolist(), [0., 1.])
        with self.assertRaises(ValueError):
            subset(p, 3)

    def test_B3_benchmark(self):
        out = subprocess.check_output([sys.executable, "-m", "cace", "--mode", "benchmark",
                                       "--pairs", "9", "--check-pairs", "2", "--batch", "4",
                                       "--warmup", "0", "--repeat", "2"])
        report = json.loads(out)
        self.assertNotIn("serial", report)
        self.assertEqual(report["checked_pairs"], 2)
        self.assertEqual(report["batch"]["calls"], 5)
        self.assertEqual(len(report["batch"]["seconds"]), 2)
        self.assertGreaterEqual(report["batch"]["stdev_s"], 0)
        self.assertLessEqual(report["max_abs"], 1e-5)
