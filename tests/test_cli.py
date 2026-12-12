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
