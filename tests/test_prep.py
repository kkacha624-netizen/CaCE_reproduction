import json
import tempfile
import unittest
from pathlib import Path


class Prep(unittest.TestCase):
    def test_R1(self):
        from cace.report import render
        root = Path("docs/recheck")
        html = render(root, root)
        self.assertIn("1.000×", html)
        with self.assertRaises(ValueError):
            render(root, Path("docs/sirius"))
        with tempfile.TemporaryDirectory() as tmp:
            candidate = Path(tmp)
            row = json.loads((root / "128.json").read_text())
            row["batch"]["seconds"] = [s / 2 for s in row["batch"]["seconds"]]
            target = candidate / "128.json"
            target.write_text(json.dumps(row))
            self.assertIn("2.000×", render(root, candidate, [128]))
            for field in ("model_sha256", "input_sha256", "dtype", "max_abs"):
                replacement = 0.1 if field == "max_abs" else "different"
                target.write_text(json.dumps({**row, field: replacement}))
                with self.assertRaises(ValueError):
                    render(root, candidate, [128])

    def test_P1(self):
        import torch
        from cace.profiling import capture
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            capture(torch.nn.Identity().eval(), torch.eye(2), "cpu", 2, 2, path)
            names = {e["name"] for e in json.loads(path.read_bytes())["traceEvents"]}
            self.assertTrue({"transfer", "predict", "sync", "readback", "contrast"} <= names)

    def test_H1(self):
        from cace.bundle import manifest
        self.assertIn("ba7816bf", manifest({"sample": b"abc"}))

    def test_B4(self):
        from cace.report import read_runs
        runs = read_runs(Path("docs/rtx213"))
        self.assertEqual(set(runs), {1, 8, 16, 32, 64, 128, 256, 512, 1024})
        for batch, row in runs.items():
            self.assertEqual(row["images"], 2048)
            self.assertEqual(row["batch"]["calls"], 2048 // batch)
            self.assertEqual(row["options"]["warmup"], 5)
            self.assertEqual(row["options"]["repeat"], 15)
            self.assertEqual(row["checked_pairs"], 8)
            self.assertEqual(row["model_sha256"], runs[1]["model_sha256"])
            self.assertEqual(row["input_sha256"], runs[1]["input_sha256"])
