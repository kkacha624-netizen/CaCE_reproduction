import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def verify(*args, reject=False):
    result = subprocess.run(["lake", "env", "lean", "--run", "formal/Verify.lean", *args],
                            capture_output=True, text=True)
    if (result.returncode != 0) != reject or (reject and "REJECT" not in result.stderr):
        raise AssertionError(result.stdout + result.stderr)
    return result.stdout


class Verification(unittest.TestCase):
    def test_k3_rejected_candidate(self):
        import torch
        from cace.evidence import record
        from cace.__main__ import contrast
        from scripts.layout import accuracy

        with tempfile.TemporaryDirectory() as temp:
            a = torch.full((20000, 10), 0.1)
            b = a.clone()
            b[-1, 0], b[-1, 1] = 0.2, 0.
            record(Path(temp), "k3", a, b, dict(cace=contrast(b), **accuracy(a, b)))
            path = Path(temp) / "k3.evidence.json"
            self.assertIn("I1=false", verify(path))
            data = json.loads(path.read_text(encoding="utf8"))
            data["claim"]["passed"] = True
            path.write_text(json.dumps(data), encoding="utf8")
            verify(path, reject=True)

    def test_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "run.evidence.json"
            subprocess.check_output([sys.executable, "-m", "cace", "--pairs", "3",
                                     "--repeat", "1", "--evidence", str(path)])
            self.assertIn("FULL", verify(path))
            original = path.read_text(encoding="utf8")
            for field in ("cace", "nan", "count", "error", "swap"):
                data = json.loads(original)
                if field == "cace":
                    data["report"]["batch"]["cace"] += 0.01
                elif field == "nan":
                    data["batch"][0][0] = 2143289344
                elif field == "count":
                    data["batch"].pop()
                elif field == "error":
                    data["report"]["max_abs"] = 0.000009
                else:
                    data["batch"][0].reverse()
                path.write_text(json.dumps(data), encoding="utf8")
                verify(path, reject=True)
