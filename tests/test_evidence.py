import json
from tests.test_verify import verify
import unittest
from pathlib import Path


class Evidence(unittest.TestCase):
    def test_saved_reports(self):
        runs = {p.stem: json.loads(p.read_text(encoding="utf8"))
                for folder in ("docs/results", "docs/sirius")
                for p in Path(folder).glob("*.json")}
        for a, b in (("heavy", "heavy512"), ("cpu", "biased"), ("sirius32", "sirius128")):
            for key in ("model_sha256", "input_sha256"):
                self.assertEqual(runs[a][key], runs[b][key])
            self.assertAlmostEqual(runs[a]["batch"]["cace"], runs[b]["batch"]["cace"], delta=1e-5)
        self.assertEqual(runs["balanced"]["input_sha256"], runs["biased"]["input_sha256"])
        self.assertEqual(runs["fixed"]["train_red_counts"], [230, 26])
        self.assertEqual(runs["equal"]["train_red_counts"], [128, 128])
        verify("summary", *(p for folder in ("docs/results", "docs/sirius", "docs/rtx213")
                            for p in Path(folder).glob("*.json")))

    def test_traceability(self):
        spec = Path("specs/inference.md").read_text(encoding="utf8")
        proof = Path("formal/CaCE.lean").read_text(encoding="utf8")
        for line in Path("docs/trace.tsv").read_text(encoding="utf8").splitlines()[1:]:
            tag, theorem, path, test = line.split("\t")
            self.assertIn(f"|{tag}|", spec)
            if theorem != "-":
                self.assertIn(f"theorem {theorem} ", proof)
            self.assertIn(f"def {test}(", Path(path).read_text(encoding="utf8"))
