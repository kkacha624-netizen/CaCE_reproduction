import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from scripts.campaign import explore
from scripts.layers import names
from scripts.profile_summary import analyze
from scripts.recover_history import recover
from cace.workloads import build


def audit(*args, reject=False):
    run = subprocess.run(["lake", "env", "lean", "--run", "formal/Audit.lean", *args],
                         text=True, capture_output=True)
    if (run.returncode != 0) != reject or (reject and "REJECT" not in run.stderr):
        raise AssertionError(run.stdout + run.stderr)
    return run.stdout


class Audit(unittest.TestCase):
    def test_pipeline(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile-4096-demo.json"
            trials = [dict(transfer=i/1000, predict=.1, contrast=.001,
                           readback=.002, total=(103+i)/1000) for i in reversed(range(15))]
            data = dict(event_ms=[4, 1, 2, 3, 5], pipeline_s=trials)
            path.write_text(json.dumps(data))
            result = json.loads(audit("pipeline", path))
            self.assertEqual((result["event_ms"], result["total_ms"]), (3, 110))
            trials[5]["total"] += .01
            path.write_text(json.dumps(data))
            audit("pipeline", path, reject=True)

    def test_full_history(self):
        # All alternatives fail I1, so the search must stop after 52 rows.
        rows = []
        serial = [[1065353216] + [0]*9]*20000
        rejected = [[0, 1065353216] + [0]*8]*20000
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            evidence = root / "trials"
            evidence.mkdir()
            (evidence / "serial.evidence.json").write_text(json.dumps(serial))

            def evaluate(keys, phase):
                row = dict(keys=keys, phase=phase, ms=100, seconds=[.1]*3, cace=0,
                           passed=not keys, max_abs=1 if keys else 0,
                           mean_abs=.2 if keys else 0, effect_error=0)
                path = evidence / f"{len(rows)}.evidence.json"
                path.write_text(json.dumps(dict(trial=row, output=rejected if keys else serial)))
                rows.append(row)
                return row

            chosen = explore(names(build("resnet100", 28, 10)), evaluate)
            (root / "chosen.json").write_text(json.dumps(chosen))
            benchmark = root / "search.json"
            benchmark.write_text("[]")
            self.assertEqual(json.loads(recover(root).read_text()), rows)
            with self.assertRaises(FileExistsError):
                recover(root)
            self.assertEqual(benchmark.read_text(), "[]")
            self.assertIn("FULL HISTORY trials=52", audit("history", root))
            (evidence / "0.evidence.json").write_text(json.dumps(dict(trial=rows[0], output=rejected)))
            audit("history", root, reject=True)

    def test_replay(self):
        rows = []

        def evaluate(keys, phase):
            ms = 100 - len(keys)
            row = dict(keys=keys, phase=phase, ms=ms, seconds=[.01, .2, ms/1000],
                       passed=True, max_abs=0, mean_abs=0, effect_error=0)
            rows.append(row)
            return row

        chosen = explore(names(build("resnet100", 28, 10)), evaluate)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "search.json"
            (root / "chosen.json").write_text(json.dumps(chosen))
            path.write_text(json.dumps(rows))
            self.assertIn("76", audit("decisions", root))
            (root / "chosen.json").write_text(json.dumps(rows[0]))
            audit("decisions", root, reject=True)
            (root / "chosen.json").write_text(json.dumps(chosen))
            for bad in [rows[:-1], rows + rows[-1:], [rows[0], rows[2], rows[1], *rows[3:]],
                        [{**rows[0], "ms": 98}, *rows[1:]],
                        [{**rows[0], "passed": False}, *rows[1:]]]:
                path.write_text(json.dumps(bad))
                audit("decisions", root, reject=True)

    def test_profile(self):
        events = [dict(cat="user_annotation", name="predict", ts=1, dur=6),
                  dict(cat="user_annotation", name="sync", ts=7, dur=3)]
        events += [dict(cat="kernel", name="AsmConv", ts=t, dur=d, args={"stream": 0})
                   for t, d in [(0, 1), (1, 4), (3, 1), (4, 2), (9, 3), (10, 2)]]
        with TemporaryDirectory() as tmp:
            trace = Path(tmp) / "demo.trace.json"
            trace.write_text(json.dumps(dict(traceEvents=events)))
            result = analyze(trace)
            path = Path(tmp) / "demo.json"
            path.write_text(json.dumps(dict(trace=result)))
            self.assertIn("kernels=4", audit("profile", trace))
            result["busy_ms"] += .01
            path.write_text(json.dumps(dict(trace=result)))
            audit("profile", trace, reject=True)
