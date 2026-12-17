import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import subprocess
import torch
from cace.workloads import build

from scripts.k4 import beam, front, summary, run, locate, rounds, collect


def check(mode, path, fail=False):
    p = subprocess.run(["lake", "env", "lean", "--run", "formal/K4Check.lean", mode, str(path)],
                       text=True, capture_output=True)
    if (p.returncode != 0) != fail or (fail and "REJECT" not in p.stderr):
        raise AssertionError(p.stdout + p.stderr)


class K4(unittest.TestCase):
    def test_controls_and_rounds(self):
        model = build("resnet100", 28, 10)
        self.assertEqual(locate(model, [18,19,20,21]),
                         ["44.path.0","44.path.3","45.path.0","45.path.3"])
        ref = torch.tensor([[.2,.8],[.6,.4]])
        order = []
        def fake(call, n, diagnostics):
            order.append(call.__name__)
            return ref, dict(samples=list(range(1,n+1)), event_ms=[1]*n, counters=[None]*(n+1))
        with TemporaryDirectory() as tmp, patch("scripts.k4.timed", fake), \
                patch("torch.cuda.synchronize"), patch("torch.cuda.reset_peak_memory_stats"), \
                patch("torch.cuda.max_memory_allocated", return_value=0):
            root = Path(tmp)
            rounds(root, "test", {"fp32":list,"variant":tuple}, ref)
            collect(root)
            self.assertEqual(order[2:], ["list","tuple","tuple","list"])
            self.assertEqual(len(list(root.glob("*.evidence.json"))),4)
            check("times",root/"test-0-fp32.round.json")

    def test_pareto(self):
        def item(i,t,p,e):
            return dict(ids=[i], ns=t, max_abs=p, effect_error=e, passed=True)
        a,b,c = item(0,10,2,1),item(1,9,3,1),item(2,11,3,2)
        self.assertEqual(front([a,b,c,dict(a,passed=False,ns=1)]), [b,a])

    def test_history(self):
        def evaluate(ids):
            t = 1000-len(ids)
            return dict(ids=ids, ns=t, samples=[t+1,t-1,t],
                        max_abs=len(ids)*1e-7, effect_error=0., passed=True)
        report = beam(evaluate)
        rows = report["rows"]
        self.assertGreater(len(rows), 52)
        self.assertLessEqual(len(rows), 116)
        self.assertEqual(len({tuple(r["ids"]) for r in rows}), len(rows))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"beam.json"
            path.write_text(json.dumps(report))
            check("decisions", path)
            report["selected"] = []
            path.write_text(json.dumps(report))
            check("decisions", path, True)

    def test_times(self):
        values = list(range(1,52))
        stats = summary(values)
        self.assertEqual([stats[k] for k in ("p50","p95","p99","total")], [26,49,51,1326])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"round.json"
            row = dict(samples=values, stats=stats)
            path.write_text(json.dumps(row))
            check("times", path)
            stats["p95"] += 1
            path.write_text(json.dumps(row))
            check("times", path, True)

    def test_workers(self):
        seen = []
        def simulate(cmd, **kwargs):
            task = cmd[-2]
            seen.append(task)
            if task == "beam":
                (root/"beam.json").write_text(json.dumps(dict(selected=[[0],[1]])))
            return subprocess.CompletedProcess(cmd, int(task == "micro"))
        with TemporaryDirectory() as tmp, patch("scripts.k4.subprocess.run", simulate):
            root = Path(tmp)/"k4"
            with self.assertRaises(SystemExit):
                run(root)
            self.assertIn("fusion",seen)
            self.assertIn("pick1",seen)
            self.assertEqual(json.loads((root/"status.json").read_text())["failed"], ["micro"])
