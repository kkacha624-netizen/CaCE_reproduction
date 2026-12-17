import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from cace.workloads import build
from scripts.campaign import candidates, choose, explore, chunked, run, TASKS
from scripts.layers import names
from scripts.residual import replace_blocks, reference


class Campaign(unittest.TestCase):
    def test_history_survives_benchmark(self):
        from scripts.campaign import benchmark, search
        ref = torch.tensor([[.5, .5], [.5, .5]])
        stats = dict(median_s=.1, seconds=[.1]*3, cace=0.)
        with TemporaryDirectory() as temp, patch("scripts.campaign.selected"), \
                patch("scripts.campaign.measure", return_value=(ref, stats)):
            root = Path(temp)
            search(root, build("resnet100", 28, 10), None, ref)
            benchmark(root, "search", ref, {"eager": None, "compiled": None})
            self.assertEqual(len(json.loads((root / "search.json").read_text())), 4)
            history = json.loads((root / "search-history.json").read_text())
            self.assertEqual(len(history), 60)
            self.assertEqual(history[0], json.loads((root / "chosen.json").read_text()))

    def test_queue(self):
        seen = {}

        def simulate(cmd, env, check):
            task = cmd[-2]
            seen[task] = env
            return type("Result", (), {"returncode": int(task == "fusion")})

        with TemporaryDirectory() as temp, patch("scripts.campaign.subprocess.run", simulate):
            folder = Path(temp) / "campaign"
            with self.assertRaises(SystemExit):
                run(folder)
            self.assertEqual(list(seen), ["reference", *TASKS])
            self.assertEqual(json.loads((folder / "status.json").read_text())["failed"], ["fusion"])
            self.assertEqual(seen["search"]["MIOPEN_FIND_MODE"], "NORMAL")
            self.assertNotIn("MIOPEN_FIND_MODE", seen["reference"])
            self.assertEqual(seen[TASKS[-1]]["MIOPEN_DEBUG_CONV_IMPLICIT_GEMM"], "0")

    def test_choice(self):
        base = dict(passed=True, ms=10)
        fast = dict(passed=True, ms=8)
        self.assertIs(choose(base, [dict(passed=False, ms=1), fast, base]), fast)
        self.assertIs(choose(base, [base.copy()]), base)
        with self.assertRaises(ValueError):
            choose(dict(passed=False), [])

    def test_bound(self):
        keys = names(build("resnet100", 28, 10))
        self.assertEqual(len(candidates(keys)), 51)
        calls = []

        def evaluate(group, phase):
            calls.append(group)
            return dict(keys=group, passed=True, ms=100-len(group))

        winner = explore(keys, evaluate)
        self.assertLessEqual(len(calls), 76)
        self.assertTrue(set(winner["keys"]) <= set(keys[-34:]))
        self.assertEqual(len(winner["keys"]), 8)

    def test_fusion(self):
        model = build("resnet100", 28, 10).eval()
        x = torch.randn(3, 3, 28, 28)
        with torch.no_grad():
            model[3].path[4].running_mean.uniform_()
            model[3].path[4].running_var.uniform_(0.3, 2)
            model[3].path[4].weight.uniform_()
            model[3].path[4].bias.uniform_()
            expected = model(x).softmax(1)
            replace_blocks(model, reference)
            torch.testing.assert_close(chunked(model, x, batch=2), expected)
