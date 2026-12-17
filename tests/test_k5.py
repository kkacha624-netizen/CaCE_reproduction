import unittest
from unittest.mock import patch

import torch
from torch import nn

from cace.workloads import build
from scripts import k5


class K5(unittest.TestCase):
    def test_integration(self):
        model = build("resnet100", 28, 10).eval()
        x = torch.rand(2, 3, 28, 28)
        with torch.inference_mode(), patch("scripts.k5.launch", side_effect=lambda z,w,c:
                                           nn.functional.conv2d(z,w,padding=1)):
            expected = model(x)
            for n in (1, 2, 16, 32):
                alt = k5.transform(model, [], n, False, [128,4,2])
                self.assertEqual(sum(isinstance(m, k5.Direct) for m in alt.modules()), n)
                torch.testing.assert_close(alt(x), expected)
            with self.assertRaises(ValueError):
                k5.transform(model, [], 33, False, [128,4,2])
            y, states = k5.capture(model, x)
            self.assertEqual(len(states), 49)
            torch.testing.assert_close(y, expected.softmax(1))

    def test_search(self):
        candidates = k5.expand([k5.PICKS[0], k5.PICKS[6]])
        self.assertEqual(len(set(map(tuple,candidates))), len(candidates))
        self.assertTrue(any(len(c) >= 6 for c in candidates))
        self.assertTrue(all(c == sorted(set(c)) and 0 < len(c) <= 8 for c in candidates))
        self.assertFalse(any(c in k5.PICKS for c in candidates))

    def test_tuning(self):
        self.assertEqual(len(k5.GRID), 36)
        a = dict(config=[32,2,1], samples=[[10]*7,[100]*7], errors=[0.,0.])
        b = dict(config=[128,4,2], samples=[[11]*7,[10]*7], errors=[0.,0.])
        self.assertEqual(k5.choose([a,b]), b["config"])
        b["errors"][1] = 0.01
        self.assertEqual(k5.choose([a,b]), a["config"])
        with self.assertRaises(ValueError):
            k5.choose([b])

    def test_queue(self):
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from subprocess import CalledProcessError

        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"k5"
            def child(cmd, **kwargs):
                label = cmd[-2]
                if label == "A0":
                    self.assertNotIn("MIOPEN_FIND_MODE", kwargs["env"])
                    raise CalledProcessError(1,cmd)
                if label == "beam":
                    k5.save(root/"beam.json",dict(selected=[[2,3],[1]]))
            with patch.dict(os.environ,CACE_BUDGET_S="0"), patch(
                    "scripts.k5.subprocess.run",side_effect=child), self.assertRaises(SystemExit):
                k5.run(root)
            state = k5.read(root/"status.json")
            self.assertEqual(state["failed"],["A0"])
            self.assertIn("D1",state["done"])
            self.assertIn("probeE4",state["done"])

    def test_probe(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from cace.evidence import bits

        with TemporaryDirectory() as tmp, torch.inference_mode(), patch(
                "torch.compile",side_effect=lambda fn,**kwargs:fn):
            root = Path(tmp)
            model = build("resnet100",28,10).eval()
            x = torch.rand(2,3,28,28)
            y = model(x).softmax(1)
            for name in ("variant","fp32"):
                k5.save(root/f"E1-0-{name}.evidence.json",dict(output=bits(y)))
            k5.probe(root,"E1",model,model,x,y)
            report = k5.read(root/"E1-probe.json")
            self.assertTrue(report["exact"])
            self.assertEqual(len(report["layers"]),49)

    def test_lean_grid(self):
        import subprocess
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid = [dict(config=c,samples=[[i+1]*7,[100-i]*7],errors=[0.,0.])
                    for i,c in enumerate(k5.GRID)]
            grid[0]["errors"][1] = 0.01
            k5.save(root/"grid.json",grid)
            cmd = ["lake","env","lean","--run","formal/K4Check.lean","tune",tmp]
            k5.save(root/"winner.json",k5.choose(grid))
            subprocess.run(cmd,check=True)
            k5.save(root/"winner.json",grid[0]["config"])
            rejected = subprocess.run(cmd,text=True,capture_output=True)
            self.assertNotEqual(rejected.returncode,0)
            self.assertIn("REJECT wrong winner",rejected.stderr)
