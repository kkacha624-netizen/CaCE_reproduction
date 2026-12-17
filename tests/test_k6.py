import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import torch
from torch.nn import functional as F
from cace.workloads import build
from scripts import k6


def emulate(x, packed, scale, bias, cfg, fused):
    w = packed if cfg == "base" else packed.permute(2,1,0).reshape(x.size(1),x.size(1),3,3)
    y = F.conv2d(x, w, padding=1)
    if fused:
        y = torch.relu(y*scale[None,:,None,None] + bias[None,:,None,None])
    return y


class K6(unittest.TestCase):
    def test_all_paths(self):
        model = build("resnet100",28,10).eval()
        x = torch.rand(2,3,28,28)
        with torch.inference_mode(), patch("scripts.k6.launch",side_effect=emulate):
            y = model(x)
            for label, count in zip(k6.FINAL,[32,32,96,32,96,32,96]):
                alt = k6.convert(model,label,dict(A="pair",B="flat",L="flat",C="pair"))
                self.assertEqual(sum(isinstance(m,k6.Conv) for m in alt.modules()),count)
                torch.testing.assert_close(alt(x),y,atol=1e-5,rtol=0)
            self.assertFalse(any(isinstance(m,k6.Conv) for m in model.modules()))
            with self.assertRaises(ValueError):
                k6.Conv(model[19].path[0],"flat")

    def test_grid(self):
        grid = [dict(config=c,errors=[0.,0.],samples=[[i+1]*7,[5]*7])
                for i,c in enumerate(k6.GRID["A"])]
        grid[0]["errors"][1] = .1
        with TemporaryDirectory() as tmp:
            f = Path(tmp)/"A.json"
            data = dict(rows=grid,winner=k6.choose(grid))
            k6.save(f,data)
            cmd = ["lake","env","lean","--run","formal/K6Check.lean","tune","A",str(f)]
            subprocess.run(cmd,check=True)
            data["winner"] = grid[0]["config"]
            k6.save(f,data)
            r = subprocess.run(cmd,capture_output=True,text=True)
            self.assertIn("REJECT",r.stderr)
            self.assertNotEqual(r.returncode,0)

    def test_count(self):
        x = torch.tensor([[.5,.5],[1.,0.]])
        y = torch.tensor([[.5,.5],[.999, .001]])
        d = k6.distribution(x,y)
        self.assertEqual((d["images"],d["elements"]),(1,2))

    def test_schedule(self):
        self.assertEqual(len(set(k6.REPRO)),16)
        self.assertEqual(len(k6.FINAL),7)
        with TemporaryDirectory() as tmp:
            a = k6.environment("D0000",Path(tmp))
            b = k6.environment("D0001",Path(tmp))
            self.assertEqual(a["TORCHINDUCTOR_CACHE_DIR"],b["TORCHINDUCTOR_CACHE_DIR"])
            self.assertNotEqual(k6.environment("D0100",Path(tmp))["TORCHINDUCTOR_CACHE_DIR"],
                                k6.environment("D0101",Path(tmp))["TORCHINDUCTOR_CACHE_DIR"])

    def test_code_and_queue(self):
        import os
        with TemporaryDirectory() as tmp:
            d = Path(tmp)/"k6"
            def child(cmd, **kwargs):
                label = cmd[-2]
                if label == "B":
                    raise subprocess.CalledProcessError(1,cmd)
                if label in k6.REPRO:
                    for name in k6.MODES:
                        print("K6 MODEL",name,file=kwargs["stderr"])
                        if label == "D1000":
                            print("[__output_code] cast bfloat16",file=kwargs["stderr"])
                        k6.save(d/f"{label}-{name}.json",dict(sha256="abc",passed=True,
                                images=0,kernels=["conv"],profile_equal=True))
            with patch.dict(os.environ,CACE_BUDGET_S="0"), patch(
                    "scripts.k6.subprocess.run",side_effect=child), self.assertRaises(SystemExit):
                k6.run(d)
            state = k6.read(d/"status.json")
            self.assertEqual(state["failed"],["B"])
            self.assertEqual(len(set(state["tasks"])),28)
            self.assertEqual(len(state["done"]),27)
            rows = k6.read(d/"comparison.json")
            self.assertEqual(len(rows),48)
            self.assertEqual(rows[0]["bf16_lines"],1)
            self.assertIsNone(rows[-1]["code_sha256_equal"])
            self.assertTrue(rows[-1]["kernels_equal"])
