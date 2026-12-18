import csv
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace

import torch
from cace.workloads import build
from scripts import k9
from scripts.k9_runtime import Runner, compatible
from scripts.k9_search import Early, GRID


class K9(unittest.TestCase):
    def test_mixed_csv(self):
        y = torch.tensor([[0.25,0.75],[0.75,0.25]])
        calls = {"both":lambda:y, "C4":lambda:(y,0.5), "C5":lambda:(y,0.5)}
        def fake(fn,n,diagnostics):
            return fn(),dict(samples=[1]*n)
        with TemporaryDirectory() as tmp, patch.object(k9.k7,"timed",fake), patch(
                "torch.cuda.reset_peak_memory_stats"), patch("torch.cuda.max_memory_allocated",return_value=0):
            root = Path(tmp)
            for label,order in [("A0",calls),("A1",dict(reversed(list(calls.items()))))]:
                k9.k7.benchmark(root,label,order,y)
                with (root/f"{label}.csv").open(newline="",encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual([r["method"] for r in rows],list(order)+list(reversed(order)))
                for row in rows:
                    self.assertEqual(row["aggregate"],"" if row["method"]=="both" else "0.5")
                    self.assertEqual(row["value"],"" if row["method"]=="both" else str(k9.k7.raw64(0.5)))

    def test_packed_paths(self):
        net = build("resnet100",28,10).eval()
        for layer in net.modules():
            if isinstance(layer,torch.nn.BatchNorm2d):
                layer.running_mean.uniform_(-.1,.1)
                layer.running_var.uniform_(.9,1.1)

        def post(x,s,b,r):
            return (x*s[None,:,None,None]+b[None,:,None,None]+r).relu()

        def conv(x,w):
            c = x.shape[1]
            return torch.nn.functional.conv2d(x,w.permute(2,1,0).reshape(c,c,3,3),padding=1)

        def tile(x,w,s,b,r,cfg,resources):
            return post(conv(x,w),s,b,0 if r is None else r)

        kernels = SimpleNamespace(launch=tile,post=post)
        with torch.inference_mode(), patch.dict("sys.modules",{"scripts.k9_conv":kernels}), patch(
                "scripts.k6.launch",side_effect=lambda x,w,*args:conv(x,w)):
            fused = k9.k7.both(net)[3]
            x = torch.randn(2,16,28,28)
            for key in GRID:
                torch.testing.assert_close(Early(fused,key,key)(x),net[3](x),rtol=0,atol=1e-5)
            for i in (20,36):
                c = net[i].path[0].in_channels
                x = torch.randn(2,c,448//c,448//c)
                for mode in ("custom","post"):
                    torch.testing.assert_close(k9.block(net[i],mode)(x),net[i](x),rtol=0,atol=1e-5)

    def test_queue(self):
        with TemporaryDirectory() as name, patch.dict(k9.os.environ, {}, clear=True), patch(
                "scripts.k9.subprocess.run") as call:
            root = Path(name)/"job"/"k9"
            root.parent.mkdir()
            k9.run(root)
            self.assertEqual([c.args[0][3] for c in call.call_args_list], k9.TASKS)
            self.assertEqual(k9.read(root/"status.json")["done"], k9.TASKS)
            self.assertNotEqual(k9.cache_key("A0"), k9.cache_key("A1"))

    def test_runtime(self):
        net = build("mlp",16,2).eval()
        x = torch.randn(8,3,16,16)
        runner = Runner(net,x,2)
        self.assertFalse(runner.fast)
        y,v = runner("C5")
        torch.testing.assert_close(y,net(x).softmax(1))
        self.assertIsInstance(v,float)
        self.assertTrue(compatible(build("resnet100",28,10).eval()))
        with self.assertRaises(ValueError):
            Runner(net.train(),x,2)

    def test_block(self):
        net = build("resnet100",28,10).eval()
        for i in (19,20,35,36):
            c = net[i].path[0].in_channels
            x = torch.randn(2,c,448//c,448//c)
            with torch.inference_mode():
                y = net[i](x)
                torch.testing.assert_close(k9.block(net[i],"fold")(x),y,atol=1e-5,rtol=0)

    def test_check(self):
        with TemporaryDirectory() as name:
            k9.save(Path(name)/"status.json",dict(done=["reference"]))
            result = subprocess.run(["lake","env","lean","--run","formal/K9Check.lean","all",name],
                                    capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn("REJECT incomplete K9",result.stderr)
