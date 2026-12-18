import subprocess
import sys
from types import SimpleNamespace
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from cace.workloads import build
from scripts import k10


class K10(unittest.TestCase):
    def test_precision_models(self):
        model = build("resnet100",28,10).eval()
        for key,net in k10.precision(model).items():
            count = sum(isinstance(m,torch.nn.Conv2d) and m.weight.dtype == torch.bfloat16
                        for m in net.modules())
            self.assertEqual(count,dict(linear=0,pick0=5,pick6=1,post6=1)[key])
            self.assertFalse(any(m.training for m in net.modules()))

    def test_candidates(self):
        def conv(x,w,s,b,r,setting,resources=None):
            w = w.permute(1,2,0) if setting == "alt" else w.permute(2,1,0)
            z = torch.nn.functional.conv2d(x,w.reshape(16,16,3,3),padding=1)
            v = z*s[None,:,None,None]+b[None,:,None,None]
            return (v if r is None else v+r).relu()
        fake = SimpleNamespace(launch=conv)
        model = build("resnet100",28,10).eval()
        f = k10.k7.both(model)[3]
        x = torch.randn(3,16,28,28)
        with torch.inference_mode(), patch.dict(sys.modules,{"scripts.k9_conv":fake,"scripts.k10_conv":fake}):
            outputs = [k10.Packed(f,key,key)(x) for key in k10.OPTIONS]
        for y in outputs:
            torch.testing.assert_close(y,model[3](x),rtol=0,atol=1e-5)

    def test_restore_input(self):
        x = torch.arange(12).reshape(6,2)
        y = k10.reverse_pairs(x)
        self.assertTrue(torch.equal(y,x[[2,1,0,5,4,3]]))
        self.assertTrue(torch.equal(k10.reverse_pairs(y),x))

    def test_preheat(self):
        with TemporaryDirectory() as name, patch.object(k10.k7,"timed") as timer, patch(
                "torch.cuda.reset_peak_memory_stats"), patch("torch.cuda.max_memory_allocated",return_value=0):
            y = torch.tensor([[0.25,0.75],[0.75,0.25]])
            timer.side_effect = lambda fn,n,diagnostics:(fn(),dict(samples=[1]*n))
            root = Path(name)
            k10.k7.benchmark(root,"E",dict(linear=lambda:y,preheat=lambda:y),y,preheat=("preheat",))
            for cycle in (0,1):
                self.assertNotIn("pre",k10.read(root/f"E-{cycle}-linear.round.json"))
                row = k10.read(root/f"E-{cycle}-preheat.round.json")
                self.assertEqual(len(row["pre"]["samples"]),1)
                self.assertEqual(len(row["samples"]),51)

    def test_queue(self):
        with TemporaryDirectory() as name, patch.dict(k10.os.environ,{},clear=True), patch(
                "scripts.k9.subprocess.run") as call:
            root = Path(name)/"job"/"k10"
            root.parent.mkdir()
            k10.run(root)
            self.assertEqual([c.args[0][3] for c in call.call_args_list],k10.TASKS)
            self.assertEqual(k10.read(root/"status.json")["done"],k10.TASKS)
            for c in call.call_args_list:
                self.assertEqual(c.args[0][2],"scripts.k10")

    def test_layout(self):
        net = build("resnet100",28,10).eval()
        alt = k10.linear(net)
        for i in range(3,19):
            for layer,j in [(alt[i].first,0),(alt[i].second,3)]:
                torch.testing.assert_close(layer.w.permute(2,1,0).reshape(16,16,3,3),
                                           net[i].path[j].weight)

    def test_incomplete(self):
        with TemporaryDirectory() as name:
            k10.save(Path(name)/"status.json",dict(done=["reference"]))
            r = subprocess.run(["lake","env","lean","--run","formal/K10Check.lean","all",name],
                               capture_output=True,text=True)
            self.assertNotEqual(r.returncode,0)
            self.assertIn("REJECT incomplete K10",r.stderr)
