import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from cace.workloads import build
from scripts import k7


class K7(unittest.TestCase):
    def test_fusion(self):
        net = build("resnet100",28,10).eval()
        for layer in net.modules():
            if isinstance(layer,torch.nn.BatchNorm2d):
                layer.running_mean.uniform_(-.05,.05)
                layer.running_var.uniform_(.95,1.05)
        def first(x,w,s,b,cfg,fused):
            return F.relu(F.conv2d(x,w,padding=1)*s[None,:,None,None]+b[None,:,None,None])
        def second(x,w,s,b,skip):
            z = F.conv2d(x,w,padding=1)
            return F.relu(z*s[None,:,None,None]+b[None,:,None,None]+skip)
        with torch.inference_mode(), patch("scripts.k6.launch",side_effect=first), patch(
                "scripts.k7.residual",side_effect=second):
            alt = k7.both(net)
            x = torch.rand(2,3,28,28)
            torch.testing.assert_close(alt(x),net(x),rtol=0,atol=1e-5)
            self.assertEqual(sum(isinstance(m,k7.Fused) for m in alt.modules()),16)

    def test_reduction(self):
        p = torch.rand(20000,10).softmax(1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"example.json"
            for mode in ("sum","block"):
                y = k7.reduce64(p,mode)
                row = dict(bits=k7.bits(p),value=k7.raw64(y))
                k7.save(path,row)
                cmd = ["lake","env","lean","--run","formal/K7Check.lean","sum",str(path)]
                subprocess.run(cmd,check=True)
                row["value"] = k7.raw64(1.)
                k7.save(path,row)
                r = subprocess.run(cmd,capture_output=True,text=True)
                self.assertNotEqual(r.returncode,0)
                self.assertIn("REJECT",r.stderr)

    def test_queue(self):
        with TemporaryDirectory() as tmp, patch("scripts.k7.subprocess.run") as child:
            folder = Path(tmp)/"k7"
            k7.run(folder)
            self.assertEqual(child.call_count,len(k7.TASKS))
            self.assertEqual(k7.read(folder/"status.json")["done"],k7.TASKS)

    def test_input(self):
        with self.assertRaises(ValueError):
            k7.reduce64(torch.ones(3,2),"sum")
        self.assertEqual(len({k7.cache_key("A"+str(i)) for i in range(5)}),3)

    def test_two_slots(self):
        from contextlib import nullcontext
        from unittest.mock import Mock

        copy,compute = Mock(),Mock()
        host = torch.arange(20000,dtype=torch.float32).reshape(-1,1)
        buf = k7.Buffered.__new__(k7.Buffered)
        buf.host,buf.net,buf.stream = host,None,copy
        buf.forward = lambda net,x,c:x.clone()
        buf.slots = [torch.empty_like(host[:4096]) for _ in range(2)]
        buf.free = [None,None]
        with patch("torch.cuda.current_stream",return_value=compute), patch(
                "torch.cuda.stream",return_value=nullcontext()):
            for _ in range(2):
                self.assertTrue(torch.equal(buf(),host))
        self.assertEqual(copy.wait_event.call_count,8)
        self.assertEqual(compute.wait_event.call_count,10)
