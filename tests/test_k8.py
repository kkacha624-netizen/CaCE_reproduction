import unittest
import subprocess
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from cace.workloads import build
from scripts import k8


class Campaign(unittest.TestCase):
    def test_queue(self):
        with TemporaryDirectory() as tmp, patch.dict(k8.os.environ, {}, clear=True), patch(
                "scripts.k8.subprocess.run") as run:
            root = Path(tmp)/"job"/"k8"
            root.parent.mkdir()
            k8.run(root)
            self.assertEqual([c.args[0][3] for c in run.call_args_list], k8.TASKS)
            self.assertEqual(k8.read(root/"status.json")["done"], k8.TASKS)
            self.assertEqual(k8.read(root/"G-cache.json")["origin"], "current")

    def test_layout_stages(self):
        model = build("resnet100",28,10).eval()
        for mid,late in [(False,False),(True,True),(False,True),(True,False)]:
            alt = k8.layout(model,mid,late)
            x = torch.rand(2,16,28,28)
            with torch.inference_mode():
                expected = model[19:52](x)
                for i in range(19,52):
                    x = alt[i](x)
                    if i in (19,35):
                        self.assertEqual(x.is_contiguous(memory_format=torch.channels_last),
                                         mid if i == 19 else late)
                torch.testing.assert_close(x,expected,atol=1e-5,rtol=0)

    def test_incomplete(self):
        with TemporaryDirectory() as tmp:
            k8.save(Path(tmp)/"status.json",dict(done=["reference"]))
            result = subprocess.run(["lake","env","lean","--run","formal/K8Check.lean","all",tmp],
                                    capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn("REJECT incomplete K8",result.stderr)

    def test_tail(self):
        x = torch.randn(3616, 2)
        def check(model, part, classes):
            self.assertEqual(part.shape, (4096, 2))
            self.assertFalse(part[3616:].any())
            return part
        self.assertTrue(torch.equal(k8.padded(check)(None, x, 2), x))

    def test_layout(self):
        x = torch.randn(2, 3, 4, 4)
        y = k8.Layout(True)(x)
        self.assertTrue(y.is_contiguous(memory_format=torch.channels_last))
        self.assertTrue(torch.equal(x, k8.Layout(False)(y)))

    def test_cache(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            (root/"a").write_bytes(b"abc")
            self.assertEqual(k8.cache_size(root), 3)
            self.assertFalse(k8.publish(root, root.parent/"unused", 2))

    def test_controls(self):
        self.assertEqual(k8.family("_ZN2ck16tensor_operation"), "CK")
        self.assertEqual(k8.family("igemm_fwd_gtcx3_nhwc_bf16"), "iGEMM-bf16")
        self.assertEqual(k8.family("unknown"), "other")
        self.assertNotEqual(k8.settings("D1"), k8.settings("D2"))
        self.assertEqual(k8.settings("A1"), k8.settings("A2"))
        self.assertEqual(len(set(k8.TASKS)), len(k8.TASKS))
