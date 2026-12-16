import unittest

import torch
from torch import nn

from cace.fusion import fold
from cace.workloads import build


class Fusion(unittest.TestCase):
    def test_reference(self):
        conv = nn.Conv2d(1, 1, 1, bias=False)
        bn = nn.BatchNorm2d(1, eps=1)
        with torch.no_grad():
            conv.weight.fill_(2)
            bn.running_mean.fill_(2)
            bn.running_var.fill_(3)
            bn.weight.fill_(3)
            bn.bias.fill_(1)
        model = nn.Sequential(conv, bn)
        with self.assertRaises(ValueError):
            fold(model)
        fused = fold(model.eval())
        self.assertIs(model[1], bn)
        self.assertAlmostEqual(fused(torch.tensor([[[[3.]]]])).item(), 7)
        with self.assertRaises(ValueError):
            fold(nn.Sequential(conv, nn.BatchNorm2d(1, track_running_stats=False)).eval())

    def test_all_blocks(self):
        model = build("resnet100", 28, 10).eval()
        fused = fold(model)
        self.assertEqual(sum(isinstance(m, nn.BatchNorm2d) for m in model.modules()), 99)
        self.assertFalse(any(isinstance(m, nn.BatchNorm2d) for m in fused.modules()))
        x = torch.rand(3, 3, 28, 28)
        torch.testing.assert_close(model(x), fused(x), atol=1e-5, rtol=0)
