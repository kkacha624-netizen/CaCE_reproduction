import unittest
import torch
from torch import nn
from cace.bars import classifier, train
from cace.engine import serial, predict
from cace.metrics import effect


class Workloads(unittest.TestCase):
    def test_D2(self):
        for p, counts in [(.9, [230, 26]), (.5, [128, 128]), (1, [256, 0])]:
            self.assertEqual(train(classifier(128), 42, p, 1-p), counts)

    def test_W1(self):
        from cace.workloads import build
        for side, classes in [(16, 2), (28, 10)]:
            for name in ("mlp", "resnet100"):
                m = build(name, side, classes).eval()
                x = torch.rand(3, 3, side, side)
                if name == "resnet100":
                    self.assertEqual(sum(isinstance(t, (nn.Conv2d, nn.Linear))
                                         for t in m.modules()), 100)
                p = predict(m, x, 2, classes)
                self.assertEqual(p.shape, (3, classes))
                torch.testing.assert_close(p, serial(m, x, classes), rtol=0, atol=1e-5)
        probs = torch.tensor([[.25, .5, .25], [.75, .125, .125]])
        out = predict(nn.Identity().eval(), probs.log(), 2, 3)
        self.assertAlmostEqual(effect(out[:1, 0].tolist(), out[1:, 0].tolist()), .5, places=6)

    def test_W2(self):
        from cace.workloads import colorize, decode
        with self.assertRaises(ValueError):
            decode(b"broken", 1)
        x = torch.arange(4, dtype=torch.uint8).view(1, 2, 2)
        r, g = colorize(x)
        torch.testing.assert_close(r[:, 0], x.float()/255)
        self.assertTrue(torch.equal(r[:, 0], g[:, 1]))
        self.assertEqual(r[:, 1:].sum() + g[:, ::2].sum(), 0)

    def test_W3(self):
        from cace.workloads import resolve
        self.assertEqual(resolve(True, None, None), ("colored-mnist", "resnet100"))
        with self.assertRaises(ValueError):
            resolve(True, "bars", None)
