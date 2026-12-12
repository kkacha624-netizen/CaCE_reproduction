import unittest
import torch
from torch import nn
from cace.engine import predict, serial
from cace.bars import pairs, classifier, train


class Engine(unittest.TestCase):
    def test_D1(self):
        red, green, y = pairs(17, 8)
        self.assertTrue(torch.equal(red, pairs(17, 8)[0]))
        self.assertTrue(torch.equal(red[:, 0], green[:, 1]))
        self.assertEqual(red[:, 1:].count_nonzero(), 0)
        self.assertEqual(green[:, ::2].count_nonzero(), 0)
        for line, label in zip(red[:, 0], y):
            self.assertEqual(line.sum(), 16)
            self.assertEqual(line.sum(dim=1-int(label)).max(), 16)

    def test_I1_serial(self):
        m = nn.Identity().eval()
        x = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], requires_grad=True)
        p = serial(m, x)
        self.assertFalse(p.requires_grad)
        torch.testing.assert_close(p, x.softmax(1))

    def test_I1_batch(self):
        x = torch.randn(13, 2)
        m = nn.Identity().eval()
        for size in (1, 4, 13, 25):
            torch.testing.assert_close(predict(m, x, size), x.softmax(1), atol=1e-5, rtol=0)

    def test_I2(self):
        m = nn.Identity().eval()
        for x, size in [(torch.empty(0, 2), 2), (torch.ones(2, 3), 1),
                        (torch.ones(2, 2), 0), (torch.full((1, 2), torch.nan), 1)]:
            with self.assertRaises(ValueError):
                predict(m, x, size)
        with self.assertRaises(ValueError):
            predict(m.train(), torch.ones(1, 2), 1)
        class Fail(nn.Module):
            def forward(self, x):
                raise torch.OutOfMemoryError()
        with self.assertRaises(torch.OutOfMemoryError):
            predict(Fail().eval(), torch.ones(1, 2), 2)

    def test_B1_model(self):
        torch.manual_seed(2)
        m = classifier(128)
        train(m, 2, .9, .1)
        self.assertEqual(sum(isinstance(t, nn.Linear) for t in m.modules()), 3)
        x = torch.cat(pairs(19, 3)[:2])
        before = [p.detach().clone() for p in m.parameters()]
        torch.testing.assert_close(serial(m, x), predict(m, x, 7), atol=1e-5, rtol=0)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, m.parameters())))
