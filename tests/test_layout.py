import unittest

import torch
from torch import nn

from scripts.layout import cases, mixed, accuracy, memory_pairs
from scripts.mapped_input import MappedArray


class Layout(unittest.TestCase):
    def test_mapping_and_pairing(self):
        x = torch.zeros(2, 3, 4, 4).contiguous(memory_format=torch.channels_last)
        interface = MappedArray(x, x.data_ptr()).__cuda_array_interface__
        self.assertEqual(interface["strides"], (192, 4, 48, 12))
        rows = [dict(case="base-copy", method="compiled", passed=True, worst_ms=12),
                dict(case="base-mapped", method="compiled", passed=False, worst_ms=10,
                     alias_verified=True)]
        profiles = [dict(method="base-copy-compiled", total_ms=16),
                    dict(method="base-mapped-compiled", total_ms=10)]
        pair, = memory_pairs(rows, profiles)
        self.assertEqual(pair["pipeline_speedup"], 1.6)
        self.assertFalse(pair["passed"])

    def test_matrix(self):
        self.assertEqual(len(set(cases())), 16)
        self.assertEqual(sum(case.endswith("-mapped") for case in cases()), 8)
        model = nn.Sequential(nn.Conv2d(3, 2, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten()).eval()
        x = torch.rand(4, 3, 8, 8).contiguous(memory_format=torch.channels_last)
        out = mixed(model.to(memory_format=torch.channels_last), x, 2)
        self.assertEqual(out.dtype, torch.float32)
        torch.testing.assert_close(out.sum(1), torch.ones(4))
        self.assertTrue(accuracy(out, out)["passed"])
        self.assertFalse(accuracy(out, out + 0.001)["passed"])
