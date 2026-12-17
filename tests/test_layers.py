import unittest
import torch
from cace.workloads import build
from scripts.layers import selected, names, attribute, configurations


class Layers(unittest.TestCase):
    def test_selection(self):
        model = build("resnet100", 28, 10).eval()
        keys = names(model)
        self.assertEqual((len(keys), keys[0], keys[-1]), (99, "0", "51.path.3"))
        m = selected(model, [keys[-1]])
        self.assertEqual(m[51].path[3][1].weight.dtype, torch.bfloat16)
        self.assertEqual(model[51].path[3].weight.dtype, torch.float32)
        self.assertEqual(m(torch.zeros(2, 3, 28, 28)).dtype, torch.float32)
        self.assertEqual(len(configurations(keys)), 8)

    def test_link(self):
        op = dict(cat="cpu_op", name="aten::miopen_convolution", ts=1,
                  args={"External id": 3, "Input Dims": [[2,3,28,28],[16,3,3,3]]})
        k = dict(cat="kernel", name="batched_transpose", ts=50, dur=20,
                 args={"External id": 3})
        expected = [("0", [2,3,28,28], [16,3,3,3])]
        self.assertEqual(attribute([k, op], expected)[0]["layer"], "0")
        self.assertEqual(attribute([k, op, op], expected)[0]["layer"], "?")
        self.assertEqual(attribute([k, op], [("x", [], [])])[0]["layer"], "?")
        launch = dict(cat="cuda_runtime", args={"External id": 3, "correlation": 9})
        k["args"] = {"correlation": 9}
        self.assertEqual(attribute([launch, k, op], expected)[0]["layer"], "0")
        self.assertEqual(attribute([launch, launch, k, op], expected)[0]["layer"], "?")
