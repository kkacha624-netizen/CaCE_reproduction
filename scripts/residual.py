"""Inference-only residual tail with an injectable pointwise implementation."""
import torch
from torch import nn
from torch.nn import functional as F

from cace.workloads import Block


def reference(x, skip, mean, scale, bias):
    return torch.relu(skip + ((x - mean) * scale + bias))


class Tail(nn.Module):
    def __init__(self, block, op):
        super().__init__()
        self.down = block.down
        self.path = block.path[:-1]
        bn = block.path[-1]
        self.op = op
        scale = bn.weight.detach() * torch.rsqrt(bn.running_var + bn.eps)
        for name, t in [("mean", bn.running_mean), ("scale", scale), ("bias", bn.bias)]:
            self.register_buffer(name, t.detach().reshape(1, -1, 1, 1))

    def forward(self, x):
        skip = x
        if self.down:
            skip = F.avg_pool2d(x, 2)
            skip = torch.cat((skip, torch.zeros_like(skip)), 1)
        return self.op(self.path(x), skip, self.mean, self.scale, self.bias)


def replace_blocks(model, op):
    if any(m.training for m in model.modules()):
        raise ValueError("expected eval model")
    for i, module in enumerate(model):
        if isinstance(module, Block):
            model[i] = Tail(module, op).eval()
    return model
