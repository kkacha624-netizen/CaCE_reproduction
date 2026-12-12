"""Local, offline workloads. No download or checkpoint loading during inference."""
import gzip
import hashlib
import struct
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .bars import classifier, pairs

ARCHIVE = "t10k-images-idx3-ubyte.gz"
SHA256 = "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"


def decode(blob, n):
    if not 1 <= n <= 10000 or hashlib.sha256(blob).hexdigest() != SHA256:
        raise ValueError("invalid MNIST archive or --pairs outside 1..10000")
    raw = gzip.decompress(blob)
    if struct.unpack(">4I", raw[:16]) != (2051, 10000, 28, 28):
        raise ValueError("invalid IDX header")
    return torch.frombuffer(bytearray(raw[16:16+n*784]), dtype=torch.uint8).view(n, 28, 28)


def colorize(images):
    ink = images.float() / 255
    blank = torch.zeros_like(ink)
    return torch.stack((ink, blank, blank), 1), torch.stack((blank, ink, blank), 1)


def load(name, n, seed, root):
    if name == "bars":
        return pairs(n, seed)[:2], 2
    if name == "colored-mnist":
        return colorize(decode((Path(root) / ARCHIVE).read_bytes(), n)), 10
    raise ValueError("unknown dataset")


class Block(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.down = channels != width
        self.path = nn.Sequential(
            nn.Conv2d(channels, width, 3, 2 if self.down else 1, 1, bias=False),
            nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width))

    def forward(self, x):
        shortcut = x
        if self.down:
            shortcut = F.avg_pool2d(x, 2)
            shortcut = torch.cat((shortcut, torch.zeros_like(shortcut)), 1)
        return F.relu(shortcut + self.path(x))


def build(name, side, classes, width=128):
    if name == "mlp":
        return classifier(width, side, classes)
    if name != "resnet100":
        raise ValueError("unknown model")
    channels = 16
    layers = [nn.Conv2d(3, channels, 3, padding=1, bias=False),
              nn.BatchNorm2d(channels), nn.ReLU()]
    for size, depth in [(16, 16), (32, 16), (64, 17)]:
        for _ in range(depth):
            layers.append(Block(channels, size))
            channels = size
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, classes))


def resolve(sirius, dataset, model):
    if sirius:
        if dataset or model:
            raise ValueError("--sirius is a preset; use --dataset and --model separately")
        return "colored-mnist", "resnet100"
    return dataset or "bars", model or "mlp"
