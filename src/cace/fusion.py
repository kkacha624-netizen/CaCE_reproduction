"""Fold adjacent evaluation convolutions and normalization in ResNet paths."""
from copy import deepcopy

from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval


def fold(model):
    if any(layer.training for layer in model.modules()):
        raise ValueError("fusion requires eval mode")
    result = deepcopy(model)
    for path in list(result.modules()):
        if not isinstance(path, nn.Sequential):
            continue
        for i in range(1, len(path)):
            conv, bn = path[i - 1], path[i]
            if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                if bn.running_mean is None or bn.running_var is None:
                    raise ValueError("fusion requires fixed statistics")
                path[i - 1] = fuse_conv_bn_eval(conv, bn)
                path[i] = nn.Identity().eval()
    if any(isinstance(layer, nn.BatchNorm2d) for layer in result.modules()):
        raise ValueError("unpaired BatchNorm")
    return result
