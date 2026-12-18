"""Reusable inference for a fixed paired input. Rebuild after changing inputs."""
from copy import deepcopy
import torch
from torch import nn

from cace.engine import _forward, predict
from cace.__main__ import contrast
from cace.workloads import Block
from .k7 import both, Buffered, reduce64


def compatible(net):
    if type(net) is not nn.Sequential or len(net) != 55:
        return False
    if any(m.training or m._forward_hooks or m._forward_pre_hooks for m in net.modules()):
        return False
    if any(t.dtype != torch.float32 for t in net.parameters()):
        return False
    for i in range(3,52):
        b = net[i]
        if type(b) is not Block or b.down != (i in (19,35)):
            return False
        if list(map(type,b.path)) != [nn.Conv2d,nn.BatchNorm2d,nn.ReLU,nn.Conv2d,nn.BatchNorm2d]:
            return False
        if i < 19:
            for conv in [b.path[0],b.path[3]]:
                if (conv.in_channels,conv.out_channels,conv.stride,conv.kernel_size,
                    conv.padding,conv.dilation,conv.groups,conv.padding_mode,conv.bias) != (
                        16,16,(1,1),(3,3),(1,1),(1,1),1,"zeros",None):
                    return False
            for bn in [b.path[1],b.path[4]]:
                if not bn.affine or not bn.track_running_stats or bn.num_features != 16:
                    return False
    return type(net[0]) is nn.Conv2d and net[0].out_channels == 16 and net[0].stride == (1,1) and (
        net[0].kernel_size == (3,3) and net[0].padding == (1,1) and net[0].dilation == (1,1)
        and type(net[1]) is nn.BatchNorm2d and type(net[2]) is nn.ReLU)


class Runner:
    transform = staticmethod(both)

    def __init__(self, model, host, classes=10):
        if any(m.training for m in model.modules()) or not len(host) or len(host)%2 or host.is_cuda:
            raise ValueError("eval model and nonempty paired CPU inputs required")
        self.host,self.classes = host,classes
        self.fast = bool(torch.version.hip and torch.cuda.is_available() and
                         host.shape[1:] == (3,28,28) and classes == 10 and
                         host.dtype == torch.float32 and compatible(model))
        if self.fast:
            from . import k7_conv
            self.net = self.transform(deepcopy(model).cpu()).cuda()
            self.forward = torch.compile(_forward,fullgraph=True)
            self.x = host.cuda()
            self.buffered = Buffered(host.pin_memory(),self.net,self.forward)
        else:
            self.net = deepcopy(model)
            self.x = host.to(next(model.parameters(),host).device)

    def reload(self, model):
        if any(m.training for m in model.modules()):
            raise ValueError("eval required")
        if self.fast and not compatible(model):
            raise ValueError("incompatible model")
        if self.fast:
            fresh = self.transform(deepcopy(model).cpu())
            if repr(fresh) != repr(self.net):
                raise ValueError("changed architecture")
            self.net.load_state_dict(fresh.state_dict(),strict=True)
        else:
            self.net = deepcopy(model)
            self.x = self.host.to(next(model.parameters(),self.host).device)

    def __call__(self, mode="C5"):
        if mode not in ("C4","C5"):
            raise ValueError(mode)
        if not self.fast:
            y = predict(self.net,self.x,4096,self.classes)
            return y,contrast(y.cpu())
        y = self.buffered() if mode == "C4" else predict(self.net,self.x,4096,10,forward=self.forward)
        return y,reduce64(y,"sum")
