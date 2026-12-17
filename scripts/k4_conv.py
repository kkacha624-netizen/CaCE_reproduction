"""One fixed NCHW stride-one correlation. No im2col or global workspace."""
import torch
import triton
import triton.language as tl


@triton.jit
def _conv(X, W, Y, TILE: tl.constexpr):
    n = tl.program_id(1)
    pos = tl.program_id(0) * TILE + tl.arange(0, TILE)
    y, x = pos // 28, pos % 28
    c = tl.arange(0, 16)
    o = tl.arange(0, 16)
    acc = tl.zeros((TILE, 16), tl.float32)
    for d in tl.static_range(9):
        yy, xx = y + d // 3 - 1, x + d % 3 - 1
        valid = (pos < 784) & (yy >= 0) & (yy < 28) & (xx >= 0) & (xx < 28)
        idx = (n * 16 + c[None, :]) * 784 + yy[:, None] * 28 + xx[:, None]
        patch = tl.load(X + idx, mask=valid[:, None], other=0.)
        weight = tl.load(W + (o[None, :] * 16 + c[:, None]) * 9 + d)
        acc = tl.dot(patch, weight, acc, input_precision="ieee")
    out = (n * 16 + o[None, :]) * 784 + pos[:, None]
    tl.store(Y + out, acc, mask=pos[:, None] < 784)


def conv(x, weight, tile):
    if (tile not in (64, 128) or not 0 < len(x) <= 4096 or x.shape[1:] != (16, 28, 28)
            or weight.shape != (16, 16, 3, 3) or x.device != weight.device
            or any(not t.is_cuda or not t.is_contiguous() or t.dtype != torch.float32
                   for t in (x, weight))):
        raise ValueError("expected contiguous FP32 NCHW and OIHW")
    out = torch.empty_like(x)
    _conv[(triton.cdiv(784, tile), len(x))](x, weight, out, tile, num_warps=4)
    return out
