"""Optional ROCm worker only. FP32 NCHW inference."""
import torch
import triton
import triton.language as tl


@triton.jit
def _tail(X, Skip, Mean, Scale, Bias, Out, n, C: tl.constexpr, S: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    mask = i < n
    c = i // S % C
    x = tl.load(X + i, mask, other=0.)
    skip = tl.load(Skip + i, mask, other=0.)
    y = (x - tl.load(Mean + c)) * tl.load(Scale + c) + tl.load(Bias + c)
    z = skip + y
    tl.store(Out + i, tl.where(z < 0., 0., z), mask)


def fused(x, skip, mean, scale, bias):
    n, c, h, w = x.shape
    if (not x.is_cuda or x.shape != skip.shape or not 0 < x.numel() < 2**31
            or any(t.numel() != c for t in (mean, scale, bias))
            or any(t.device != x.device or not t.is_contiguous() or t.dtype != torch.float32
                   for t in (x, skip, mean, scale, bias))):
        raise ValueError("expected contiguous GPU FP32 with matching shapes")
    out = torch.empty_like(x)
    _tail[(triton.cdiv(x.numel(), 256),)](
        x, skip, mean, scale, bias, out, x.numel(), c, h*w)
    return out
