"""FP32 stride-one 16-channel residual epilogue for the first 16 blocks."""
import torch
import triton
import triton.language as tl


@triton.jit
def _residual(X,W,S,B,R,Y):
    n = tl.program_id(1)
    pos = tl.program_id(0)*128 + tl.arange(0,128)
    y,x = pos//28,pos%28
    c,o = tl.arange(0,16),tl.arange(0,16)
    a = tl.zeros((128,16),tl.float32)
    for d in tl.static_range(9):
        yy,xx = y+d//3-1,x+d%3-1
        valid = (pos<784)&(yy>=0)&(yy<28)&(xx>=0)&(xx<28)
        idx = (n*16+c[None,:])*784+yy[:,None]*28+xx[:,None]
        patch = tl.load(X+idx,mask=valid[:,None],other=0.)
        w = tl.load(W+(o[None,:]*16+c[:,None])*9+d)
        a = tl.dot(patch,w,a,input_precision="ieee")
    idx = (n*16+o[None,:])*784+pos[:,None]
    mask = pos[:,None]<784
    skip = tl.load(R+idx,mask=mask,other=0.)
    a = a*tl.load(S+o)[None,:]+tl.load(B+o)[None,:]
    tl.store(Y+idx,tl.maximum(a+skip,0.),mask=mask)


def residual(x,w,s,b,skip):
    if (not x.is_cuda or not 0 < len(x) <= 4096 or x.shape[1:] != (16,28,28)
            or skip.shape != x.shape or w.shape != (16,16,3,3)
            or s.shape != (16,) or b.shape != (16,)
            or any(t.device != x.device or t.dtype != torch.float32 for t in (w,s,b,skip,x))):
        raise ValueError("unsupported residual layout")
    z = x.contiguous()
    out = torch.empty_like(z)
    _residual[(7,len(x))](z,w.contiguous(),s.contiguous(),b.contiguous(),skip.contiguous(),
                          out,num_warps=4,num_stages=2)
    return out
