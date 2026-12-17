"""Inference only. One program writes a tile for one group of output channels."""
import torch
import triton
import triton.language as tl


@triton.jit
def _finish(Y, idx, mask, a, S, B, o, FUSE: tl.constexpr):
    if FUSE:
        a = tl.maximum(a*tl.load(S+o)[None,:] + tl.load(B+o)[None,:], 0.)
    tl.store(Y+idx, a, mask=mask[:,None])


@triton.jit
def _linear(X,W,Y,S,B,N,H:tl.constexpr,C:tl.constexpr,M:tl.constexpr,
            O:tl.constexpr,K:tl.constexpr,BASE:tl.constexpr,FUSE:tl.constexpr):
    p = tl.program_id(0)*M + tl.arange(0,M)
    if BASE:
        n = tl.program_id(1)
        pos = p
        valid = p < H*H
        o = tl.arange(0,O)
    else:
        n = p // (H*H)
        pos = p % (H*H)
        valid = n < N
        o = tl.program_id(1)*O + tl.arange(0,O)
    acc = tl.zeros((M,O),tl.float32)
    for d in tl.static_range(9):
        yy = pos//H + d//3 - 1
        xx = pos%H + d%3 - 1
        keep = valid & (yy>=0) & (yy<H) & (xx>=0) & (xx<H)
        for group in tl.static_range(C//K):
            c = group*K + tl.arange(0,K)
            idx = n*C*H*H + yy*H + xx
            a = tl.load(X+idx[:,None]+c[None,:]*H*H,mask=keep[:,None],other=0.)
            if BASE:
                w = tl.load(W+(o[None,:]*C+c[:,None])*9+d)
            else:
                w = tl.load(W+(d*C+c[:,None])*C+o[None,:])
            acc = tl.dot(a,w,acc,input_precision="ieee")
    _finish(Y,(n*C*H*H+pos)[:,None]+o[None,:]*H*H,valid,acc,S,B,o,FUSE)


@triton.jit
def _read(X,base,c,yy,xx,inside):
    ptr = X+(base+yy*28+xx)[:,None]+c[None,:]*784
    if inside:
        value = tl.load(ptr)
    else:
        ok = (yy>=0)&(yy<28)&(xx>=0)&(xx<28)
        value = tl.load(ptr,mask=ok[:,None],other=0.)
    return value


@triton.jit
def _pair(X,W,Y,S,B,FUSE:tl.constexpr):
    # 8 rows x 4 adjacent pairs, 4x4 programs per image.
    tile = tl.program_id(0)
    base = tl.program_id(1)*12544
    lane = tl.arange(0,32)
    y0, x0 = tile//4*8, tile%4*8
    y, x = y0+lane//4, x0+2*(lane%4)
    inside = (y0>0)&(y0+8<28)&(x0>0)&(x0+8<28)
    c = tl.arange(0,16)
    a = tl.zeros((32,16),tl.float32)
    b = tl.zeros((32,16),tl.float32)
    for r in tl.static_range(3):
        yy = y+r-1
        l = _read(X,base,c,yy,x-1,inside)
        m = _read(X,base,c,yy,x,inside)
        n = _read(X,base,c,yy,x+1,inside)
        q = _read(X,base,c,yy,x+2,inside)
        ptr = W+r*768+c[:,None]*16+c[None,:]
        u,v,w = tl.load(ptr),tl.load(ptr+256),tl.load(ptr+512)
        a = tl.dot(l,u,a,input_precision="ieee")
        a = tl.dot(m,v,a,input_precision="ieee")
        a = tl.dot(n,w,a,input_precision="ieee")
        b = tl.dot(m,u,b,input_precision="ieee")
        b = tl.dot(n,v,b,input_precision="ieee")
        b = tl.dot(q,w,b,input_precision="ieee")
    idx = (base+y*28+x)[:,None]+c[None,:]*784
    keep = (y<28)&(x<28)
    _finish(Y,idx,keep,a,S,B,c,FUSE)
    _finish(Y,idx+1,keep,b,S,B,c,FUSE)


def launch(x,w,s,b,cfg,fused):
    n,c,h,width = x.shape
    if (not x.is_cuda or not 0 < n <= 4096 or c*h != 448 or width != h
            or c not in (16,32,64) or (cfg in ("base","pair") and c != 16)
            or any(t.dtype != torch.float32 or t.device != x.device for t in (x,w,s,b))):
        raise ValueError("expected supported FP32 GPU feature map")
    z = x.contiguous()
    out = torch.empty_like(z)
    if cfg == "pair":
        _pair[(16,n)](z,w,out,s,b,fused,num_warps=2,num_stages=2)
    else:
        base = cfg == "base"
        m,o,k = (64,32,32) if cfg == "wide" else (128,16,16)
        grid = (7,n) if base else (triton.cdiv(n*h*h,m),c//o)
        _linear[grid](z,w,out,s,b,n,h,c,m,o,k,base,fused,num_warps=4,num_stages=2)
    return out
