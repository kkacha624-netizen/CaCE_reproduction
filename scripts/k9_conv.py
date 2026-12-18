"""Packed [tap,input,output] FP32 filters. NCHW inference only."""
import torch
import triton
import triton.language as tl


@triton.jit
def _k9tile(X,W,S,B,R,Y,M:tl.constexpr,SQUARE:tl.constexpr,
            INNER:tl.constexpr,ADD:tl.constexpr):
    tile,n = tl.program_id(0),tl.program_id(1)
    lane = tl.arange(0,M)
    if SQUARE:
        y = tile//4*8+lane//8
        x = tile%4*8+lane%8
    else:
        y = (tile*M+lane)//28
        x = (tile*M+lane)%28
    valid = (y<28)&(x<28)
    c = tl.arange(0,16)
    o = tl.arange(0,16)
    acc = tl.zeros((M,16),tl.float32)
    for d in tl.static_range(9):
        yy,xx = y+d//3-1,x+d%3-1
        ptr = X+(n*16+c[None,:])*784+(yy*28+xx)[:,None]
        mask = valid&(yy>=0)&(yy<28)&(xx>=0)&(xx<28)
        if INNER:
            if (tile//4>=1)&(tile//4<=2)&(tile%4>=1)&(tile%4<=2):
                a = tl.load(ptr)
            else:
                a = tl.load(ptr,mask=mask[:,None],other=0.)
        else:
            a = tl.load(ptr,mask=mask[:,None],other=0.)
        w = tl.load(W+(d*16+c[:,None])*16+o[None,:])
        acc = tl.dot(a,w,acc,input_precision="ieee")
    idx = (n*16+o[None,:])*784+(y*28+x)[:,None]
    acc = acc*tl.load(S+o)[None,:]+tl.load(B+o)[None,:]
    if ADD:
        acc += tl.load(R+idx,mask=valid[:,None],other=0.)
    tl.store(Y+idx,tl.maximum(acc,0.),mask=valid[:,None])


@triton.jit
def _k9post(X,S,B,R,Y,N,C:tl.constexpr,HW:tl.constexpr):
    i = tl.program_id(0)*256+tl.arange(0,256)
    c = i//HW%C
    a = tl.load(X+i,mask=i<N,other=0.)
    skip = tl.load(R+i,mask=i<N,other=0.)
    v = a*tl.load(S+c)+tl.load(B+c)+skip
    tl.store(Y+i,tl.maximum(v,0.),mask=i<N)


def launch(x,w,s,b,r,cfg,resources=None):
    m,warps,stages,square,inner = cfg
    z = x.contiguous()
    out = torch.empty_like(z)
    grid = (16 if square else triton.cdiv(784,m),len(x))
    kernel = _k9tile[grid](z,w,s,b,z if r is None else r.contiguous(),out,m,square,inner,
                           r is not None,num_warps=warps,num_stages=stages)
    if resources is not None:
        resources.update(registers=getattr(kernel,"n_regs",None),
                         spills=getattr(kernel,"n_spills",None),
                         shared_bytes=getattr(getattr(kernel,"metadata",None),"shared",None))
    return out


def post(x,s,b,r):
    z = x.contiguous()
    out = torch.empty_like(z)
    _k9post[(triton.cdiv(z.numel(),256),)](z,s,b,r.contiguous(),out,z.numel(),
                                          z.shape[1],z.shape[2]*z.shape[3])
    return out
