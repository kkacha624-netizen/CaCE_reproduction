"""FP32 16-channel 3x3 convolution with tiles spanning image boundaries."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pixel(X,n,c,y,x,valid):
    ptr = X+(n[:,None]*16+c[None,:])*784+(y*28+x)[:,None]
    keep = valid & (x>=0) & (x<28) & (y>=0) & (y<28)
    return tl.load(ptr,mask=keep[:,None],other=0.)


@triton.jit
def _store(Y,R,S,B,a,n,pos,o,valid,ADD:tl.constexpr):
    idx = (16*n[:,None]+o[None,:])*784+pos[:,None]
    v = a*tl.load(S+o)[None,:]+tl.load(B+o)[None,:]
    if ADD:
        v += tl.load(R+idx,mask=valid[:,None],other=0.)
    tl.store(Y+idx,tl.maximum(v,0.),mask=valid[:,None])


@triton.jit
def _k10compact(X,W,S,B,R,Y,N,ADD:tl.constexpr,ALT:tl.constexpr):
    p = tl.program_id(0)*128+tl.arange(0,128)
    n,pos = p//784,p%784
    y,x = pos//28,pos%28
    c,o = tl.arange(0,16),tl.arange(0,16)
    a = tl.zeros((128,16),tl.float32)
    for d in tl.static_range(9):
        patch = _pixel(X,n,c,y+d//3-1,x+d%3-1,n<N)
        if ALT:
            w = tl.load(W+d*256+o[None,:]*16+c[:,None])
        else:
            w = tl.load(W+d*256+c[:,None]*16+o[None,:])
        a = tl.dot(patch,w,a,input_precision="ieee")
    _store(Y,R,S,B,a,n,pos,o,n<N,ADD)


@triton.jit
def _k10pair(X,W,S,B,R,Y,N,ADD:tl.constexpr):
    p = tl.program_id(0)*64+tl.arange(0,64)
    n,pos = p//392,(p%392)*2
    y,x = pos//28,pos%28
    c,o = tl.arange(0,16),tl.arange(0,16)
    a = tl.zeros((64,16),tl.float32)
    b = tl.zeros((64,16),tl.float32)
    for dy in tl.static_range(3):
        yy = y+dy-1
        l = _pixel(X,n,c,yy,x-1,n<N)
        m = _pixel(X,n,c,yy,x,n<N)
        r = _pixel(X,n,c,yy,x+1,n<N)
        t = _pixel(X,n,c,yy,x+2,n<N)
        w = W+dy*768+c[:,None]*16+o[None,:]
        w0 = tl.load(w)
        w1 = tl.load(w+256)
        w2 = tl.load(w+512)
        a = tl.dot(l,w0,a,input_precision="ieee")
        a = tl.dot(m,w1,a,input_precision="ieee")
        a = tl.dot(r,w2,a,input_precision="ieee")
        b = tl.dot(m,w0,b,input_precision="ieee")
        b = tl.dot(r,w1,b,input_precision="ieee")
        b = tl.dot(t,w2,b,input_precision="ieee")
    _store(Y,R,S,B,a,n,pos,o,n<N,ADD)
    _store(Y,R,S,B,b,n,pos+1,o,n<N,ADD)


def launch(x,w,s,b,r,key,resources):
    z = x.contiguous()
    out = torch.empty_like(z)
    skip = z if r is None else r.contiguous()
    grid = (triton.cdiv(len(z)*784,128),)
    if key == "pair":
        kernel = _k10pair[grid](z,w,s,b,skip,out,len(z),r is not None,num_warps=4,num_stages=2)
    else:
        kernel = _k10compact[grid](z,w,s,b,skip,out,len(z),r is not None,key=="alt",
                                    num_warps=4,num_stages=2)
    if resources is not None:
        resources.update(registers=getattr(kernel,"n_regs",None),spills=getattr(kernel,"n_spills",None),
                         shared_bytes=getattr(getattr(kernel,"metadata",None),"shared",None))
    return out
