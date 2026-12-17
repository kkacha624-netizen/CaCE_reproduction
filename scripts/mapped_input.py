"""Expose a PyTorch-owned pinned FP32 tensor through its HIP device mapping."""
import ctypes

import torch


class MappedArray:
    def __init__(self, host, pointer):
        self.owner = host
        self.__cuda_array_interface__ = dict(
            shape=tuple(host.shape), typestr="<f4", version=2,
            strides=tuple(s * host.element_size() for s in host.stride()),
            data=(pointer, False))


def mapped_input(host):
    if not torch.version.hip or host.device.type != "cpu" or not host.is_pinned():
        raise RuntimeError("Expected ROCm and pinned CPU storage")
    if host.dtype != torch.float32 or not host.numel() or host.storage_offset():
        raise ValueError("Expected nonempty FP32 input at allocation base")
    # Resolve the same HIP runtime used by the installed PyTorch extension.
    runtime = ctypes.CDLL(torch._C.__file__)
    get_pointer = runtime.hipHostGetDevicePointer
    get_pointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
    get_pointer.restype = ctypes.c_int
    pointer = ctypes.c_void_p()
    status = get_pointer(ctypes.byref(pointer), host.data_ptr(), 0)
    if status or not pointer.value:
        raise RuntimeError(f"HIP host mapping failed: {status}")
    view = torch.as_tensor(MappedArray(host, pointer.value), device="cuda")
    if (view.data_ptr() != pointer.value or view.stride() != host.stride()
            or view.shape != host.shape or view.dtype != host.dtype):
        raise RuntimeError("Device view does not alias the requested mapping")
    # Read via a GPU operation. Keep host alive until all kernels finish.
    index = (0,) * host.ndim
    original = host[index].item()
    torch.cuda.synchronize()
    try:
        host[index] = -2.0
        if (view[index] + 1).item() != -1.0:
            raise RuntimeError("GPU could not observe CPU update")
    finally:
        torch.cuda.synchronize()
        host[index] = original
    if not torch.equal(view.cpu(), host):
        raise RuntimeError("Mapped input contents differ")
    return view
