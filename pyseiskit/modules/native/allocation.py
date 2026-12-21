import numpy as np

from . import kernels

# *** buffers this size and up come from the native buffer cache (pool.c): a reused buffer's
# *** pages are mapped already, a fresh one's are faulted in and zeroed by the kernel on the
# *** first write, which costs as much as a light kernel's whole pass
POOLED_MINIMUM_BYTES = 1 << 20


def __allocatePooled(allocate):
    previous = kernels.usePool()
    try:
        return allocate()
    finally:
        kernels.restoreAllocator(previous)


def emptyLike(prototype, dtype=None):
    """
    np.empty_like(prototype, dtype): the same array (its layout included), its buffer from the
    native buffer cache when it is large.
    """
    itemSize = np.dtype(dtype).itemsize if dtype is not None else prototype.dtype.itemsize
    if prototype.size * itemSize < POOLED_MINIMUM_BYTES:
        return np.empty_like(prototype, dtype=dtype)
    return __allocatePooled(lambda: np.empty_like(prototype, dtype=dtype))


def empty(shape, dtype, order="C"):
    """
    np.empty(shape, dtype, order), its buffer from the native buffer cache when it is large.
    """
    if int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize < POOLED_MINIMUM_BYTES:
        return np.empty(shape, dtype=dtype, order=order)
    return __allocatePooled(lambda: np.empty(shape, dtype=dtype, order=order))
