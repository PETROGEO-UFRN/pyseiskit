import numpy as np

from . import kernels
from .allocation import empty

# *** layouts the native kernels read: 2D float32 arrays in this machine's byte order, with
# *** each trace's samples next to each other (order 'F', as in SU files) or each sample's
# *** traces next to each other (order 'C')
TRACE_MAJOR = True
SAMPLE_MAJOR = False


def getTraceLayout(array) -> "bool | None":
    """
    TRACE_MAJOR or SAMPLE_MAJOR when the native kernels can read the array as it is, None when
    the numpy code must handle it (other dtypes, strided views, numpy subclasses).
    """
    if type(array) is not np.ndarray or array.ndim != 2 or array.dtype != np.float32:
        return None
    if array.flags.f_contiguous:
        return TRACE_MAJOR
    if array.flags.c_contiguous:
        return SAMPLE_MAJOR
    return None


def isNativeFloatArray(array) -> bool:
    # a contiguous float32 ndarray of any shape (elementwise kernels don't care about traces)
    return (
        type(array) is np.ndarray
        and array.dtype == np.float32
        and (array.flags.c_contiguous or array.flags.f_contiguous)
    )


def copyArray(array):
    """
    array.copy(): the same values, in order 'C'. Float gathers in order 'F' (as read from SU
    files) are reordered in parallel tiles instead of numpy's strided copy.
    """
    if (
        type(array) is np.ndarray
        and array.ndim == 2
        and array.dtype in (np.float32, np.float64)
        and array.flags.f_contiguous
        and not array.flags.c_contiguous
    ):
        copiedArray = empty(array.shape, array.dtype)
        kernels.copyToSampleMajor(array, copiedArray, *array.shape)
        return copiedArray
    return array.copy()
