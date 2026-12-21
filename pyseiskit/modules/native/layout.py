import numpy as np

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
