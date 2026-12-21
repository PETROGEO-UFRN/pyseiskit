import numpy as np

from . import kernels
from .layout import isNativeFloatArray
from .allocation import emptyLike


def clipAmplitudes(amplitudes, lowerLimit, upperLimit):
    """
    np.clip(amplitudes, a_min=lowerLimit, a_max=upperLimit), value, type and layout: float32
    data in one parallel pass (numpy's clip loop: a NaN sample stays NaN), anything else by
    numpy itself.
    """
    if not isNativeFloatArray(amplitudes):
        return np.clip(amplitudes, a_min=lowerLimit, a_max=upperLimit)
    # *** the type np.clip computes in: Python floats take the data's type, numpy scalars
    # *** (e.g. np.percentile's float64) their own
    resultType = np.result_type(amplitudes, lowerLimit, upperLimit)
    if resultType not in (np.float32, np.float64) or np.ndim(lowerLimit) != 0 or np.ndim(upperLimit) != 0:
        return np.clip(amplitudes, a_min=lowerLimit, a_max=upperLimit)
    with np.errstate(over="ignore"):
        lower = float(np.asarray(lowerLimit, dtype=resultType))
        upper = float(np.asarray(upperLimit, dtype=resultType))
    clippedAmplitudes = emptyLike(amplitudes, dtype=resultType)
    kernels.clip(amplitudes, clippedAmplitudes, lower, upper)
    return clippedAmplitudes
