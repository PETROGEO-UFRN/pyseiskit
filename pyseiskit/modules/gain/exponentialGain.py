import numpy as np
import numpy.typing as np_types

from .contracts.ExponentialGainContract import ExponentialGainContract
from ..math import customMath
from ..native import kernels, getTraceLayout, emptyLike

@ExponentialGainContract
def applyExponentialGain(
    gatherAmplitudes: np_types.NDArray,
    coefficient: float,
    intervalTimeSamples: float
) -> np_types.NDArray:
    """
    Apply an exponential time gain (exp(power * t)) to the data, as SU's `sugain epow=` does.

    Parameters
    ----------
    gatherAmplitudes : np_types.NDArray
        Input data array [2D array]
    coefficient : float
        Scalar multiplied by time in the exponent.
    intervalTimeSamples : float
        Time step between samples in seconds.
    """
    # *** keep the data's precision (float32 stays float32): the small float64 factor would
    # *** otherwise turn the whole result into float64, doubling its memory and time
    dataType = np.result_type(gatherAmplitudes.dtype, np.float32)

    # *** like SU, times and coefficient * t in the data's precision, exp in double precision
    timeVector = np.arange(gatherAmplitudes.shape[0], dtype=dataType) * dataType.type(intervalTimeSamples)
    exponents = dataType.type(coefficient) * timeVector
    # *** exp with the C library's exp, as SU
    factor = np.empty_like(exponents)
    customMath.exp(exponents, factor)

    # *** float32 gathers: the same float32 products in one parallel pass, laid out as the input
    layout = getTraceLayout(gatherAmplitudes)
    if layout is not None:
        gainedAmplitudes = emptyLike(gatherAmplitudes)
        kernels.scaleSamples(gatherAmplitudes, gainedAmplitudes, factor, *gatherAmplitudes.shape, layout)
        return gainedAmplitudes

    gainedAmplitudes = gatherAmplitudes * factor[:, np.newaxis]
    
    return gainedAmplitudes
