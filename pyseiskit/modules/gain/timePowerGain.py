import numpy as np
import numpy.typing as np_types

from .contracts.TimePowerGainContract import TimePowerGainContract
from ..math import customMath
from ..native import kernels, getTraceLayout, emptyLike

@TimePowerGainContract
def applyTimePowerGain(
    gatherAmplitudes: np_types.NDArray,
    power: float,
    intervalTimeSamples: float
) -> np_types.NDArray:
    """
    Apply a time-power gain (t^power) to the data, as SU's `sugain tpow=` does.

    Parameters
    ----------
    gatherAmplitudes : np_types.NDArray
        Input data array [2D array]
    power : float
        Exponent applied to time (t^power).
    intervalTimeSamples : float
        Time step between samples in seconds.
    """
    # *** keep the data's precision (float32 stays float32): the small float64 factor would
    # *** otherwise turn the whole result into float64, doubling its memory and time
    dataType = np.result_type(gatherAmplitudes.dtype, np.float32)

    # *** like SU, times and power in the data's precision, t^power in double precision
    timeVector = np.arange(gatherAmplitudes.shape[0], dtype=dataType) * dataType.type(intervalTimeSamples)
    precisePower = float(dataType.type(power))

    if power == 0.0:
        # *** t^0 is 1 at every time, t = 0 included (SU leaves the data as it is)
        factor = np.ones(timeVector.shape)
    else:
        # Handle t=0 by setting the factor to 0.0 to prevent domain errors for negative powers
        # *** t^power with the C library's pow, as SU
        factor = np.zeros(timeVector.shape, dtype=dataType)
        positiveTimes = timeVector > 0.0
        times = timeVector[positiveTimes]
        raisedTimes = np.empty_like(times)
        customMath.pow(times, raisedTimes, precisePower)
        factor[positiveTimes] = raisedTimes
    factor = factor.astype(dataType)

    # *** float32 gathers: the same float32 products in one parallel pass, laid out as the input
    layout = getTraceLayout(gatherAmplitudes)
    if layout is not None:
        gainedAmplitudes = emptyLike(gatherAmplitudes)
        kernels.scaleSamples(gatherAmplitudes, gainedAmplitudes, factor, *gatherAmplitudes.shape, layout)
        return gainedAmplitudes

    # Broadcast time factor across all traces
    # factor has shape (samples,), gatherAmplitudes has shape (samples, traces)
    # We expand dimensions of factor to (samples, 1) to broadcast correctly.
    gainedAmplitudes = gatherAmplitudes * factor[:, np.newaxis]
    
    return gainedAmplitudes
