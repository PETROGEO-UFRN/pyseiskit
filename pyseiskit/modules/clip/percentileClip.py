import numpy as np
from numpy import typing as np_types

from .contracts.PercentileClip import PercentileClipContract
from ..native import absolutePercentile, clipAmplitudes

@PercentileClipContract
def applyPercentileClip(
	gatherAmplitudes: np_types.NDArray,
    percentile: float
) -> np_types.NDArray:
    """
    Apply a percentile-based clipping to input data.

    Parameters
    ----------
    gatherAmplitudes : np_types.NDArray
        Input data array.
    percentile : float
        Percentile value for clipping.

    Returns
    -------
    np_types.NDArray
        Clipped data array.
    """
    # *** np.percentile(np.absolute(gatherAmplitudes), percentile), without sorting a copy
    maxTraceAmplitude = absolutePercentile(gatherAmplitudes, percentile)
    clippedTraces = clipAmplitudes(gatherAmplitudes, -maxTraceAmplitude, maxTraceAmplitude)
    return clippedTraces
