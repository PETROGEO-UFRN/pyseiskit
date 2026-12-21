import numpy as np
from numpy import typing as np_types

from ..native import absolutePercentile, isNativeFloatArray, kernels, emptyLike

def __getMinimumTraceSpacing(offsetPosition: np_types.NDArray):
    # Calculate trace spacing robustly (median of non-zero absolute differences)
    abs_diffs = np.abs(np.diff(offsetPosition))
    valid_diffs = abs_diffs[abs_diffs > 0]

    if len(valid_diffs) == 0:
        # Fallback if all traces are literally on the exact same physical offset
        return 1.0
    return np.min(valid_diffs)


def rescaleDataForWiggle(
    data: np_types.NDArray,
    offsetPosition: np_types.NDArray,
    overlap: float = 1.0,
    percentile: float = 100.0
) -> np_types.NDArray:
    """
    Rescales seismic data amplitudes to physical horizontal offsets for wiggle trace plotting.

    Args:
        data: 2D array of amplitudes (samples x traces).
        offsetPosition: 1D array of horizontal trace locations.
        overlap: Controls the maximum horizontal swing. A value of 1.0
            means a maximum amplitude peak will swing exactly 1.0 trace spacing, touching the baseline
            of the adjacent trace.
        percentile: Percentile of absolute amplitudes used as the maximum for scaling.
            Values < 100.0 (e.g., 99.0) ignore extreme outlier spikes when determining the
            normalization reference percentile.
    """
    # Determine maximum scale reference using the specified percentile
    native = isNativeFloatArray(data) and data.ndim == 2 and data.size > 0
    if percentile < 100.0:
        # *** np.percentile(np.abs(data), percentile), without sorting a copy
        dataMax = absolutePercentile(data, percentile)
    elif native:
        # *** np.max(np.abs(data)), in one parallel pass
        dataMax = np.float32(kernels.absoluteMax(data))
    else:
        dataMax = np.max(np.abs(data))

    if dataMax == 0:
        return data.copy()

    # *** divided by a scalar of the data's precision: np.percentile returns float64, which
    # *** would turn float32 data into float64 (integer data becomes float)
    divisor = np.result_type(data.dtype, np.float32).type(dataMax)
    if native:
        # *** float32 data: the division and the scaling below in one parallel pass, each
        # *** rounded to float32 as the two numpy operations
        dataRescaled = emptyLike(data)
        if data.shape[1] == 1:
            kernels.rescale(data, dataRescaled, float(divisor), 1.0, False)
        else:
            multiplier = np.float32(__getMinimumTraceSpacing(offsetPosition) * overlap)
            kernels.rescale(data, dataRescaled, float(divisor), float(multiplier), True)
        return dataRescaled
    dataNormalized = data / divisor

    # For a single trace there is no inter-trace spacing to reference,
    # so the normalized data is already the final result.
    if data.shape[1] == 1:
        return dataNormalized

    minTraceSpacing = __getMinimumTraceSpacing(offsetPosition)

    # Scale normalized data so the maximum deflection equals overlap * trace spacing
    # *** as a scalar of the data's precision: a float64 scale would turn float32 data into float64
    dataRescaled = dataNormalized * dataNormalized.dtype.type(minTraceSpacing * overlap)

    return dataRescaled
