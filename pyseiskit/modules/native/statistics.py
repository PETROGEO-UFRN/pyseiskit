import numpy as np

from . import kernels
from .layout import isNativeFloatArray

# numpy's own steps of np.percentile (method "linear"), to finish its computation from the two
# order statistics the native kernel selects: the same functions, so the same rounding and
# result type. None when this numpy has other internals: then np.percentile does it all.
try:
    from numpy.lib import _function_base_impl as __numpyQuantiles

    __getVirtualIndex = __numpyQuantiles._QuantileMethods["linear"]["get_virtual_index"]
    __linearMethod = __numpyQuantiles._QuantileMethods["linear"]
    __getIndexes = __numpyQuantiles._get_indexes
    __getGamma = __numpyQuantiles._get_gamma
    __lerp = __numpyQuantiles._lerp
    __isValidQuantile = __numpyQuantiles._quantile_is_valid
except (ImportError, AttributeError, KeyError):
    __numpyQuantiles = None


def absolutePercentile(amplitudes, percentile):
    """
    np.percentile(np.abs(amplitudes), percentile), value and type, without sorting a copy of
    the data: the two magnitudes the interpolation needs come from a radix selection over the
    float bits (native kernel), then numpy's own interpolation steps finish the computation.
    """
    if (
        __numpyQuantiles is None
        or not isNativeFloatArray(amplitudes)
        or amplitudes.size == 0
        or isinstance(percentile, (np.ndarray, list, tuple))
    ):
        return np.percentile(np.absolute(amplitudes), percentile)

    # *** np.percentile, step by step (numpy/lib/_function_base_impl.py: percentile, _quantile)
    weakQuantile = type(percentile) in (int, float)
    quantile = np.true_divide(percentile, 100, out=...)
    if quantile.ndim != 0 or not __isValidQuantile(quantile):
        return np.percentile(np.absolute(amplitudes), percentile)
    valueCount = amplitudes.size
    virtualIndexes = np.asanyarray(__getVirtualIndex(valueCount, quantile))
    if np.issubdtype(virtualIndexes.dtype, np.integer):
        return np.percentile(np.absolute(amplitudes), percentile)
    # *** a float32 stand-in for the flattened data: only its dtype is read
    previousIndexes, nextIndexes = __getIndexes(np.empty(0, dtype=amplitudes.dtype), virtualIndexes, valueCount)

    ranks = [int(previousIndexes) % valueCount, int(nextIndexes) % valueCount]
    magnitudes = kernels.absoluteOrderStatistics(amplitudes, ranks)
    if magnitudes is None:
        # *** NaNs: numpy's result is NaN, with its own type and warnings
        return np.percentile(np.absolute(amplitudes), percentile)

    # *** arr[previous_indexes] and arr[next_indexes] on the partitioned data: the same
    # *** indexing, on the two values only
    orderStatistics = np.array(magnitudes, dtype=amplitudes.dtype)
    previous = orderStatistics[np.zeros_like(previousIndexes)]
    following = orderStatistics[np.ones_like(nextIndexes)]
    gamma = __getGamma(virtualIndexes, previousIndexes, __linearMethod)
    if weakQuantile:
        gamma = float(gamma)
    else:
        gamma = gamma.reshape(virtualIndexes.shape)
    return __lerp(previous, following, gamma)
