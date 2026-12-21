import numpy as np

from . import kernels
from .layout import getTraceLayout
from .allocation import emptyLike

# *** traceStatistics kinds and applyPerTrace operations (normalization.c)
MAX_MAGNITUDE = 0
MEAN_SQUARE = 1
MEDIAN_MAGNITUDE = 2
MEDIAN = 3
DIVIDE = 0
SUBTRACT = 1


def computeTraceStatistics(gatherAmplitudes, kind):
    """
    One float32 value per trace of a float32 gather (see getTraceLayout), as numpy computes it
    along the sample axis: np.max(np.abs(x), axis=0), np.mean(np.square(x), axis=0),
    np.median(np.abs(x), axis=0) or np.median(x, axis=0). The traces whose median numpy
    must pick (NaNs, or a zero in the middle, whose sign depends on numpy's partition) are
    left to np.median.
    """
    layout = getTraceLayout(gatherAmplitudes)
    numberSamples, numberTraces = gatherAmplitudes.shape
    statistics = np.empty(numberTraces, dtype=np.float32)
    needsNumpy = np.empty(numberTraces, dtype=np.uint8)
    kernels.traceStatistics(gatherAmplitudes, statistics, needsNumpy, numberSamples, numberTraces, layout, kind)
    if kind in (MEDIAN_MAGNITUDE, MEDIAN) and needsNumpy.any():
        numpyTraces = np.flatnonzero(needsNumpy)
        traces = gatherAmplitudes[:, numpyTraces]
        statistics[numpyTraces] = np.median(np.abs(traces) if kind == MEDIAN_MAGNITUDE else traces, axis=0)
    return statistics


def applyPerTrace(gatherAmplitudes, values, operation):
    # gatherAmplitudes / values or gatherAmplitudes - values (one float32 value per trace),
    # in float32, laid out as the gather
    layout = getTraceLayout(gatherAmplitudes)
    result = emptyLike(gatherAmplitudes)
    kernels.applyPerTrace(gatherAmplitudes, result, values, *gatherAmplitudes.shape, layout, operation)
    return result
