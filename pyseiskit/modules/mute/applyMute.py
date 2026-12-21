import math

import numpy as np
import numpy.typing as np_types

from .contracts import MuteContract
from ..native import kernels, getTraceLayout, emptyLike

# *** SU's NINT(x): rounds half away from zero, adding 0.5 in double precision
NEAREST_INTEGER_OFFSET = 0.5
# *** traces with the same mute length are muted together with slices when each length has at
# *** least this many traces (e.g. a line sorted by shot); otherwise all traces are muted in
# *** one vectorized pass, cheaper when lengths are few traces each (e.g. one shot)
MINIMUM_TRACES_PER_MUTE_LENGTH = 8


def __roundLikeSU(values: np_types.NDArray) -> np_types.NDArray:
    # NINT on float32 values: (int)(x + 0.5) for x > 0, (int)(x - 0.5) otherwise, in double
    doubles = values.astype(np.float64)
    shifted = np.where(doubles > 0.0, doubles + NEAREST_INTEGER_OFFSET, doubles - NEAREST_INTEGER_OFFSET)
    return np.trunc(shifted).astype(np.int64)


def __interpolateMuteTimes(
    traceKeys: np_types.NDArray,
    muteKeys: np_types.NDArray,
    muteTimes: np_types.NDArray,
    firstSampleTime: np.float32
) -> np_types.NDArray:
    # SU's intlin in float32: left of the first key the time is the trace's first sample time,
    # right of the last key it is the last mute time; keys may increase or decrease
    lastIndex = len(muteKeys) - 1
    if muteKeys[0] <= muteKeys[lastIndex]:
        # *** the last curve point whose key is not above the trace's key (SU's xindex)
        pointIndices = np.searchsorted(muteKeys, traceKeys, side="right") - 1
        beforeCurve = traceKeys < muteKeys[0]
        afterCurve = traceKeys > muteKeys[lastIndex]
    else:
        # *** decreasing keys: the last curve point whose key is not below the trace's key
        pointIndices = np.searchsorted(-muteKeys, -traceKeys, side="right") - 1
        beforeCurve = traceKeys > muteKeys[0]
        afterCurve = traceKeys < muteKeys[lastIndex]
    pointIndices = np.clip(pointIndices, 0, max(lastIndex - 1, 0))
    nextIndices = np.minimum(pointIndices + 1, lastIndex)

    # *** yin[i] + (x - xin[i]) * (yin[i+1] - yin[i]) / (xin[i+1] - xin[i]), in that order
    with np.errstate(divide="ignore", invalid="ignore"):
        keyOffsets = traceKeys - muteKeys[pointIndices]
        timeSteps = muteTimes[nextIndices] - muteTimes[pointIndices]
        keySteps = muteKeys[nextIndices] - muteKeys[pointIndices]
        times = muteTimes[pointIndices] + keyOffsets * timeSteps / keySteps
    times[(traceKeys == muteKeys[lastIndex]) | (lastIndex == 0)] = muteTimes[lastIndex]
    times[afterCurve] = muteTimes[lastIndex]
    times[beforeCurve] = firstSampleTime
    return times


def __getTaperWeights(taperSamples: int) -> np_types.NDArray:
    # sine squared, rising to 1: sin((k + 1) * pi / (2 * taperSamples)) in double, stored as float
    weights = np.empty(taperSamples, dtype=np.float32)
    for taperIndex in range(taperSamples):
        sine = np.float32(math.sin((taperIndex + 1) * math.pi / (2 * taperSamples)))
        weights[taperIndex] = sine * sine
    return weights


def __getTaperedSamples(mutedSamples, taperIndices, numberSamples: int, muteBelow: bool):
    # the samples tapered by the weights taperIndices, and whether SU tapers each (never sample 0)
    if not muteBelow:
        taperedSamples = mutedSamples + taperIndices
        return taperedSamples, (taperedSamples > 0) & (taperedSamples < numberSamples)
    taperedSamples = numberSamples - mutedSamples - 1 - taperIndices
    return taperedSamples, (numberSamples > mutedSamples + taperIndices) & (mutedSamples + taperIndices > 0)


@MuteContract
def applyMute(
    gatherAmplitudes: np_types.NDArray,
    traceKeys: np_types.NDArray,
    muteKeys: np_types.NDArray,
    muteTimes: np_types.NDArray,
    intervalTimeSamples: float,
    taperSamples: int = 0,
    muteBelow: bool = False,
    firstSampleTime: float = 0.0
) -> np_types.NDArray:
    """
    Zeroes each trace above (or below) a mute time interpolated along a header key, as SU's
    `sumute key= xmute= tmute= ntaper= mode=0|1` does, value for value (in float32, as SU).

    \nEach trace's mute time is linearly interpolated from the (muteKeys, muteTimes) points at
    the trace's key. Left of the first point the time is firstSampleTime (nothing is muted),
    right of the last point it is the last mute time.

    \nAbove (default): the samples before the mute time are zeroed, and the taperSamples
    samples after them are multiplied by a rising sine squared taper. Below: the samples
    after the mute time are zeroed, with the taper before them. Like SU, a mute starting at
    the first sample does not taper that sample.

    Parameters
    ----------
    gatherAmplitudes : np_types.NDArray
        Traces to mute [2D: samples x traces].
    traceKeys : np_types.NDArray
        Key of each trace, e.g. its offset or channel [1D: traces] (`sumute key=`).
    muteKeys : np_types.NDArray
        Keys of the mute curve's points, increasing or decreasing [1D] (`xmute=`).
    muteTimes : np_types.NDArray
        Mute time in seconds at each of the curve's points [1D] (`tmute=`).
    intervalTimeSamples : float
        Time step between samples in seconds.
    taperSamples : int
        Number of samples tapered next to the zeroed ones (`ntaper=`).
    muteBelow : bool
        Mute after the curve instead of before it (`mode=1`).
    firstSampleTime : float
        Time of the first sample in seconds (SU's delrt header, in ms there).
    """
    if gatherAmplitudes.ndim != 2:
        raise ValueError("gatherAmplitudes must be a 2D array of shape (samples, traces).")
    numberSamples, numberTraces = gatherAmplitudes.shape
    traceKeys = np.asarray(traceKeys)
    if traceKeys.shape != (numberTraces,):
        raise ValueError("traceKeys must hold one key per trace.")
    # *** like SU, the curve, the keys and the times are float32
    muteKeys = np.asarray(muteKeys, dtype=np.float32)
    muteTimes = np.asarray(muteTimes, dtype=np.float32)
    if muteKeys.ndim != 1 or muteKeys.shape != muteTimes.shape or len(muteKeys) == 0:
        raise ValueError("muteKeys and muteTimes must be 1D arrays of the same, non-zero length.")
    if taperSamples < 0:
        raise ValueError("taperSamples can't be negative.")

    dataType = np.result_type(gatherAmplitudes.dtype, np.float32)
    interval = np.float32(intervalTimeSamples)
    startTime = np.float32(firstSampleTime)
    taperWeights = __getTaperWeights(taperSamples)
    taperIndices = np.arange(taperSamples)

    traceTimes = __interpolateMuteTimes(traceKeys.astype(np.float32), muteKeys, muteTimes, startTime)
    if not muteBelow:
        # *** SU mode=0: NINT((t - tmin) / dt) samples zeroed from the top, at most all of them
        mutedSamples = np.minimum(__roundLikeSU((traceTimes - startTime) / interval), numberSamples)
    else:
        # *** SU mode=1: NINT((tmin + nt * dt - t) / dt) samples zeroed from the bottom
        traceEnd = startTime + np.float32(numberSamples) * interval
        mutedSamples = np.maximum(__roundLikeSU((traceEnd - traceTimes) / interval), 0)

    layout = getTraceLayout(gatherAmplitudes)
    if layout is not None:
        # *** float32 gathers: the copy, the zeros and the taper in one parallel pass, laid out as the input
        mutedAmplitudes = emptyLike(gatherAmplitudes)
        kernels.mute(gatherAmplitudes, mutedAmplitudes, numberSamples, numberTraces, layout, mutedSamples.astype(np.int64), taperWeights, muteBelow)
        return mutedAmplitudes

    mutedAmplitudes = gatherAmplitudes.astype(dataType, copy=True)
    muteLengths, lengthOfTrace = np.unique(mutedSamples, return_inverse=True)
    if mutedAmplitudes.flags.f_contiguous and numberTraces >= MINIMUM_TRACES_PER_MUTE_LENGTH * len(muteLengths):
        # *** traces stored one after another (as in SU files): the traces of each mute length
        # *** (from one sort) are muted with slices along their rows in the traces view
        tracesView = mutedAmplitudes.T
        traceOrder = np.argsort(lengthOfTrace, kind="stable")
        tracesByLength = np.split(traceOrder, np.cumsum(np.bincount(lengthOfTrace, minlength=len(muteLengths)))[:-1])
        for lengthIndex in range(len(muteLengths)):
            lengthTraces = tracesByLength[lengthIndex]
            muteLength = int(muteLengths[lengthIndex])
            if muteLength > 0 and not muteBelow:
                tracesView[lengthTraces, :muteLength] = 0
            elif muteLength > 0:
                tracesView[lengthTraces, max(numberSamples - muteLength, 0):] = 0
            taperedSamples, tapered = __getTaperedSamples(muteLength, taperIndices, numberSamples, muteBelow)
            if tapered.any():
                tracesView[np.ix_(lengthTraces, taperedSamples[tapered])] *= taperWeights[tapered]
        return mutedAmplitudes

    # *** one pass over every trace, with the mask laid out as the data is in memory
    sampleIndices = np.arange(numberSamples)
    if mutedAmplitudes.flags.f_contiguous:
        tracesView = mutedAmplitudes.T  # traces stored one after another, as in SU files
        if not muteBelow:
            np.putmask(tracesView, sampleIndices < mutedSamples[:, np.newaxis], 0)
        else:
            np.putmask(tracesView, sampleIndices >= numberSamples - mutedSamples[:, np.newaxis], 0)
    elif not muteBelow:
        np.putmask(mutedAmplitudes, sampleIndices[:, np.newaxis] < mutedSamples, 0)
    else:
        np.putmask(mutedAmplitudes, sampleIndices[:, np.newaxis] >= numberSamples - mutedSamples, 0)
    traceIndices = np.arange(numberTraces)
    for taperIndex in range(taperSamples):
        taperedSamples, tapered = __getTaperedSamples(mutedSamples, taperIndex, numberSamples, muteBelow)
        mutedAmplitudes[taperedSamples[tapered], traceIndices[tapered]] *= taperWeights[taperIndex]
    return mutedAmplitudes
