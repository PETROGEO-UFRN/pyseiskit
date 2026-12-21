import math

import numpy as np
import numpy.typing as np_types

from .contracts import AutomaticGainContract
from ..native import kernels, getTraceLayout

# *** SU rounds the window to the nearest sample count: NINT(x) = int(x + 0.5) for x > 0
NEAREST_INTEGER_OFFSET = 0.5
# *** traces gained together: their sums stay in the CPU cache while every window offset is added
TRACES_PER_BLOCK = 64

def __sumWindows(squares: np_types.NDArray, halfWindowSamples: int) -> np_types.NDArray:
    # Sum of the squares in each sample's window [samples x traces], added in SU's order
    numberSamples = squares.shape[0]
    rampOffStart = numberSamples - halfWindowSamples
    windowSums = np.empty_like(squares)

    # *** ramping on (samples 0 to half - 1): SU keeps one running sum, from the first sample
    runningSums = np.cumsum(squares[:2 * halfWindowSamples - 1], axis=0, dtype=squares.dtype)
    windowSums[:halfWindowSamples] = runningSums[halfWindowSamples - 1:]

    # *** full windows: SU sums each window from scratch, from its first sample on
    # *** (float sums depend on their order, so the same order gives the same values)
    middleSamples = rampOffStart - halfWindowSamples
    middleSums = windowSums[halfWindowSamples:rampOffStart]
    middleSums[:] = squares[:middleSamples]
    for offset in range(1, 2 * halfWindowSamples):
        middleSums += squares[offset:offset + middleSamples]

    # *** ramping off: windows from half a window before the sample to the trace end
    firstWindowStart = rampOffStart - halfWindowSamples
    rampOffSums = windowSums[rampOffStart:]
    rampOffSums[:] = squares[firstWindowStart:rampOffStart]
    for offset in range(1, 2 * halfWindowSamples):
        # *** row r (sample rampOffStart + r) sums 2 * half - r samples
        activeRows = min(halfWindowSamples, 2 * halfWindowSamples - offset)
        rampOffSums[:activeRows] += squares[firstWindowStart + offset:firstWindowStart + offset + activeRows]
    return windowSums


@AutomaticGainContract
def applyAGC(
    gatherAmplitudes: np_types.NDArray,
    wagc: float,
    intervalTimeSamples: float
) -> np_types.NDArray:
    """
    Calculates Simple Automatic Gain Control (AGC) of a seismic gather, as SU's
    `sugain agc=1 wagc=2*wagc` does, value for value.

    \nEach sample is divided by the root mean square of the samples in a window around it:
    from half a window before it to half a window after it, shorter near the trace ends.
    Like SU, the first sample is gained by the sample right after the first half window,
    and the last half window divides its sums by one sample less than it sums.

    Parameters
    ----------
    gatherAmplitudes : np_types.NDArray
        Array of gather amplitudes [2D array]
    wagc : float
        Half of the AGC window length in seconds (SU's wagc is the whole window).
    intervalTimeSamples : float
        Time step between samples in seconds.
    """
    # *** float32 data is computed in float32, as SU does (other data in float64)
    dataType = np.result_type(gatherAmplitudes.dtype, np.float32)
    amplitudes = gatherAmplitudes.astype(dataType, copy=False)
    numberSamples, numberTraces = amplitudes.shape

    # *** SU: the whole window in samples, rounded to the nearest, then halved (rounding down)
    windowRatio = dataType.type(2 * wagc) / dataType.type(intervalTimeSamples)
    fullWindowSamples = math.floor(float(windowRatio) + NEAREST_INTEGER_OFFSET)
    if fullWindowSamples > numberSamples:
        raise ValueError(f"wagc={wagc} gives a window of {fullWindowSamples} samples, longer than the traces ({numberSamples}).")
    halfWindowSamples = fullWindowSamples // 2
    if halfWindowSamples < 1:
        raise ValueError(f"wagc={wagc} gives an empty half window.")
    rampOffStart = numberSamples - halfWindowSamples

    # *** float32 gathers: the same float32 window sums, in the same order, in C (vectorized
    # *** over samples, parallel over traces)
    layout = getTraceLayout(amplitudes)
    if layout is not None:
        gainedAmplitudes = np.empty((numberSamples, numberTraces), dtype=dataType)
        kernels.agc(amplitudes, gainedAmplitudes, numberSamples, numberTraces, layout, halfWindowSamples)
        return gainedAmplitudes

    # *** how many samples SU divides each window's sum by
    windowLengths = np.empty(numberSamples, dtype=dataType)
    for sample in range(halfWindowSamples):
        windowLengths[sample] = halfWindowSamples + sample
    windowLengths[halfWindowSamples:rampOffStart] = 2 * halfWindowSamples
    for row in range(halfWindowSamples):
        windowLengths[rampOffStart + row] = 2 * halfWindowSamples - 1 - row

    gainedAmplitudes = np.empty((numberSamples, numberTraces), dtype=dataType)
    for firstTrace in range(0, numberTraces, TRACES_PER_BLOCK):
        # *** one block of traces, each trace's samples next to each other in memory
        traces = np.asfortranarray(amplitudes[:, firstTrace:firstTrace + TRACES_PER_BLOCK])
        meanSquares = __sumWindows(traces * traces, halfWindowSamples) / windowLengths[:, np.newaxis]

        # *** SU gains the first sample with the sample right after the first half window
        numerators = traces.astype(np.float64)
        numerators[0] = traces[halfWindowSamples]

        # *** SU zeroes samples whose window is all zeros; in the last half window, zero samples
        gainable = meanSquares != 0
        gainable[rampOffStart:] = traces[rampOffStart:] != 0

        # *** the division is in double precision, as in SU, then rounded to the data's precision
        gained = np.divide(
            numerators,
            np.sqrt(meanSquares.astype(np.float64)),
            out=np.zeros(traces.shape),
            where=gainable
        )
        gainedAmplitudes[:, firstTrace:firstTrace + TRACES_PER_BLOCK] = gained
    return gainedAmplitudes
