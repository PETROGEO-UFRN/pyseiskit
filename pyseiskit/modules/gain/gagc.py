import math

import numpy as np
import numpy.typing as np_types

from .contracts import AutomaticGainContract
from ..math import customMath
from ..native import kernels, getTraceLayout, empty

EPS: float = 3.8090232
# *** SU rounds the window to the nearest sample count: NINT(x) = int(x + 0.5) for x > 0
NEAREST_INTEGER_OFFSET = 0.5
# *** traces gained together: their sums stay in the CPU cache while every distance is added
TRACES_PER_BLOCK = 64

@AutomaticGainContract
def applyGAGC(
    gatherAmplitudes: np_types.NDArray,
    wagc: float,
    intervalTimeSamples: float
) -> np_types.NDArray:
    """
    Calculates Gaussian Automatic Gain Control (GAGC) of a seismic gather, as SU's
    `sugain gagc=1 wagc=2*wagc` does, value for value.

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

    # *** Define the variance/decay of the Gaussian curve based on the window size
    # *** (SU divides in double precision and keeps the result in float)
    decayScalar = dataType.type(EPS / halfWindowSamples)
    decaySquared = decayScalar * decayScalar

    # *** Bell curve weight of each distance from the sample, in SU's precision
    distances = np.arange(halfWindowSamples, dtype=dataType)
    weightExponents = -(decaySquared * distances * distances)
    gaussianWeights = np.empty_like(weightExponents)
    customMath.exp(weightExponents, gaussianWeights)

    # *** float32 gathers: the same float32 products and sums, in the same order, in C
    # *** (vectorized over samples, parallel over traces)
    layout = getTraceLayout(amplitudes)
    gainedAmplitudes = (empty if layout is not None else np.empty)((numberSamples, numberTraces), dtype=dataType)
    if layout is not None:
        kernels.gagc(amplitudes, gainedAmplitudes, numberSamples, numberTraces, layout, halfWindowSamples, gaussianWeights)
        return gainedAmplitudes

    for firstTrace in range(0, numberTraces, TRACES_PER_BLOCK):
        # *** one block of traces, each trace's samples next to each other in memory
        traces = np.asfortranarray(amplitudes[:, firstTrace:firstTrace + TRACES_PER_BLOCK])
        squares = traces * traces
        weightedSquares = np.empty_like(squares)

        # *** Moving energy sum weighted by the Gaussian curve: the sample itself (weight 1),
        # *** then each distance on both sides, the earlier sample first, in SU's order
        weightedEnergy = squares.copy()
        for distance in range(1, halfWindowSamples):
            np.multiply(squares, gaussianWeights[distance], out=weightedSquares)
            weightedEnergy[distance:] += weightedSquares[:-distance]
            weightedEnergy[:-distance] += weightedSquares[distance:]

        # *** Extract Root Weighted Energy and apply gain, in double precision as in SU
        gained = np.divide(
            traces.astype(np.float64),
            np.sqrt(weightedEnergy.astype(np.float64)),
            out=np.zeros(traces.shape),
            where=weightedEnergy != 0
        )
        gainedAmplitudes[:, firstTrace:firstTrace + TRACES_PER_BLOCK] = gained
    return gainedAmplitudes
