import numpy as np
import numpy.typing as np_types
from typing import Tuple

from .contracts import StackAdjacentTracesContract
from ..native import kernels, getTraceLayout

TRACE_AXIS = 1

@StackAdjacentTracesContract
def stackAdjacentTraces(
    gatherAmplitudes: np_types.NDArray,
    traceKeys: np_types.NDArray,
    normalizationPower: float = 1.0
) -> Tuple[np_types.NDArray, np_types.NDArray]:
    """
    Stacks (sums) adjacent traces that have the same key, as SU's `sustack` does.

    \nOnly neighbouring traces are stacked together: sort the traces by their key first
    (e.g. `np.argsort(traceKeys, kind='stable')`) to stack every trace of a key into one.

    \nEach sample of a stack is divided by the number of non-zero values stacked at that
    sample, raised to normalizationPower (`sustack normpow=`). Samples where every
    stacked value is zero stay zero.

    \nTraces are added one after another, in their order, as `sustack` does: float sums
    depend on their order, so float32 stacks match `sustack`'s bit for bit.

    Parameters
    ----------
    gatherAmplitudes : np_types.NDArray
        Traces to stack [2D: samples x traces].
    traceKeys : np_types.NDArray
        Key of each trace (e.g. its CDP number) [1D: traces].
    normalizationPower : float
        Power of the count of non-zero values each sample is divided by: 1.0 averages
        them, 0.5 divides by the square root of the count, 0.0 keeps the plain sum.

    Returns
    -------
    Tuple[np_types.NDArray, np_types.NDArray]
        Key of each stack [1D: stacks], and the stacks [2D: samples x stacks].
    """
    traceKeys = np.asarray(traceKeys)
    if gatherAmplitudes.ndim != 2:
        raise ValueError("gatherAmplitudes must be a 2D array of shape (samples, traces).")
    numberSamples, numberTraces = gatherAmplitudes.shape
    if traceKeys.shape != (numberTraces,):
        raise ValueError("traceKeys must hold one key per trace.")
    if numberTraces == 0:
        raise ValueError("there are no traces to stack.")

    # *** float32 data stays float32 (integer data becomes float), as SU sums in float32
    stackType = np.result_type(gatherAmplitudes.dtype, np.float32)
    traces = gatherAmplitudes.astype(stackType, copy=False).T  # one row per trace

    # *** each stack runs from the first trace of a key to the trace before the next key
    stackStarts = np.concatenate(([0], np.flatnonzero(traceKeys[1:] != traceKeys[:-1]) + 1))
    stackEnds = np.append(stackStarts[1:], numberTraces)

    layout = getTraceLayout(gatherAmplitudes)
    if layout is not None:
        # *** float32 gathers: the same sums, counts and divisions, in one parallel pass
        stackBoundaries = np.append(stackStarts, numberTraces).astype(np.int64)
        divisors = None
        if normalizationPower != 0.0:
            # *** the divisor of each possible count, by the same np.power call (a table, not
            # *** one power per sample)
            possibleCounts = np.arange(int(np.max(np.diff(stackBoundaries))) + 1, dtype=np.int64)
            divisors = np.power(possibleCounts, normalizationPower, out=np.ones(possibleCounts.shape), where=possibleCounts > 0)
        stacks = np.empty((numberSamples, len(stackStarts)), dtype=np.float32, order="F")
        kernels.stack(gatherAmplitudes, numberSamples, numberTraces, layout, stackBoundaries, stacks, divisors)
        return traceKeys[stackStarts], stacks

    stackedAmplitudes = np.empty((len(stackStarts), numberSamples), dtype=stackType)
    nonZeroCounts = np.zeros((len(stackStarts), numberSamples), dtype=np.int64)
    for stackIndex in range(len(stackStarts)):
        firstTrace = stackStarts[stackIndex]
        endTrace = stackEnds[stackIndex]
        stack = traces[firstTrace].copy()
        for traceIndex in range(firstTrace + 1, endTrace):
            stack += traces[traceIndex]
        stackedAmplitudes[stackIndex] = stack
        if normalizationPower != 0.0:
            nonZeroCounts[stackIndex] = np.count_nonzero(traces[firstTrace:endTrace], axis=0)

    if normalizationPower != 0.0:
        # *** like SU: the divisor is computed in double precision, and all-zero samples stay zero
        divisors = np.power(nonZeroCounts, normalizationPower, out=np.ones(nonZeroCounts.shape), where=nonZeroCounts > 0)
        stackedAmplitudes = (stackedAmplitudes / divisors).astype(stackType)

    return traceKeys[stackStarts], stackedAmplitudes.T
