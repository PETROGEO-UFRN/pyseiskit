import numpy as np
import numpy.typing as np_types
from .contracts import NormalizationStrategyContract
from .constants import SAMPLE_AXIS
from ..native import getTraceLayout, normalization as native

@NormalizationStrategyContract
def applyBalanceMedianNormalization(gatherAmplitudes: np_types.NDArray) -> np_types.NDArray:
    if getTraceLayout(gatherAmplitudes) is not None:
        # *** float32 gathers: the same medians (a selection per trace), in parallel passes
        shifts = native.computeTraceStatistics(gatherAmplitudes, native.MEDIAN)
        return native.applyPerTrace(gatherAmplitudes, shifts, native.SUBTRACT)

    shifts = np.median(
        gatherAmplitudes,
        axis=SAMPLE_AXIS
    )

    return gatherAmplitudes - shifts
