import numpy as np
import numpy.typing as np_types
from .contracts import NormalizationStrategyContract
from .constants import SAMPLE_AXIS, ZERO_SCALE, SAFE_SCALE
from ..native import getTraceLayout, normalization as native

@NormalizationStrategyContract
def applyMedianNormalization(gatherAmplitudes: np_types.NDArray) -> np_types.NDArray:
    if getTraceLayout(gatherAmplitudes) is not None:
        # *** float32 gathers: the same medians (a selection per trace), in parallel passes
        scales = native.computeTraceStatistics(gatherAmplitudes, native.MEDIAN_MAGNITUDE)
        scales[scales == ZERO_SCALE] = SAFE_SCALE
        return native.applyPerTrace(gatherAmplitudes, scales, native.DIVIDE)

    scales = np.median(
        np.abs(gatherAmplitudes),
        axis=SAMPLE_AXIS
    )

    scales[scales == ZERO_SCALE] = SAFE_SCALE
    return gatherAmplitudes / scales
