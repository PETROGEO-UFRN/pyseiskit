import numpy as np
import numpy.typing as np_types
from .contracts import NormalizationStrategyContract
from .constants import SAMPLE_AXIS, ZERO_SCALE, SAFE_SCALE
from ..native import getTraceLayout, normalization as native

@NormalizationStrategyContract
def applyRmsNormalization(gatherAmplitudes: np_types.NDArray) -> np_types.NDArray:
    if getTraceLayout(gatherAmplitudes) is not None:
        # *** float32 gathers: the same mean squares (numpy's summation order), in parallel passes
        scales = np.sqrt(native.computeTraceStatistics(gatherAmplitudes, native.MEAN_SQUARE))
        scales[scales == ZERO_SCALE] = SAFE_SCALE
        return native.applyPerTrace(gatherAmplitudes, scales, native.DIVIDE)

    meanSquaredAmplitudes = np.mean(
        np.square(gatherAmplitudes),
        axis=SAMPLE_AXIS
    )

    scales = np.sqrt(meanSquaredAmplitudes)
    scales[scales == ZERO_SCALE] = SAFE_SCALE

    return gatherAmplitudes / scales
