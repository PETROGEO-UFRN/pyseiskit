import numpy as np
import numpy.typing as np_types

from .contracts.AmplitudePowerGainContract import AmplitudePowerGainContract
from ..math import customMath
from ..native import kernels, isNativeFloatArray, emptyLike

# *** powers SU computes without pow(), exactly: none for 1, sqrt for 0.5, val * |val| for 2
IDENTITY_POWER = 1.0
SQUARE_ROOT_POWER = 0.5
SQUARE_POWER = 2.0
# *** the native kernel's modes (amplitudePower in gain.c)
NATIVE_SQUARE_ROOT = 0
NATIVE_SQUARE = 1
NATIVE_POWER = 2


def __isCloseTo(power: np.floating, target: float) -> bool:
    # SU's CLOSETO(x, y): |x - y| <= FLT_EPSILON * |y|, in the power's precision (float in SU)
    precision = type(power)
    precisionTarget = precision(target)
    return bool(np.abs(power - precisionTarget) <= np.finfo(precision).eps * np.abs(precisionTarget))


@AmplitudePowerGainContract
def applyAmplitudePowerGain(
    gatherAmplitudes: np_types.NDArray,
    power: float
) -> np_types.NDArray:
    """
    Apply an amplitude-power gain (sgn(val) * abs(val)^power) to the data, as SU's
    `sugain gpow=` does: a zero sample becomes 0^power (1.0 for power 0, inf for negative
    powers), and samples too large for the data's precision become inf.

    Parameters
    ----------
    gatherAmplitudes : np_types.NDArray
        Input data array [2D array]
    power : float
        Exponent applied to amplitude.
    """
    dataType = np.result_type(gatherAmplitudes.dtype, np.float32)
    # *** float32 data: like SU, the power is kept in float32 (other data: float64)
    dataPower = dataType.type(power)

    # *** float32 gathers: the same float32 operations in one parallel pass, laid out as the input
    native = isNativeFloatArray(gatherAmplitudes)

    if __isCloseTo(dataPower, IDENTITY_POWER):
        if native:
            copiedAmplitudes = emptyLike(gatherAmplitudes)
            kernels.copy(gatherAmplitudes, copiedAmplitudes)
            return copiedAmplitudes
        return gatherAmplitudes.astype(dataType)

    if native:
        gainedAmplitudes = emptyLike(gatherAmplitudes)
        if __isCloseTo(dataPower, SQUARE_ROOT_POWER):
            kernels.amplitudePower(gatherAmplitudes, gainedAmplitudes, NATIVE_SQUARE_ROOT, 0.5, 0.0)
        elif __isCloseTo(dataPower, SQUARE_POWER):
            kernels.amplitudePower(gatherAmplitudes, gainedAmplitudes, NATIVE_SQUARE, 2.0, 0.0)
        else:
            with np.errstate(divide="ignore"):
                negativeZeroResult = float(dataType.type(np.power(-0.0, float(dataPower))))  # SU: pow(-0.0, power)
            kernels.amplitudePower(gatherAmplitudes, gainedAmplitudes, NATIVE_POWER, float(dataPower), negativeZeroResult)
        return gainedAmplitudes

    # *** SU raises val when val >= 0, and -val otherwise: copysign gives the same signs,
    # *** but for -0.0 samples, fixed below
    magnitudes = np.abs(gatherAmplitudes)
    if __isCloseTo(dataPower, SQUARE_ROOT_POWER):
        # *** a square root rounds to the same value in any precision (sqrt(-0.0) is -0.0)
        gainedAmplitudes = np.copysign(np.sqrt(magnitudes, dtype=dataType), gatherAmplitudes)
        return gainedAmplitudes
    if __isCloseTo(dataPower, SQUARE_POWER):
        squares = magnitudes.astype(dataType)
        squares *= squares
        gainedAmplitudes = np.copysign(squares, gatherAmplitudes)
        negativeZeroResult = dataType.type(0.0)  # SU: -0.0 * -0.0
    else:
        # *** like SU, the magnitudes are raised in double precision, then rounded back;
        # *** 0 ** negative is inf, and too large magnitudes become inf: both on purpose
        bases = magnitudes.astype(dataType, copy=False)
        raised = np.empty_like(bases)
        customMath.pow(bases, raised, float(dataPower))
        gainedAmplitudes = np.copysign(raised, gatherAmplitudes)
        with np.errstate(divide="ignore"):
            negativeZeroResult = dataType.type(np.power(-0.0, float(dataPower)))  # SU: pow(-0.0, power)

    negativeZeros = (gatherAmplitudes == 0) & np.signbit(gatherAmplitudes)
    gainedAmplitudes[negativeZeros] = negativeZeroResult
    return gainedAmplitudes
