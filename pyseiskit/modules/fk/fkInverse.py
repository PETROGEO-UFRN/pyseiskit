import numpy as np
import numpy.typing as np_types
import scipy.fft
from .constants import FFT_WORKERS
from ..native import kernels

from .contracts.FKInverseContract import FKInverseContract

@FKInverseContract
def applyFKInverse(
    complexFKSpectrum: np_types.NDArray,
    numberSamples: int,
    numberTraces: int
) -> np_types.NDArray:
    """
    Inverse F-K transform to bring a complex F-K spectrum back to a real time-space section.
    """
    paddedSamplesLength = (complexFKSpectrum.shape[0] - 1) * 2

    # Space Inverse FFT
    complexFrequencies = scipy.fft.ifft(complexFKSpectrum, axis=1, workers=FFT_WORKERS)
    
    # *** conjugated in place (the FFT's output is ours), in parallel
    if complexFrequencies.flags.c_contiguous or complexFrequencies.flags.f_contiguous:
        kernels.conjugate(complexFrequencies)
    else:
        np.conjugate(complexFrequencies, out=complexFrequencies)

    # Time Inverse FFT
    # *** overwrite_x: scipy may reuse the conjugated array (same values, one array less)
    paddedAmplitudes = scipy.fft.irfft(complexFrequencies, n=paddedSamplesLength, axis=0, workers=FFT_WORKERS, overwrite_x=True)

    # Crop back to original dimensions
    gatherAmplitudes = paddedAmplitudes[:numberSamples, :numberTraces]

    # Undo spatial frequency centering trick (negate odd spatial traces)
    rows, columns = paddedAmplitudes.shape
    if (
        paddedAmplitudes.flags.c_contiguous
        and paddedAmplitudes.dtype in (np.float32, np.float64)
        and 0 <= numberSamples <= rows
        and 0 <= numberTraces <= columns
    ):
        # *** in place, in parallel: the same sign flips
        kernels.negateOddTraces(paddedAmplitudes, columns, numberSamples, numberTraces)
    else:
        gatherAmplitudes[:, 1::2] = -gatherAmplitudes[:, 1::2]

    return gatherAmplitudes
