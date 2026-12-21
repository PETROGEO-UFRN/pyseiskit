import numpy as np
import numpy.typing as np_types
import scipy.fft
from typing import Tuple
from .constants import FFT_WORKERS
from ..native import kernels, getTraceLayout

from .contracts.FKSpectrumContract import FKSpectrumContract

def __conjugateInPlace(values: np_types.NDArray) -> None:
    if values.flags.c_contiguous or values.flags.f_contiguous:
        kernels.conjugate(values)  # parallel
    else:
        np.conjugate(values, out=values)


@FKSpectrumContract
def computeFKSpectrum(
    gatherAmplitudes: np_types.NDArray,
    intervalTimeSamples: float,
    intervalSpaceSamples: float = 1.0
) -> Tuple[np_types.NDArray, np_types.NDArray, np_types.NDArray]:
    numberSamples, numberTraces = gatherAmplitudes.shape

    # Match required padding precisely
    paddedSamplesLength = scipy.fft.next_fast_len(numberSamples, real=True)
    paddedTracesLength = scipy.fft.next_fast_len(numberTraces, real=False)

    # *** the padded traces are laid out one after another (order 'F'): the time FFT reads
    # *** each one contiguously (the FFTs give the same values for any layout)
    layout = getTraceLayout(gatherAmplitudes)
    if layout is not None:
        # *** float32 gathers: the centering and the padding below in one parallel pass
        paddedAmplitudes = np.empty((paddedSamplesLength, paddedTracesLength), dtype=np.float32, order="F")
        kernels.fkPad(gatherAmplitudes, paddedAmplitudes, numberSamples, numberTraces, layout, paddedSamplesLength, paddedTracesLength)
    else:
        # Apply spatial frequency centering trick (negate odd spatial traces) on original data
        centeredAmplitudes = np.copy(gatherAmplitudes)
        centeredAmplitudes[:, 1::2] = -centeredAmplitudes[:, 1::2]

        # Pad to fast FFT lengths
        paddedAmplitudes = np.zeros((paddedSamplesLength, paddedTracesLength), dtype=np.float32, order="F")
        paddedAmplitudes[:numberSamples, :numberTraces] = centeredAmplitudes

    # Frequencies and Wavenumbers matching padded lengths
    frequencies = scipy.fft.rfftfreq(paddedSamplesLength, intervalTimeSamples)
    wavenumbers = scipy.fft.fftfreq(paddedTracesLength, d=intervalSpaceSamples)
    wavenumbers = scipy.fft.fftshift(wavenumbers)

    # Time FFT
    timeFrequencySpectrum = scipy.fft.rfft(paddedAmplitudes, axis=0, workers=FFT_WORKERS)
    # *** conjugated in place: the FFT's output is ours
    __conjugateInPlace(timeFrequencySpectrum)

    # Space FFT
    # *** overwrite_x: scipy may reuse the conjugated spectrum (same values, one array less)
    complexFKSpectrum = scipy.fft.fft(
        timeFrequencySpectrum,
        axis=1,
        workers=FFT_WORKERS,
        overwrite_x=True
    )

    return wavenumbers, frequencies, complexFKSpectrum
