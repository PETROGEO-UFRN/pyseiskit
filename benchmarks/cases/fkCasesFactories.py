import numpy as np
import pyseiskit as pyseiskit

from ..engines.pyseiskitEngine import DatasetProps
from ..main.getDatasetFilePath import getDatasetFilePath
from .BenchmarkCase import BenchmarkCase
from .getParameterRange import getParameterRange
from .DATASET_FILE_NAMES import DATASET_FILE_NAMES

# trace spacing of the Tacutu line, as the fk demo uses it
TRACE_INTERVAL_METERS = 50.0
# inner dip-filter slopes, as a fraction of the outer ones (0.0005 / 0.0008 in the fk demo)
INNER_SLOPE_RATIO = 0.625
# outer slopes step by 0.0001, so inner ones by 0.0000625: 8 decimals keep them exact, without float drift
INNER_SLOPE_DECIMALS = 8
# the fk demo's rectangle and taper, in cycles/m and Hz
MUTE_MIN_WAVENUMBER = -0.01
MUTE_MAX_WAVENUMBER = -0.005
MUTE_MIN_FREQUENCY = 20.0
MUTE_MAX_FREQUENCY = 30.0
TAPER_WAVENUMBER_NODES = [-0.01, -0.008, -0.005]
TAPER_FREQUENCY_NODES = [19.99, 20.0, 25.0, 30.0]
TAPER_FREQUENCY_AMPLITUDES = [1.0, 0.0, 0.5, 1.0]

# SU has no standalone f-k inverse and no rectangular f-k mute. sudipfilt runs the same three
# steps (f-k spectrum, multiply, back to t-x), so it is the closest SU work for those cases:
# with the default slopes=0 amps=1 it passes everything, so it is just the round trip.
SU_FK_ROUND_TRIP = f"sudipfilt dx={TRACE_INTERVAL_METERS}"


def __applyFKInverse(props: DatasetProps) -> np.ndarray:
    # the spectrum is part of the case: the inverse needs one, and SU can't start from it
    numberSamples, numberTraces = props.data.shape
    _, _, complexFKSpectrum = pyseiskit.fk.computeFKSpectrum(props.data, props.dt, TRACE_INTERVAL_METERS)
    return pyseiskit.fk.applyFKInverse(complexFKSpectrum, numberSamples, numberTraces)


def __applyFKDipFilter(props: DatasetProps, outerSlope: float) -> np.ndarray:
    # the same three steps sudipfilt does: f-k spectrum, slope filter, back to t-x
    numberSamples, numberTraces = props.data.shape
    wavenumbers, frequencies, complexFKSpectrum = pyseiskit.fk.computeFKSpectrum(props.data, props.dt, TRACE_INTERVAL_METERS)
    innerSlope = round(outerSlope * INNER_SLOPE_RATIO, INNER_SLOPE_DECIMALS)
    filteredFKSpectrum = pyseiskit.fk.applyFKDipFilter(
        complexFKSpectrum,
        wavenumbers,
        frequencies,
        dipSlopes=[-outerSlope, -innerSlope, 0.0, innerSlope, outerSlope],
        amplitudes=[0.0, 1.0, 1.0, 1.0, 0.0],
    )
    return pyseiskit.fk.applyFKInverse(filteredFKSpectrum, numberSamples, numberTraces)


def __getSUDipFilter(outerSlope: float) -> str:
    innerSlope = round(outerSlope * INNER_SLOPE_RATIO, INNER_SLOPE_DECIMALS)
    return (
        f"sudipfilt dx={TRACE_INTERVAL_METERS} "
        f"slopes={-outerSlope},{-innerSlope},0,{innerSlope},{outerSlope} amps=0,1,1,1,0"
    )


def __applyFKMute(props: DatasetProps, amplitudeMultiplier: float) -> np.ndarray:
    numberSamples, numberTraces = props.data.shape
    wavenumbers, frequencies, complexFKSpectrum = pyseiskit.fk.computeFKSpectrum(props.data, props.dt, TRACE_INTERVAL_METERS)
    mutedFKSpectrum = pyseiskit.fk.applyFKMute(
        complexFKSpectrum,
        wavenumbers,
        frequencies,
        MUTE_MIN_WAVENUMBER,
        MUTE_MAX_WAVENUMBER,
        MUTE_MIN_FREQUENCY,
        MUTE_MAX_FREQUENCY,
        amplitudeMultiplier=amplitudeMultiplier,
    )
    return pyseiskit.fk.applyFKInverse(mutedFKSpectrum, numberSamples, numberTraces)


def __applyFKTaperedMute(props: DatasetProps, middleWavenumberAmplitude: float) -> np.ndarray:
    numberSamples, numberTraces = props.data.shape
    wavenumbers, frequencies, complexFKSpectrum = pyseiskit.fk.computeFKSpectrum(props.data, props.dt, TRACE_INTERVAL_METERS)
    taperedFKSpectrum = pyseiskit.fk.applyFKTaperedMute(
        complexFKSpectrum,
        wavenumbers,
        frequencies,
        TAPER_WAVENUMBER_NODES,
        TAPER_FREQUENCY_NODES,
        [0.0, middleWavenumberAmplitude, 1.0],
        TAPER_FREQUENCY_AMPLITUDES,
    )
    return pyseiskit.fk.applyFKInverse(taperedFKSpectrum, numberSamples, numberTraces)


def getFKSpectrumCases() -> list[BenchmarkCase]:
    # suspecfk returns amplitudes, pyseiskit the complex spectrum: the same two FFTs either way
    cases = []
    cases.append(
        BenchmarkCase(
            datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
            pyseiskitWorkflow=lambda props: pyseiskit.fk.computeFKSpectrum(props.data, props.dt, TRACE_INTERVAL_METERS)[2],
            suWorkflow=lambda: f"suspecfk dx={TRACE_INTERVAL_METERS}",
        )
    )
    cases.append(
        BenchmarkCase(
            datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
            pyseiskitWorkflow=lambda props: pyseiskit.fk.computeFKSpectrum(props.data, props.dt, TRACE_INTERVAL_METERS)[2],
            suWorkflow=lambda: f"suspecfk dx={TRACE_INTERVAL_METERS}",
        )
    )
    return cases


def getFKInverseCases() -> list[BenchmarkCase]:
    # round trip: f-k spectrum, then back to t-x
    cases = []
    cases.append(
        BenchmarkCase(
            datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
            pyseiskitWorkflow=lambda props: __applyFKInverse(props),
            suWorkflow=lambda: SU_FK_ROUND_TRIP,
        )
    )
    cases.append(
        BenchmarkCase(
            datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
            pyseiskitWorkflow=lambda props: __applyFKInverse(props),
            suWorkflow=lambda: SU_FK_ROUND_TRIP,
        )
    )
    return cases


def getFKDipFilterCases() -> list[BenchmarkCase]:
    # slopes in s/m (delta t / delta x) in both, 0.0008 is the fk demo's outer slope
    cases = []
    for outerSlope in getParameterRange(0.0002, 0.002, 0.0001):
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
                pyseiskitWorkflow=lambda props, outerSlope=outerSlope: __applyFKDipFilter(props, outerSlope),
                suWorkflow=lambda outerSlope=outerSlope: __getSUDipFilter(outerSlope),
            )
        )
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
                pyseiskitWorkflow=lambda props, outerSlope=outerSlope: __applyFKDipFilter(props, outerSlope),
                suWorkflow=lambda outerSlope=outerSlope: __getSUDipFilter(outerSlope),
            )
        )
    return cases


def getFKMuteCases() -> list[BenchmarkCase]:
    # the fk demo's rectangle, from a full mute (0) to no mute (1); SU: the round trip
    cases = []
    for amplitudeMultiplier in getParameterRange(0.0, 1.0, 0.05):
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
                pyseiskitWorkflow=lambda props, amplitudeMultiplier=amplitudeMultiplier: __applyFKMute(props, amplitudeMultiplier),
                suWorkflow=lambda: SU_FK_ROUND_TRIP,
            )
        )
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
                pyseiskitWorkflow=lambda props, amplitudeMultiplier=amplitudeMultiplier: __applyFKMute(props, amplitudeMultiplier),
                suWorkflow=lambda: SU_FK_ROUND_TRIP,
            )
        )
    return cases


def getFKTaperedMuteCases() -> list[BenchmarkCase]:
    # the fk demo's taper, sweeping its middle wavenumber amplitude (0.6 in the demo); SU: the round trip
    cases = []
    for middleWavenumberAmplitude in getParameterRange(0.0, 1.0, 0.05):
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
                pyseiskitWorkflow=lambda props, middleWavenumberAmplitude=middleWavenumberAmplitude: __applyFKTaperedMute(props, middleWavenumberAmplitude),
                suWorkflow=lambda: SU_FK_ROUND_TRIP,
            )
        )
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
                pyseiskitWorkflow=lambda props, middleWavenumberAmplitude=middleWavenumberAmplitude: __applyFKTaperedMute(props, middleWavenumberAmplitude),
                suWorkflow=lambda: SU_FK_ROUND_TRIP,
            )
        )
    return cases
