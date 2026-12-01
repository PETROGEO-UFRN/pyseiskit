import numpy as np
import pyseiskit as pyseiskit

from ..engines.pyseiskitEngine import DatasetProps
from ..main.getDatasetFilePath import getDatasetFilePath
from .BenchmarkCase import BenchmarkCase
from .getParameterRange import getParameterRange
from .DATASET_FILE_NAMES import DATASET_FILE_NAMES

# Wiggle plots are drawn one gather at a time, so these cases use the shot only.
# Traces sit one unit apart (trace index), so a wiggle of `overlap` reaches that many traces:
# the same as SU's xcur ("wiggle excursion in traces"). supswigb rasterizes the plot to
# PostScript instead of returning coordinates: it is the closest SU work, not the same result.


def __getTracePositions(props: DatasetProps) -> np.ndarray:
    return np.arange(props.data.shape[1], dtype=float)


def __getTimeSampleInstants(props: DatasetProps) -> np.ndarray:
    return np.arange(props.data.shape[0]) * props.dt


def __getWiggleLines(props: DatasetProps, overlap: float) -> object:
    tracePositions = __getTracePositions(props)
    rescaledData = pyseiskit.sourceData.rescaleDataForWiggle(props.data, tracePositions, overlap)
    return pyseiskit.sourceData.wiggleLinesDataFactory(rescaledData, tracePositions, __getTimeSampleInstants(props))


def __getWigglePatches(props: DatasetProps, overlap: float) -> object:
    tracePositions = __getTracePositions(props)
    rescaledData = pyseiskit.sourceData.rescaleDataForWiggle(props.data, tracePositions, overlap)
    return pyseiskit.sourceData.wigglePatchesDataFactory(rescaledData, tracePositions, __getTimeSampleInstants(props), fillMode="positive")


def getRescaleDataForWiggleCases() -> list[BenchmarkCase]:
    # dividing by the largest magnitude of the whole gather, then multiplying by the overlap:
    # sugain panel=1 qbal=1 scale= gives the same result
    cases = []
    for overlap in getParameterRange(0.5, 3.0, 0.25):
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
                pyseiskitWorkflow=lambda props, overlap=overlap: pyseiskit.sourceData.rescaleDataForWiggle(props.data, __getTracePositions(props), overlap),
                suWorkflow=lambda overlap=overlap: f"sugain panel=1 qbal=1 scale={overlap}",
            )
        )
    return cases


def getWiggleLinesDataCases() -> list[BenchmarkCase]:
    # rescale + line coordinates; SU: wiggle lines only, no fill
    cases = []
    for overlap in getParameterRange(0.5, 3.0, 0.25):
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
                pyseiskitWorkflow=lambda props, overlap=overlap: __getWiggleLines(props, overlap),
                suWorkflow=lambda overlap=overlap: f"supswigb va=0 xcur={overlap}",
            )
        )
    return cases


def getWigglePatchesDataCases() -> list[BenchmarkCase]:
    # rescale + filled positive lobes; SU: variable area only, no wiggle line
    cases = []
    for overlap in getParameterRange(0.5, 3.0, 0.25):
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
                pyseiskitWorkflow=lambda props, overlap=overlap: __getWigglePatches(props, overlap),
                suWorkflow=lambda overlap=overlap: f"supswigb wt=0 xcur={overlap}",
            )
        )
    return cases
