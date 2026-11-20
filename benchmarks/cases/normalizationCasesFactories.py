import pyseiskit as pyseiskit

from ..main.getDatasetFilePath import getDatasetFilePath
from .BenchmarkCase import BenchmarkCase
from .DATASET_FILE_NAMES import DATASET_FILE_NAMES



def getMaxNormalizationCases() -> list[BenchmarkCase]:
    # sugain qbal=1 with the default qclip=1.0 divides each trace by its largest magnitude
    cases = []
    cases.append(
        BenchmarkCase(
            datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
            pyseiskitWorkflow=lambda props: pyseiskit.normalizeTraces(props.data, method="max"),
            suWorkflow=lambda: "sugain qbal=1",
        )
    )
    cases.append(
        BenchmarkCase(
            datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
            pyseiskitWorkflow=lambda props: pyseiskit.normalizeTraces(props.data, method="max"),
            suWorkflow=lambda: "sugain qbal=1",
        )
    )
    return cases


def getRMSNormalizationCases() -> list[BenchmarkCase]:
    # sugain pbal=1 divides each trace by its rms value
    cases = []
    cases.append(
        BenchmarkCase(
            datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
            pyseiskitWorkflow=lambda props: pyseiskit.normalizeTraces(props.data, method="rms"),
            suWorkflow=lambda: "sugain pbal=1",
        )
    )
    cases.append(
        BenchmarkCase(
            datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
            pyseiskitWorkflow=lambda props: pyseiskit.normalizeTraces(props.data, method="rms"),
            suWorkflow=lambda: "sugain pbal=1",
        )
    )
    return cases


def getMedianNormalizationCases() -> list[BenchmarkCase]:
    # closest SU: sugain qbal=1 qclip=0.5 divides each trace by its median magnitude too,
    # but then also clips at 1, so the results differ on samples above the median
    cases = []
    cases.append(
        BenchmarkCase(
            datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
            pyseiskitWorkflow=lambda props: pyseiskit.normalizeTraces(props.data, method="med"),
            suWorkflow=lambda: "sugain qbal=1 qclip=0.5",
        )
    )
    cases.append(
        BenchmarkCase(
            datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
            pyseiskitWorkflow=lambda props: pyseiskit.normalizeTraces(props.data, method="med"),
            suWorkflow=lambda: "sugain qbal=1 qclip=0.5",
        )
    )
    return cases


def getBalanceMedianNormalizationCases() -> list[BenchmarkCase]:
    # closest SU: sugain has no median shift; mbal=1 subtracts each trace's mean instead
    cases = []
    cases.append(
        BenchmarkCase(
            datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
            pyseiskitWorkflow=lambda props: pyseiskit.normalizeTraces(props.data, method="balmed"),
            suWorkflow=lambda: "sugain mbal=1",
        )
    )
    cases.append(
        BenchmarkCase(
            datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
            pyseiskitWorkflow=lambda props: pyseiskit.normalizeTraces(props.data, method="balmed"),
            suWorkflow=lambda: "sugain mbal=1",
        )
    )
    return cases
