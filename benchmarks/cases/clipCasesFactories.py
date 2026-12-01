import pyseiskit as pyseiskit

from ..main.getDatasetFilePath import getDatasetFilePath
from .BenchmarkCase import BenchmarkCase
from .getParameterRange import getParameterRange
from .DATASET_FILE_NAMES import DATASET_FILE_NAMES

# sugain takes quantiles from 0 to 1, pyseiskit takes percentiles
# (dividing, not multiplying by 0.01: 94 * 0.01 gives 0.9400000000000001, 94 / 100 gives 0.94)
PERCENTILES_PER_QUANTILE = 100


def getPercentileClipCases() -> list[BenchmarkCase]:
    # pyseiskit takes one percentile over the whole gather, so SU needs panel=1 (whole data set);
    # SU picks the nearest sample while numpy interpolates, so clip values can differ slightly
    cases = []
    for percentile in getParameterRange(90.0, 100.0, 0.5):
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
                pyseiskitWorkflow=lambda props, percentile=percentile: pyseiskit.clip.applyPercentileClip(props.data, percentile),
                suWorkflow=lambda percentile=percentile: f"sugain panel=1 qclip={percentile / PERCENTILES_PER_QUANTILE}",
            )
        )
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
                pyseiskitWorkflow=lambda props, percentile=percentile: pyseiskit.clip.applyPercentileClip(props.data, percentile),
                suWorkflow=lambda percentile=percentile: f"sugain panel=1 qclip={percentile / PERCENTILES_PER_QUANTILE}",
            )
        )
    return cases


def getAbsoluteClipCases() -> list[BenchmarkCase]:
    # both datasets: median magnitude about 3e5, 99th percentile about 4e7
    cases = []
    for clipValue in getParameterRange(1e6, 1e8, 5e6):
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
                pyseiskitWorkflow=lambda props, clipValue=clipValue: pyseiskit.clip.applyAbsoluteClip(props.data, clipValue),
                suWorkflow=lambda clipValue=clipValue: f"sugain clip={clipValue}",
            )
        )
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
                pyseiskitWorkflow=lambda props, clipValue=clipValue: pyseiskit.clip.applyAbsoluteClip(props.data, clipValue),
                suWorkflow=lambda clipValue=clipValue: f"sugain clip={clipValue}",
            )
        )
    return cases


def getAsymmetricClipCases() -> list[BenchmarkCase]:
    # negative side clipped at half the positive limit
    cases = []
    for upperLimit in getParameterRange(1e6, 1e8, 5e6):
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
                pyseiskitWorkflow=lambda props, upperLimit=upperLimit: pyseiskit.clip.applyAsymmetricClip(props.data, -upperLimit / 2, upperLimit),
                suWorkflow=lambda upperLimit=upperLimit: f"sugain pclip={upperLimit} nclip={-upperLimit / 2}",
            )
        )
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
                pyseiskitWorkflow=lambda props, upperLimit=upperLimit: pyseiskit.clip.applyAsymmetricClip(props.data, -upperLimit / 2, upperLimit),
                suWorkflow=lambda upperLimit=upperLimit: f"sugain pclip={upperLimit} nclip={-upperLimit / 2}",
            )
        )
    return cases
