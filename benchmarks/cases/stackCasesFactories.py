import pyseiskit as pyseiskit

from ..main.getDatasetFilePath import getDatasetFilePath
from .BenchmarkCase import BenchmarkCase
from .getParameterRange import getParameterRange
from .DATASET_FILE_NAMES import DATASET_FILE_NAMES


def getStackAdjacentTracesCases() -> list[BenchmarkCase]:
    # Both datasets are sorted by shot, so fldr keys are adjacent: sustack key=fldr stacks
    # each shot into one trace (shot50: 1 stack, the line: 394), the same as pyseiskit
    cases = []
    for normalizationPower in getParameterRange(0.0, 2.25, 0.25):
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
                pyseiskitWorkflow=lambda props, normalizationPower=normalizationPower: pyseiskit.stack.stackAdjacentTraces(props.data, props.fieldRecords, normalizationPower)[1],
                suWorkflow=lambda normalizationPower=normalizationPower: f"sustack key=fldr normpow={normalizationPower}",
            )
        )
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
                pyseiskitWorkflow=lambda props, normalizationPower=normalizationPower: pyseiskit.stack.stackAdjacentTraces(props.data, props.fieldRecords, normalizationPower)[1],
                suWorkflow=lambda normalizationPower=normalizationPower: f"sustack key=fldr normpow={normalizationPower}",
            )
        )
    return cases
