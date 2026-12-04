import pyseiskit as pyseiskit

from ..main.getDatasetFilePath import getDatasetFilePath
from .BenchmarkCase import BenchmarkCase
from .getParameterRange import getParameterRange
from .DATASET_FILE_NAMES import DATASET_FILE_NAMES

# pyseiskit's wagc is half of SU's: sugain wagc=2w gives pyseiskit's wagc=w (checked on shot50.su)
SU_WAGC_PER_PYSEISKIT_WAGC = 2


def getTPOWCases() -> list[BenchmarkCase]:
    cases = []
    for tpow in getParameterRange(-4.0, 4.0, 0.05):
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
                pyseiskitWorkflow=lambda props, tpow=tpow: pyseiskit.gain.applyTimePowerGain(props.data, tpow, props.dt),
                suWorkflow=lambda tpow=tpow: f"sugain tpow={tpow}",
            )
        )
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
                pyseiskitWorkflow=lambda props, tpow=tpow: pyseiskit.gain.applyTimePowerGain(props.data, tpow, props.dt),
                suWorkflow=lambda tpow=tpow: f"sugain tpow={tpow}",
            )
        )
    return cases

def getGPOWCases() -> list[BenchmarkCase]:
    cases = []
    for gpow in getParameterRange(-2.0, 5.0, 0.05):
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
                pyseiskitWorkflow=lambda props, gpow=gpow: pyseiskit.gain.applyAmplitudePowerGain(props.data, gpow),
                suWorkflow=lambda gpow=gpow: f"sugain gpow={gpow}",
            )
        )
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
                pyseiskitWorkflow=lambda props, gpow=gpow: pyseiskit.gain.applyAmplitudePowerGain(props.data, gpow),
                suWorkflow=lambda gpow=gpow: f"sugain gpow={gpow}",
            )
        )
    return cases


def getEPOWCases() -> list[BenchmarkCase]:
    cases = []
    for epow in getParameterRange(-4.0, 4.0, 0.05):
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
                pyseiskitWorkflow=lambda props, epow=epow: pyseiskit.gain.applyExponentialGain(props.data, epow, props.dt),
                suWorkflow=lambda epow=epow: f"sugain epow={epow}",
            )
        )
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
                pyseiskitWorkflow=lambda props, epow=epow: pyseiskit.gain.applyExponentialGain(props.data, epow, props.dt),
                suWorkflow=lambda epow=epow: f"sugain epow={epow}",
            )
        )
    return cases


def getAGCCases() -> list[BenchmarkCase]:
    cases = []
    for wagc in getParameterRange(0.1, 2.0, 0.05):
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
                pyseiskitWorkflow=lambda props, wagc=wagc: pyseiskit.gain.applyAGC(props.data, wagc, props.dt),
                suWorkflow=lambda wagc=wagc: f"sugain agc=1 wagc={wagc * SU_WAGC_PER_PYSEISKIT_WAGC}",
            )
        )
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
                pyseiskitWorkflow=lambda props, wagc=wagc: pyseiskit.gain.applyAGC(props.data, wagc, props.dt),
                suWorkflow=lambda wagc=wagc: f"sugain agc=1 wagc={wagc * SU_WAGC_PER_PYSEISKIT_WAGC}",
            )
        )
    return cases

def getGAGCCases() -> list[BenchmarkCase]:
    cases = []
    for wagc in getParameterRange(0.1, 2.0, 0.05):
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
                pyseiskitWorkflow=lambda props, wagc=wagc: pyseiskit.gain.applyGAGC(props.data, wagc, props.dt),
                suWorkflow=lambda wagc=wagc: f"sugain gagc=1 wagc={wagc * SU_WAGC_PER_PYSEISKIT_WAGC}",
            )
        )
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
                pyseiskitWorkflow=lambda props, wagc=wagc: pyseiskit.gain.applyGAGC(props.data, wagc, props.dt),
                suWorkflow=lambda wagc=wagc: f"sugain gagc=1 wagc={wagc * SU_WAGC_PER_PYSEISKIT_WAGC}",
            )
        )
    return cases
