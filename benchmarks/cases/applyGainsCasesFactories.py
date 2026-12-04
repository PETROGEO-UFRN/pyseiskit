import pyseiskit as pyseiskit
from pyseiskit import GainsDictType

from ..main.getDatasetFilePath import getDatasetFilePath
from .BenchmarkCase import BenchmarkCase
from .getParameterRange import getParameterRange
from .DATASET_FILE_NAMES import DATASET_FILE_NAMES

# applyGains runs several gains in one call, in the dictionary's order. One sugain call does
# the same in a fixed order (tpow, gpow, agc, clip), so the dictionary follows that order.
AMPLITUDE_POWER = 0.5
# magnitudes after tpow and gpow=0.5 are around 1e3 to 1e5 on both datasets
CLIP_VALUE = 3e3


def getApplyGainsCases() -> list[BenchmarkCase]:
    # time power, then amplitude power, then absolute clip, sweeping the time power
    cases = []
    for tpow in getParameterRange(0.1, 4.0, 0.1):
        gains: GainsDictType = {"TIME_POWER_GAIN": tpow, "AMPLITUDE_POWER_GAIN": AMPLITUDE_POWER, "ABSOLUTE_CLIPPING": CLIP_VALUE}
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.SHOT_50),
                pyseiskitWorkflow=lambda props, gains=gains: pyseiskit.applyGains(props.data, gains, props.dt),
                suWorkflow=lambda tpow=tpow: f"sugain tpow={tpow} gpow={AMPLITUDE_POWER} clip={CLIP_VALUE}",
            )
        )
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.TAC_204RL239),
                pyseiskitWorkflow=lambda props, gains=gains: pyseiskit.applyGains(props.data, gains, props.dt),
                suWorkflow=lambda tpow=tpow: f"sugain tpow={tpow} gpow={AMPLITUDE_POWER} clip={CLIP_VALUE}",
            )
        )
    return cases
