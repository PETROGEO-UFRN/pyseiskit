import numpy as np
import pyseiskit as pyseiskit

from ..main.getDatasetFilePath import getDatasetFilePath
from .BenchmarkCase import BenchmarkCase
from .getParameterRange import getParameterRange
from .DATASET_FILE_NAMES import DATASET_FILE_NAMES

# Both datasets' offset headers are 0, so the mute runs along the channel (tracf, 1 to 96 in
# every shot): a straight mute line from 0 s at channel 1 to muteEndTime at channel 96
MUTE_CHANNELS = np.array([1.0, 96.0])
TAPER_SAMPLES = 20
DATASETS = (DATASET_FILE_NAMES.SHOT_50, DATASET_FILE_NAMES.TAC_204RL239)


def getMuteAboveCases() -> list[BenchmarkCase]:
    cases = []
    for muteEndTime in getParameterRange(0.4, 4.4, 0.4):
        for datasetFileName in DATASETS:
            cases.append(
                BenchmarkCase(
                    datasetFilePath=getDatasetFilePath(datasetFileName),
                    pyseiskitWorkflow=lambda props, muteEndTime=muteEndTime: pyseiskit.mute.applyMute(
                        props.data, props.channels, MUTE_CHANNELS, np.array([0.0, muteEndTime]), props.dt, TAPER_SAMPLES
                    ),
                    suWorkflow=lambda muteEndTime=muteEndTime: f"sumute key=tracf xmute=1,96 tmute=0,{muteEndTime} ntaper={TAPER_SAMPLES}",
                )
            )
    return cases


def getMuteBelowCases() -> list[BenchmarkCase]:
    cases = []
    for muteEndTime in getParameterRange(0.4, 4.4, 0.4):
        for datasetFileName in DATASETS:
            cases.append(
                BenchmarkCase(
                    datasetFilePath=getDatasetFilePath(datasetFileName),
                    pyseiskitWorkflow=lambda props, muteEndTime=muteEndTime: pyseiskit.mute.applyMute(
                        props.data, props.channels, MUTE_CHANNELS, np.array([0.0, muteEndTime]), props.dt, TAPER_SAMPLES, True
                    ),
                    suWorkflow=lambda muteEndTime=muteEndTime: f"sumute key=tracf xmute=1,96 tmute=0,{muteEndTime} ntaper={TAPER_SAMPLES} mode=1",
                )
            )
    return cases
