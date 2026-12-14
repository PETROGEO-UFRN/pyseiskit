import numpy.typing as np_types
from typing import Protocol

class MuteProtocol(Protocol):
    def __call__(
        self,
        gatherAmplitudes: np_types.NDArray,
        traceKeys: np_types.NDArray,
        muteKeys: np_types.NDArray,
        muteTimes: np_types.NDArray,
        intervalTimeSamples: float,
        taperSamples: int = 0,
        muteBelow: bool = False,
        firstSampleTime: float = 0.0
    ) -> np_types.NDArray:
        """
        Mute functions must exactly match these parameter names, order, and types.
        """
        ...

def MuteContract(callback: MuteProtocol) -> MuteProtocol:
    """
    Decorator that forces type checkers to verify the function matches MuteProtocol.
    """
    return callback
