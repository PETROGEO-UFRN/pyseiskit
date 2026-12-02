import numpy.typing as np_types
from typing import Protocol, Tuple

class StackAdjacentTracesProtocol(Protocol):
    def __call__(
        self,
        gatherAmplitudes: np_types.NDArray,
        traceKeys: np_types.NDArray,
        normalizationPower: float = 1.0
    ) -> Tuple[np_types.NDArray, np_types.NDArray]:
        """
        Stacking functions must exactly match these parameter names, order, and types.
        """
        ...

def StackAdjacentTracesContract(callback: StackAdjacentTracesProtocol) -> StackAdjacentTracesProtocol:
    return callback
