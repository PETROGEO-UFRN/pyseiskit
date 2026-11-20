from pathlib import Path
from typing import Callable
from pydantic.dataclasses import dataclass

from ..engines.pyseiskitEngine import DatasetProps
import numpy as np


@dataclass(frozen=True)
class BenchmarkCase:
    datasetFilePath: Path
    pyseiskitWorkflow: Callable[[DatasetProps], np.ndarray]
    suWorkflow: Callable[[], str] 
