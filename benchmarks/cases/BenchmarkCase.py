from pathlib import Path
from typing import Callable
from pydantic.dataclasses import dataclass

from ..engines.pyseiskitEngine import DatasetProps


@dataclass(frozen=True)
class BenchmarkCase:
    datasetFilePath: Path
    # any result: the engine discards it (sourceData returns plot coordinates, not an array)
    pyseiskitWorkflow: Callable[[DatasetProps], object]
    suWorkflow: Callable[[], str] 
