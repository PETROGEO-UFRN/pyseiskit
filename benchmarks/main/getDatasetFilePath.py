import os
from pathlib import Path

# the repository's data folder, shared with the demos (PYSEISKIT_BENCHMARK_DATA overrides it)
DATASETS_DIRECTORY: Path = Path(os.environ.get("PYSEISKIT_BENCHMARK_DATA") or Path(__file__).resolve().parent.parent.parent / "data")

def getDatasetFilePath(filePath: str) -> Path:
	datasetFilePath = DATASETS_DIRECTORY / filePath

	return datasetFilePath
