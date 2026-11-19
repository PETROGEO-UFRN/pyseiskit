from pathlib import Path

# the repository's data folder, shared with the demos
DATASETS_DIRECTORY: Path = Path(__file__).resolve().parent.parent.parent / "data"

def getDatasetFilePath(filePath: str) -> Path:
	datasetFilePath = DATASETS_DIRECTORY / filePath

	return datasetFilePath
