from .cases.BenchmarkCase import BenchmarkCase
from .cases.cases import CASES
from .main.runCase import runCase

THREAD_GROUPS = [{2, 4, 6, 8, 10}]  # one group, one hardware thread per performance core (0-11 here, sibling pairs 0+1, 2+3, ...); 12-15 are slower efficiency cores
REPETITIONS = 100

def validateDatasets(cases: list[BenchmarkCase]) -> None:
    # *** fail before any run, not halfway through the list
    for case in cases:
        if not case.datasetFilePath.is_file():
            raise FileNotFoundError(f"dataset not found: {case.datasetFilePath}")


def main() -> None:
    validateDatasets(CASES)
    for case in CASES:
        runCase(case, THREAD_GROUPS, REPETITIONS)


if __name__ == "__main__":
    main()
