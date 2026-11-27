from .cases.BenchmarkCase import BenchmarkCase
from .cases.cases import CASES
from .main.report import appendToReport, createReport
from .main.runCase import runCase
from .main.validateCase import validateCase

# server3 (2 x Xeon Platinum 8570): socket 0 is NUMA node 0, physical cores 0-55, whose second
# hardware threads are 112-167. 14 groups of 4 physical cores of socket 0, run in parallel:
# memory stays on one NUMA node, and no two runs share a physical core. (laptop: [{2, 4, 6, 8, 10}])
CORES_PER_THREAD_GROUP = 4
SOCKET_0_PHYSICAL_CORES = 56
THREAD_GROUPS = []
for firstCore in range(0, SOCKET_0_PHYSICAL_CORES, CORES_PER_THREAD_GROUP):
    THREAD_GROUPS.append(set(range(firstCore, firstCore + CORES_PER_THREAD_GROUP)))
REPETITIONS = 100

def validateDatasets(cases: list[BenchmarkCase]) -> None:
    # *** fail before any run, not halfway through the list
    for case in cases:
        if not case.datasetFilePath.is_file():
            raise FileNotFoundError(f"dataset not found: {case.datasetFilePath}")


def main() -> None:
    validateDatasets(CASES)
    settings = {"threadGroups": THREAD_GROUPS, "repetitions": REPETITIONS}

    # Timing first, then validation. Validation runs pyseiskit in this process, and libraries
    # that start thread pools here would hand them to every process forked for timing.
    timingReport = createReport("timing", settings)
    for case in CASES:
        appendToReport(timingReport, runCase(case, THREAD_GROUPS, REPETITIONS))

    validationReport = createReport("validation", settings)
    for case in CASES:
        appendToReport(validationReport, validateCase(case))


if __name__ == "__main__":
    main()
