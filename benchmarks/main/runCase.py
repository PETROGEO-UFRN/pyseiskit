import os

import numpy as np

from ..consts.SCALE_CONVERSION import BYTES_TO_MEBIBYTES, SECONDS_TO_MILLISECONDS
from ..engines.CPUEngine import ThreadGroupType, runCaseOnThreadGroups
from ..engines.pyseiskitEngine import runPyseiskitEngine
from ..engines.SUEngine import runSUEngine
from ..perf.PerformanceTelemetry import PerformanceTelemetry
from ..cases.BenchmarkCase import BenchmarkCase
from .report import getCaseProperties

def __printSummary(name: str, telemetry: PerformanceTelemetry) -> None:
    records = telemetry.records
    wallMilliseconds = np.median(records["wallSeconds"]) * SECONDS_TO_MILLISECONDS
    cpuMilliseconds = np.median(records["cpuSeconds"]) * SECONDS_TO_MILLISECONDS
    peakMemoryIncreaseMebibytes = np.max(records["peakMemoryIncreaseBytes"]) * BYTES_TO_MEBIBYTES
    print(
        f"  {name}: {len(records)} runs, median wall {wallMilliseconds:.2f} ms, "
        f"median CPU {cpuMilliseconds:.2f} ms, peak memory increase {peakMemoryIncreaseMebibytes:.1f} MiB"
    )


def __recordTelemetry(telemetry: PerformanceTelemetry) -> dict:
    # one list per measurement, one value per run, in the order runs ended
    records = telemetry.records
    columns = {}
    for field in records.dtype.names or ():  # always set: the table is a structured array
        columns[field] = records[field]
    return columns


def runCase(case: BenchmarkCase, threadGroups: list[ThreadGroupType], repetitions: int) -> dict:
    # Times both engines and returns the raw record of the case. An engine that fails is
    # recorded with its error, and the benchmark goes on with the next one.
    suPipe = case.suWorkflow()
    datasetFilePath = str(case.datasetFilePath)
    record = getCaseProperties(case)
    print(f"{suPipe} on {case.datasetFilePath.name}")

    # SU's output goes to /dev/null: a written file's cache would count as SU's memory
    suTelemetry = PerformanceTelemetry(repetitions)
    try:
        runCaseOnThreadGroups(
            threadGroups,
            repetitions,
            lambda: runSUEngine(suPipe, suTelemetry, datasetFilePath, os.devnull)
        )
        __printSummary("SU", suTelemetry)
    except Exception as error:
        record["suError"] = repr(error)
        print(f"  SU failed: {error!r}")
    record["su"] = __recordTelemetry(suTelemetry)

    pyseiskitTelemetry = PerformanceTelemetry(repetitions)
    try:
        runCaseOnThreadGroups(
            threadGroups,
            repetitions,
            lambda: runPyseiskitEngine(case.pyseiskitWorkflow, pyseiskitTelemetry, datasetFilePath)
        )
        __printSummary("pyseiskit", pyseiskitTelemetry)
    except Exception as error:
        record["pyseiskitError"] = repr(error)
        print(f"  pyseiskit failed: {error!r}")
    record["pyseiskit"] = __recordTelemetry(pyseiskitTelemetry)
    return record
