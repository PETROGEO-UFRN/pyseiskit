import sys
from dataclasses import dataclass
from typing import Callable

import numpy as np
import segyio

from ..consts.SCALE_CONVERSION import MICROSECONDS_TO_SECONDS
from ..perf.PerformanceTelemetry import PerformanceTelemetry

@dataclass(frozen=True)
class DatasetProps:
    # what a workflow can take from the dataset; only what the current functions need
    data: np.ndarray          # samples x traces
    dt: float                 # sample interval, seconds
    fieldRecords: np.ndarray  # fldr (shot number) of each trace, the key to stack shots on
    channels: np.ndarray      # channel (tracf) of each trace

def readDatasetProps(datasetPath: str) -> DatasetProps:
    # SU files are in this machine's byte order; segyio.tools.dt() fails on SU, so the
    # sample interval comes from the first trace header (microseconds)
    with segyio.su.open(datasetPath, ignore_geometry=True, endian=sys.byteorder) as suFile:
        firstTraceInterval = suFile.attributes(segyio.TraceField.TRACE_SAMPLE_INTERVAL)[0]
        dtMicroseconds = int(firstTraceInterval[0])
        fieldRecords = suFile.attributes(segyio.TraceField.FieldRecord)[:]
        channels = suFile.attributes(segyio.TraceField.TraceNumber)[:]
        return DatasetProps(suFile.trace.raw[:].T, dtMicroseconds * MICROSECONDS_TO_SECONDS, fieldRecords, channels)

def runPyseiskitEngine(
    workflow: Callable[[DatasetProps], object],
    telemetry: PerformanceTelemetry,
    datasetPath: str,
):
    # pyseiskit works on arrays: only the workflow is measured, no file reading or writing
    props = readDatasetProps(datasetPath)
    telemetry.start()
    workflowOutput = workflow(props)
    telemetry.stop()
    return workflowOutput
