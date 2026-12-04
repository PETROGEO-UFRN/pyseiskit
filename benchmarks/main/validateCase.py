import subprocess
import tempfile

import numpy as np

from ..cases.BenchmarkCase import BenchmarkCase
from ..engines.pyseiskitEngine import readDatasetProps
from .report import getCaseProperties

# SU's output goes to a temporary file of its own (in TMPDIR), read with segyio and deleted
# right after: no shared path, so validations can run in parallel
SU_OUTPUT_FILE_SUFFIX = ".su"


def __runSU(case: BenchmarkCase) -> np.ndarray:
    with open(case.datasetFilePath, "rb") as inputFile, tempfile.NamedTemporaryFile(suffix=SU_OUTPUT_FILE_SUFFIX) as outputFile:
        subprocess.run(case.suWorkflow(), shell=True, stdin=inputFile, stdout=outputFile, stderr=subprocess.PIPE, check=True)
        return readDatasetProps(outputFile.name).data


def validateCase(case: BenchmarkCase) -> dict:
    # Runs SU and pyseiskit once, untimed, and compares their amplitudes. Nothing raises:
    # failures and mismatches are recorded, so the next case still runs.
    record = getCaseProperties(case)
    try:
        suAmplitudes = __runSU(case)
    except subprocess.CalledProcessError as error:
        record["suError"] = error.stderr.decode(errors="replace").strip()
        return record
    except Exception as error:  # an output that isn't SU data, e.g. supswigb's PostScript plot
        record["comparable"] = False
        record["reason"] = f"SU output is not SU data: {error}"
        return record
    try:
        pyseiskitOutput = case.pyseiskitWorkflow(readDatasetProps(str(case.datasetFilePath)))
    except Exception as error:
        record["pyseiskitError"] = repr(error)
        return record

    record["suShape"] = list(suAmplitudes.shape)
    if not isinstance(pyseiskitOutput, np.ndarray) or np.iscomplexobj(pyseiskitOutput) or pyseiskitOutput.shape != suAmplitudes.shape:
        record["comparable"] = False
        record["reason"] = "pyseiskit output is not an amplitude array of SU's shape"  # e.g. a complex f-k spectrum
        return record

    differences = np.abs(pyseiskitOutput.astype(np.float64) - suAmplitudes.astype(np.float64))
    largestSUAmplitude = float(np.max(np.abs(suAmplitudes)))
    record["comparable"] = True
    record["identical"] = bool(np.array_equal(pyseiskitOutput, suAmplitudes, equal_nan=True))
    record["differentSamples"] = int(np.count_nonzero(differences > 0))
    record["maxAbsoluteDifference"] = float(np.nanmax(differences))
    # largest difference relative to SU's largest amplitude
    record["maxScaledDifference"] = float(np.nanmax(differences)) / largestSUAmplitude if largestSUAmplitude else None
    record["nanSamples"] = {"su": int(np.count_nonzero(np.isnan(suAmplitudes))), "pyseiskit": int(np.count_nonzero(np.isnan(pyseiskitOutput)))}
    return record
