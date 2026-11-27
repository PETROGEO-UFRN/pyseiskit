import os
import subprocess

import numpy as np

from ..cases.BenchmarkCase import BenchmarkCase
from ..consts.RESULTS_DIRECTORIES import OUTPUTS_DIRECTORY
from ..engines.pyseiskitEngine import readDatasetProps
from .report import getCaseProperties

# SU's output of the case being validated; overwritten by the next case
SU_OUTPUT_FILE_NAME = "validation.su"


def __runSU(case: BenchmarkCase, outputPath: str) -> np.ndarray:
    with open(case.datasetFilePath, "rb") as inputFile, open(outputPath, "wb") as outputFile:
        subprocess.run(case.suWorkflow(), shell=True, stdin=inputFile, stdout=outputFile, stderr=subprocess.PIPE, check=True)
    return readDatasetProps(outputPath).data


def validateCase(case: BenchmarkCase) -> dict:
    # Runs SU and pyseiskit once, untimed, and compares their amplitudes. Nothing raises:
    # failures and mismatches are recorded, so the next case still runs.
    record = getCaseProperties(case)
    os.makedirs(OUTPUTS_DIRECTORY, exist_ok=True)
    try:
        suAmplitudes = __runSU(case, str(OUTPUTS_DIRECTORY / SU_OUTPUT_FILE_NAME))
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
