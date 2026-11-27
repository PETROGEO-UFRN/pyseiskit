import importlib.metadata
import inspect
import json
import os
import time
from pathlib import Path

import numpy as np

from ..cases.BenchmarkCase import BenchmarkCase
from ..consts.RESULTS_DIRECTORIES import REPORTS_DIRECTORY

REPOSITORY_DIRECTORY: Path = REPORTS_DIRECTORY.parent.parent
# one JSON object per line: each case is appended when it ends, so a crash keeps what ran
REPORT_FILE_SUFFIX = ".jsonl"
REPORT_TIME_FORMAT = "%Y-%m-%dT%H-%M-%S"
PYTHON_PACKAGES = ["numpy", "scipy", "pyseiskit"]


def __toJSON(value: object) -> object:
    # numpy values in parameters and records, and thread groups (sets), as plain JSON numbers and lists
    if isinstance(value, set):
        return sorted(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def __readFirstLine(path: str, prefix: str = "") -> str | None:
    # first line of a system file (that starts with prefix), or None when it doesn't exist
    try:
        with open(path) as systemFile:
            for line in systemFile:
                if line.startswith(prefix):
                    return line.strip()
    except OSError:
        return None
    return None


def __readGitCommit() -> str | None:
    # without git: .git/HEAD names a branch file holding the commit, or is the commit itself
    head = __readFirstLine(str(REPOSITORY_DIRECTORY / ".git" / "HEAD"))
    if head is None or not head.startswith("ref: "):
        return head
    return __readFirstLine(str(REPOSITORY_DIRECTORY / ".git" / head.removeprefix("ref: ")))


def __readMachine() -> dict:
    packageVersions = {}
    for package in PYTHON_PACKAGES:
        packageVersions[package] = importlib.metadata.version(package)
    cpuModel = __readFirstLine("/proc/cpuinfo", "model name")
    return {
        "cpuModel": None if cpuModel is None else cpuModel.split(":", 1)[1].strip(),
        "kernel": os.uname().release,
        "governor": __readFirstLine("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "seismicUnix": os.path.basename(os.environ.get("CWPROOT", "")) or None,
        "packages": packageVersions,
        "gitCommit": __readGitCommit(),
    }


def getCaseProperties(case: BenchmarkCase) -> dict:
    # what identifies a case: its dataset, its SU pipe and the parameters of its pyseiskit
    # workflow (the lambda's default arguments, e.g. {"tpow": 2.0})
    pyseiskitParameters = {}
    for parameter in inspect.signature(case.pyseiskitWorkflow).parameters.values():
        if parameter.default is not inspect.Parameter.empty:
            pyseiskitParameters[parameter.name] = parameter.default
    return {
        "datasetFileName": case.datasetFilePath.name,
        "suWorkflow": case.suWorkflow(),
        "pyseiskitParameters": pyseiskitParameters,
    }


def createReport(part: str, settings: dict) -> Path:
    # a new report file, starting with one line about the machine and the settings
    os.makedirs(REPORTS_DIRECTORY, exist_ok=True)
    reportPath = REPORTS_DIRECTORY / f"{time.strftime(REPORT_TIME_FORMAT)}-{part}{REPORT_FILE_SUFFIX}"
    appendToReport(reportPath, {"part": part, "machine": __readMachine(), "settings": settings})
    return reportPath


def appendToReport(reportPath: Path, record: dict) -> None:
    with open(reportPath, "a") as reportFile:
        reportFile.write(json.dumps(record, separators=(",", ":"), default=__toJSON) + "\n")
