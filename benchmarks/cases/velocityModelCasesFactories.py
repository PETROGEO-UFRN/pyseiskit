import pyseiskit as pyseiskit

from ..main.getDatasetFilePath import getDatasetFilePath
from .BenchmarkCase import BenchmarkCase
from .getParameterRange import getParameterRange
from .DATASET_FILE_NAMES import DATASET_FILE_NAMES

# modPGCto_vel2_5x5_topoElev_verror.su headers: 441 samples, dt 5000 microseconds
MODEL_NUMBER_SAMPLES = 441
MODEL_SAMPLE_INTERVAL_SECONDS = 0.005
# window along time, as the velocityModel demo uses it
TIME_WINDOW_SECONDS = 0.2

# smooth2 is SU's other smoother, but a damped least squares, not a moving average: no case


def __getSUMovingAverage(timeWindow: float, cdpWindow: float) -> str:
    # The velocityModel demo's SU box mean: suconv (time) + sumix (CDPs) box sums of the model,
    # divided by the same box sums of an all-ones model (samples inside the truncated box).
    # suconv is causal and adds 2 * halfTimeSamples samples: suwind recentres it.
    # sumix is a trailing mix that skips its first traces and divides by the number of weights:
    # null traces on both sides, dropping the first 2 * halfCdps outputs and sugain undo that.
    # It needs files, so it runs in a temporary folder (the repository is read-only).
    halfTimeSamples = round(timeWindow / MODEL_SAMPLE_INTERVAL_SECONDS) // 2
    halfCdps = round(cdpWindow) // 2
    timeBox = ",".join(["1"] * (2 * halfTimeSamples + 1))
    cdpBox = ",".join(["1"] * (2 * halfCdps + 1))
    boxSum = (
        "boxSum() { "
        f"suconv < $1 filter={timeBox} | suwind itmin={halfTimeSamples} itmax={halfTimeSamples + MODEL_NUMBER_SAMPLES - 1} "
        "| sushw key=delrt a=0 > timeSum.su; "
        f"sunull nt={MODEL_NUMBER_SAMPLES} ntr={halfCdps} dt={MODEL_SAMPLE_INTERVAL_SECONDS} > nullTraces.su; "
        f"cat nullTraces.su timeSum.su nullTraces.su | sumix mix={cdpBox} > mixed.su; "
        f"suwind < mixed.su skip={2 * halfCdps} | sugain scale={2 * halfCdps + 1} > $2; "
        "}; "
    )
    return (
        boxSum
        + 'workFolder=$(mktemp -d) && cd "$workFolder" && cat > model.su && '
        + "sugain scale=0 < model.su | sugain bias=1 > ones.su && "
        + "boxSum model.su sums.su && boxSum ones.su counts.su && "
        + 'suop2 sums.su counts.su op=quo; cd / && rm -rf "$workFolder"'
    )


def getMovingAverageSmoothingCases() -> list[BenchmarkCase]:
    # cdpWindow in model columns (intervalCdps=1); odd widths, so both sides use the same box
    cases = []
    for cdpWindow in getParameterRange(3.0, 203.0, 10.0):
        cases.append(
            BenchmarkCase(
                datasetFilePath=getDatasetFilePath(DATASET_FILE_NAMES.MOD_PGC_TO_VEL2),
                pyseiskitWorkflow=lambda props, cdpWindow=cdpWindow: pyseiskit.velocityModel.applyMovingAverageSmoothing(
                    props.data, TIME_WINDOW_SECONDS, cdpWindow, props.dt
                ),
                suWorkflow=lambda cdpWindow=cdpWindow: __getSUMovingAverage(TIME_WINDOW_SECONDS, cdpWindow),
            )
        )
    return cases
