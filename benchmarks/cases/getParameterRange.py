import numpy as np

# np.arange adds the step over and over, so values drift (0.15000000000000002,
# 3.9499999999999718): rounding gives back the values the range means. 6 decimals is
# far below the smallest step in use (0.0001) and far above the drift (about 1e-13).
PARAMETER_DECIMALS = 6


def getParameterRange(start: float, stop: float, step: float) -> np.ndarray:
    # values from start up to (not including) stop, every step, as written
    parameterRange = np.round(np.arange(start, stop, step), PARAMETER_DECIMALS)
    # a value that drifted just below zero rounds to -0.0: adding 0.0 makes it 0.0
    return parameterRange + 0.0
