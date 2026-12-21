# *** C kernels of the functions that numpy alone made slow: compiled with strict floating
# *** point, they compute exactly what the numpy code computed, bit for bit (see native.h)
from . import kernels
from .allocation import emptyLike, empty
from .layout import getTraceLayout, isNativeFloatArray, copyArray, TRACE_MAJOR, SAMPLE_MAJOR
from .statistics import absolutePercentile
from .clip import clipAmplitudes
from . import normalization
