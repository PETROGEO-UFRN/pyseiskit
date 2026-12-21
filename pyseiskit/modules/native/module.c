/* pyseiskit.modules.native.kernels: the module's function table. */
#include "native.h"

static PyMethodDef methods[] = {
    {"scaleSamples", native_scaleSamples, METH_VARARGS, "output = input * factors[sample] (float32)"},
    {"amplitudePower", native_amplitudePower, METH_VARARGS, "sgn(x) * |x| ** power, as sugain gpow= (float32)"},
    {"copy", native_copy, METH_VARARGS, "output = input (bytes), in parallel"},
    {"agc", native_agc, METH_VARARGS, "SU's AGC (float32)"},
    {"gagc", native_gagc, METH_VARARGS, "SU's Gaussian AGC (float32)"},
    {"clip", native_clip, METH_VARARGS, "numpy's clip of float32 data"},
    {"absoluteOrderStatistics", native_absoluteOrderStatistics, METH_VARARGS, "order statistics of |x| (float32), None with NaNs"},
    {"absoluteMax", native_absoluteMax, METH_VARARGS, "np.max(np.abs(x)) (float32)"},
    {"rescale", native_rescale, METH_VARARGS, "output = input / divisor (* multiplier) (float32)"},
    {"traceStatistics", native_traceStatistics, METH_VARARGS, "per-trace max |x|, mean square or median (float32)"},
    {"applyPerTrace", native_applyPerTrace, METH_VARARGS, "output = input / or - values[trace] (float32)"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, .m_name = "kernels", .m_size = -1, .m_methods = methods};

PyMODINIT_FUNC PyInit_kernels(void) { return PyModule_Create(&module); }
