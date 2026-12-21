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
    {"fkPad", native_fkPad, METH_VARARGS, "f-k padding: odd traces negated, zeros, order 'F' (float32)"},
    {"conjugate", native_conjugate, METH_VARARGS, "in-place complex conjugate"},
    {"negateOddTraces", native_negateOddTraces, METH_VARARGS, "in-place sign flip of odd columns"},
    {"fkDipMultiply", native_fkDipMultiply, METH_VARARGS, "spectrum * np.interp(k / f, slopes, amplitudes)"},
    {"fkEnvelopeMultiply", native_fkEnvelopeMultiply, METH_VARARGS, "spectrum * np.maximum(fm[:, None], km[None, :])"},
    {"stack", native_stack, METH_VARARGS, "sums of adjacent traces, divided by count ** power (float32)"},
    {"mute", native_mute, METH_VARARGS, "zeroes and tapers each trace from its mute sample (float32)"},
    {"boxSmooth", native_boxSmooth, METH_VARARGS, "2D moving average with truncated boxes (float32)"},
    {"wigglePatchesCount", native_wigglePatchesCount, METH_VARARGS, "points of each trace's wiggle polygon"},
    {"wigglePatchesFill", native_wigglePatchesFill, METH_VARARGS, "each trace's wiggle polygon, in order"},
    {"copyToSampleMajor", native_copyToSampleMajor, METH_VARARGS, "order 'F' gather copied into an order 'C' one"},
    {"usePool", native_usePool, METH_NOARGS, "makes the buffer cache numpy's allocator; returns the previous one (None: no cache)"},
    {"restoreAllocator", native_restoreAllocator, METH_O, "puts back the allocator usePool returned"},
    {"poolStatistics", native_poolStatistics, METH_NOARGS, "(cached buffers, cached bytes, limit)"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, .m_name = "kernels", .m_size = -1, .m_methods = methods};

PyMODINIT_FUNC PyInit_kernels(void)
{
    if (initializePool() < 0)
        return NULL;
    return PyModule_Create(&module);
}
