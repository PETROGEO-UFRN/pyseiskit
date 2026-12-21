/* Layout changes: a trace-major (order 'F') array copied into sample-major (order 'C') order,
 * as ndarray.copy() does, in parallel cache-sized tiles. */
#include "native.h"

#include <stdint.h>
#include <string.h>

#define TILE 32

typedef struct {
    const char *input;  /* trace-major: numberTraces runs of numberSamples items */
    char *output;       /* sample-major: numberSamples rows of numberTraces items */
    Py_ssize_t numberSamples, numberTraces, itemSize;
} TransposeContext;

static void transposeRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    (void)thread;
    const TransposeContext *c = (const TransposeContext *)argument;
    const Py_ssize_t ns = c->numberSamples, ntr = c->numberTraces;
    for (Py_ssize_t tileColumn = begin; tileColumn < end; ++tileColumn) {
        Py_ssize_t firstTrace = tileColumn * TILE;
        Py_ssize_t traces = ntr - firstTrace < TILE ? ntr - firstTrace : TILE;
        for (Py_ssize_t firstSample = 0; firstSample < ns; firstSample += TILE) {
            Py_ssize_t samples = ns - firstSample < TILE ? ns - firstSample : TILE;
            if (c->itemSize == 4) {
                const uint32_t *in = (const uint32_t *)c->input;
                uint32_t *out = (uint32_t *)c->output;
                for (Py_ssize_t s = 0; s < samples; ++s)
                    for (Py_ssize_t t = 0; t < traces; ++t)
                        out[(firstSample + s) * ntr + firstTrace + t] = in[(firstTrace + t) * ns + firstSample + s];
            } else {
                const uint64_t *in = (const uint64_t *)c->input;
                uint64_t *out = (uint64_t *)c->output;
                for (Py_ssize_t s = 0; s < samples; ++s)
                    for (Py_ssize_t t = 0; t < traces; ++t)
                        out[(firstSample + s) * ntr + firstTrace + t] = in[(firstTrace + t) * ns + firstSample + s];
            }
        }
    }
}

/* copyToSampleMajor(input, output, numberSamples, numberTraces): a float32 or float64
 * order 'F' gather into an order 'C' one (the bits copied as they are) */
PyObject *native_copyToSampleMajor(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *inputObject, *outputObject;
    Py_ssize_t numberSamples, numberTraces;
    if (!PyArg_ParseTuple(args, "OOnn", &inputObject, &outputObject, &numberSamples, &numberTraces))
        return NULL;
    Py_buffer input, output;
    if (PyObject_GetBuffer(inputObject, &input, PyBUF_ANY_CONTIGUOUS) < 0)
        return NULL;
    if (PyObject_GetBuffer(outputObject, &output, PyBUF_ANY_CONTIGUOUS | PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&input);
        return NULL;
    }
    Py_ssize_t count = numberSamples * numberTraces;
    Py_ssize_t itemSize = count > 0 ? input.len / count : 0;
    if (count <= 0 || input.len != output.len || input.len != count * itemSize || (itemSize != 4 && itemSize != 8)) {
        if (count > 0)
            PyErr_SetString(PyExc_ValueError, "copyToSampleMajor: sizes do not match");
    } else {
        TransposeContext context = {input.buf, output.buf, numberSamples, numberTraces, itemSize};
        Py_ssize_t tileColumns = (numberTraces + TILE - 1) / TILE;
        Py_ssize_t minimum = (1 << 18) / (TILE * numberSamples) + 1;
        Py_BEGIN_ALLOW_THREADS
        parallelFor(tileColumns, minimum, transposeRange, &context);
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&input);
    PyBuffer_Release(&output);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}
