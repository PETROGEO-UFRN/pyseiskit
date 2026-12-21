/* f-k kernels: the passes around scipy's FFTs (padding, conjugation, trace sign flips) and
 * the dip filter and tapered mute products, as numpy computed them. */
#include "native.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define MINIMUM_ITEMS_PER_THREAD (1 << 18)

static Py_ssize_t perThread(Py_ssize_t itemSize)
{
    Py_ssize_t items = MINIMUM_ITEMS_PER_THREAD / (itemSize > 0 ? itemSize : 1);
    return items > 0 ? items : 1;
}

/* -------------------------------------------------------------------- padding ----- */

typedef struct {
    const float *input;
    float *padded; /* trace-major (numpy order 'F'): paddedSamples x paddedTraces */
    Py_ssize_t numberSamples, numberTraces, paddedSamples;
    int traceMajor;
} PadContext;

static void padRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    (void)thread;
    const PadContext *c = (const PadContext *)argument;
    const Py_ssize_t ns = c->numberSamples, nt = c->numberTraces;
    for (Py_ssize_t trace = begin; trace < end; ++trace) {
        float *out = c->padded + trace * c->paddedSamples;
        Py_ssize_t written = 0;
        if (trace < nt) {
            /* odd traces negated (the f-k centering trick), as np.negative: the sign bit flips */
            const int negate = trace % 2 == 1;
            if (c->traceMajor) {
                const float *in = c->input + trace * ns;
                if (negate)
                    for (Py_ssize_t sample = 0; sample < ns; ++sample)
                        out[sample] = -in[sample];
                else
                    memcpy(out, in, (size_t)ns * sizeof(float));
            } else {
                for (Py_ssize_t sample = 0; sample < ns; ++sample) {
                    float value = c->input[sample * nt + trace];
                    out[sample] = negate ? -value : value;
                }
            }
            written = ns;
        }
        /* the padding is +0.0 (np.zeros), never negated */
        memset(out + written, 0, (size_t)(c->paddedSamples - written) * sizeof(float));
    }
}

/* fkPad(input, padded, numberSamples, numberTraces, traceMajor, paddedSamples, paddedTraces):
 * padded (float32, order 'F') = the gather with its odd traces negated, then zeros */
PyObject *native_fkPad(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *inputObject, *paddedObject;
    Py_ssize_t numberSamples, numberTraces, paddedSamples, paddedTraces;
    int traceMajor;
    if (!PyArg_ParseTuple(args, "OOnnpnn", &inputObject, &paddedObject, &numberSamples, &numberTraces, &traceMajor, &paddedSamples, &paddedTraces))
        return NULL;
    NativeBuffer input, padded;
    if (acquireBuffer(inputObject, &input, "f", 0) < 0)
        return NULL;
    if (acquireBuffer(paddedObject, &padded, "f", 1) < 0) {
        releaseBuffer(&input);
        return NULL;
    }
    if (input.count != numberSamples * numberTraces || padded.count != paddedSamples * paddedTraces
        || paddedSamples < numberSamples || paddedTraces < numberTraces) {
        PyErr_SetString(PyExc_ValueError, "fkPad: sizes do not match");
    } else {
        PadContext context = {input.view.buf, padded.view.buf, numberSamples, numberTraces, paddedSamples, traceMajor};
        Py_BEGIN_ALLOW_THREADS
        parallelFor(paddedTraces, perThread(paddedSamples), padRange, &context);
        Py_END_ALLOW_THREADS
    }
    releaseBuffer(&input);
    releaseBuffer(&padded);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}

/* ---------------------------------------------------------------- conjugation ----- */

typedef struct {
    void *values;
    int isDouble;
} ConjugateContext;

NATIVE_MULTIVERSION
static void conjugateFloats(float *pairs, Py_ssize_t begin, Py_ssize_t end)
{
    for (Py_ssize_t i = begin; i < end; ++i)
        pairs[2 * i + 1] = -pairs[2 * i + 1];
}

NATIVE_MULTIVERSION
static void conjugateDoubles(double *pairs, Py_ssize_t begin, Py_ssize_t end)
{
    for (Py_ssize_t i = begin; i < end; ++i)
        pairs[2 * i + 1] = -pairs[2 * i + 1];
}

static void conjugateRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    (void)thread;
    const ConjugateContext *c = (const ConjugateContext *)argument;
    if (c->isDouble)
        conjugateDoubles(c->values, begin, end);
    else
        conjugateFloats(c->values, begin, end);
}

/* conjugate(values): in place, complex64 or complex128 (np.conjugate: the imaginary sign flips) */
PyObject *native_conjugate(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *valuesObject;
    if (!PyArg_ParseTuple(args, "O", &valuesObject))
        return NULL;
    NativeBuffer values;
    int isDouble = 1;
    if (acquireBuffer(valuesObject, &values, "Zd", 1) < 0) {
        PyErr_Clear();
        isDouble = 0;
        if (acquireBuffer(valuesObject, &values, "Zf", 1) < 0)
            return NULL;
    }
    ConjugateContext context = {values.view.buf, isDouble};
    Py_BEGIN_ALLOW_THREADS
    parallelFor(values.count, MINIMUM_ITEMS_PER_THREAD / 2, conjugateRange, &context);
    Py_END_ALLOW_THREADS
    releaseBuffer(&values);
    Py_RETURN_NONE;
}

/* ------------------------------------------------------- odd trace sign flips ----- */

typedef struct {
    void *values; /* sample-major (order 'C'): rows of rowLength */
    int isDouble;
    Py_ssize_t rowLength, numberTraces;
} NegateContext;

static void negateRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    (void)thread;
    const NegateContext *c = (const NegateContext *)argument;
    for (Py_ssize_t row = begin; row < end; ++row) {
        if (c->isDouble) {
            double *values = (double *)c->values + row * c->rowLength;
            for (Py_ssize_t trace = 1; trace < c->numberTraces; trace += 2)
                values[trace] = -values[trace];
        } else {
            float *values = (float *)c->values + row * c->rowLength;
            for (Py_ssize_t trace = 1; trace < c->numberTraces; trace += 2)
                values[trace] = -values[trace];
        }
    }
}

/* negateOddTraces(values, rowLength, numberSamples, numberTraces): in a float32 or float64
 * order 'C' array of rows of rowLength, flips the sign of columns 1, 3, ... below numberTraces
 * in rows below numberSamples (numpy: x[:ns, :nt][:, 1::2] = -x[:ns, :nt][:, 1::2]) */
PyObject *native_negateOddTraces(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *valuesObject;
    Py_ssize_t rowLength, numberSamples, numberTraces;
    if (!PyArg_ParseTuple(args, "Onnn", &valuesObject, &rowLength, &numberSamples, &numberTraces))
        return NULL;
    NativeBuffer values;
    int isDouble = 1;
    if (acquireBuffer(valuesObject, &values, "d", 1) < 0) {
        PyErr_Clear();
        isDouble = 0;
        if (acquireBuffer(valuesObject, &values, "f", 1) < 0)
            return NULL;
    }
    if (rowLength < numberTraces || numberSamples * rowLength > values.count || numberSamples < 0 || numberTraces < 0) {
        PyErr_SetString(PyExc_ValueError, "negateOddTraces: sizes do not match");
    } else {
        NegateContext context = {values.view.buf, isDouble, rowLength, numberTraces};
        Py_BEGIN_ALLOW_THREADS
        parallelFor(numberSamples, perThread(numberTraces), negateRange, &context);
        Py_END_ALLOW_THREADS
    }
    releaseBuffer(&values);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}

/* ------------------------------------------------- dip filter and tapered mute ----- */

/* numpy's complex multiply loop, (a_r + a_i i) * (b_r + b_i i), here with a real b (b_i = 0):
 * re = a_r * b_r - a_i * b_i, im = a_r * b_i + a_i * b_r (numpy's SIMD loop fuses them, which
 * rounds the same here: one product is exact, +-0). A NaN operand gives both parts its NaN,
 * a_r's first, then b_r's, then a_i's, as numpy's loop does */
#define COMPLEX_TIMES_REAL(re, im, b, outRe, outIm)                                   \
    do {                                                                             \
        double _ar = (re), _ai = (im), _br = (b);                                    \
        if (_ar != _ar || _br != _br || _ai != _ai) {                                \
            double _nan = _ar != _ar ? _ar : _br != _br ? _br : _ai;                 \
            (outRe) = (outIm) = _nan + _nan;                                         \
        } else {                                                                     \
            double _bi = 0.0;                                                        \
            double _left = _ar * _br, _right = _ai * _bi;                            \
            (outRe) = _left - _right;                                                \
            _left = _ar * _bi;                                                       \
            _right = _ai * _br;                                                      \
            (outIm) = _left + _right;                                                \
        }                                                                            \
    } while (0)

/* np.interp(x, xp, fp) of one value, as numpy's compiled loop (precomputed slopes) */
static double interpolate(double x, const double *xp, const double *fp, const double *slopes, Py_ssize_t count, double left, double right)
{
    if (count == 1) {
        /* (numpy: one point gives fp[0], NaN included, left/right outside) */
        return x < xp[0] ? left : x > xp[0] ? right : fp[0];
    }
    if (isnan(x))
        return x;
    if (x > xp[count - 1])
        return right;
    if (x < xp[0])
        return left;
    /* the last point at or below x */
    Py_ssize_t low = 0, high = count;
    while (low < high) {
        Py_ssize_t middle = low + ((high - low) >> 1);
        if (x >= xp[middle])
            low = middle + 1;
        else
            high = middle;
    }
    Py_ssize_t j = low - 1;
    if (j == count - 1 || xp[j] == x)
        return fp[j];
    double result = slopes[j] * (x - xp[j]) + fp[j];
    if (isnan(result)) {
        result = slopes[j] * (x - xp[j + 1]) + fp[j + 1];
        if (isnan(result) && fp[j] == fp[j + 1])
            result = fp[j];
    }
    return result;
}

typedef struct {
    const void *spectrum; /* complex64 or complex128, order 'C': frequencies x wavenumbers */
    int spectrumIsDouble;
    double *output;       /* complex128, order 'C' */
    Py_ssize_t numberFrequencies, numberWavenumbers;
    const double *wavenumbers, *frequencies;
    /* dip filter: the interpolation; tapered mute: the two multipliers */
    const double *xp, *fp, *slopes;
    Py_ssize_t nodes;
    int taper;
} FKProductContext;

static void fkProductRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    (void)thread;
    const FKProductContext *c = (const FKProductContext *)argument;
    const Py_ssize_t nk = c->numberWavenumbers;
    for (Py_ssize_t row = begin; row < end; ++row) {
        double *out = c->output + 2 * row * nk;
        const double frequency = c->frequencies[row];
        for (Py_ssize_t column = 0; column < nk; ++column) {
            double multiplier;
            if (c->taper) {
                /* np.maximum(frequencyMultiplier, wavenumberMultiplier): NaNs propagate, ties
                 * give the second operand */
                double a = frequency, b = c->wavenumbers[column];
                multiplier = isnan(a) ? a : isnan(b) ? b : a > b ? a : b;
            } else {
                /* apparent slowness k / f (f = 0 replaced before), interpolated */
                double slowness = c->wavenumbers[column] / frequency;
                multiplier = interpolate(slowness, c->xp, c->fp, c->slopes, c->nodes, c->fp[0], c->fp[c->nodes - 1]);
            }
            double re, im;
            if (c->spectrumIsDouble) {
                const double *value = (const double *)c->spectrum + 2 * (row * nk + column);
                re = value[0];
                im = value[1];
            } else {
                const float *value = (const float *)c->spectrum + 2 * (row * nk + column);
                re = (double)value[0];
                im = (double)value[1];
            }
            COMPLEX_TIMES_REAL(re, im, multiplier, out[2 * column], out[2 * column + 1]);
        }
    }
}

static PyObject *runFKProduct(PyObject *args, int taper)
{
    PyObject *spectrumObject, *outputObject, *wavenumbersObject, *frequenciesObject, *xpObject = NULL, *fpObject = NULL;
    if (taper) {
        if (!PyArg_ParseTuple(args, "OOOO", &spectrumObject, &outputObject, &wavenumbersObject, &frequenciesObject))
            return NULL;
    } else if (!PyArg_ParseTuple(args, "OOOOOO", &spectrumObject, &outputObject, &wavenumbersObject, &frequenciesObject, &xpObject, &fpObject)) {
        return NULL;
    }
    NativeBuffer spectrum = {.acquired = 0}, output = {.acquired = 0}, wavenumbers = {.acquired = 0}, frequencies = {.acquired = 0},
                 xp = {.acquired = 0}, fp = {.acquired = 0};
    int spectrumIsDouble = 1;
    double *slopes = NULL;
    if (acquireBuffer(spectrumObject, &spectrum, "Zd", 0) < 0) {
        PyErr_Clear();
        spectrumIsDouble = 0;
        if (acquireBuffer(spectrumObject, &spectrum, "Zf", 0) < 0)
            goto done;
    }
    if (acquireBuffer(outputObject, &output, "Zd", 1) < 0 || acquireBuffer(wavenumbersObject, &wavenumbers, "d", 0) < 0
        || acquireBuffer(frequenciesObject, &frequencies, "d", 0) < 0)
        goto done;
    if (!taper && (acquireBuffer(xpObject, &xp, "d", 0) < 0 || acquireBuffer(fpObject, &fp, "d", 0) < 0))
        goto done;
    Py_ssize_t nf = frequencies.count, nk = wavenumbers.count;
    if (spectrum.count != nf * nk || output.count != spectrum.count || !PyBuffer_IsContiguous(&spectrum.view, 'C')
        || (!taper && (xp.count != fp.count || xp.count < 1))) {
        PyErr_SetString(PyExc_ValueError, "fk product: sizes do not match");
        goto done;
    }
    if (!taper && xp.count > 1) {
        /* numpy precomputes the slopes as (dy) * (1 / dx) */
        const double *x = xp.view.buf, *y = fp.view.buf;
        slopes = malloc((size_t)(xp.count - 1) * sizeof(double));
        if (slopes == NULL) {
            PyErr_NoMemory();
            goto done;
        }
        for (Py_ssize_t i = 0; i < xp.count - 1; ++i) {
            const double inverseStep = 1.0 / (x[i + 1] - x[i]);
            slopes[i] = (y[i + 1] - y[i]) * inverseStep;
        }
    }
    {
        FKProductContext context = {spectrum.view.buf, spectrumIsDouble, output.view.buf, nf, nk, wavenumbers.view.buf, frequencies.view.buf,
                                    taper ? NULL : xp.view.buf, taper ? NULL : fp.view.buf, slopes, taper ? 0 : xp.count, taper};
        Py_BEGIN_ALLOW_THREADS
        parallelFor(nf, perThread(nk), fkProductRange, &context);
        Py_END_ALLOW_THREADS
    }
done:
    free(slopes);
    releaseBuffer(&spectrum);
    releaseBuffer(&output);
    releaseBuffer(&wavenumbers);
    releaseBuffer(&frequencies);
    releaseBuffer(&xp);
    releaseBuffer(&fp);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}

/* fkDipMultiply(spectrum, output, wavenumbers, safeFrequencies, dipSlopes, amplitudes):
 * output (complex128) = spectrum * np.interp(k / f, dipSlopes, amplitudes) */
PyObject *native_fkDipMultiply(PyObject *Py_UNUSED(self), PyObject *args) { return runFKProduct(args, 0); }

/* fkEnvelopeMultiply(spectrum, output, wavenumberMultipliers, frequencyMultipliers):
 * output (complex128) = spectrum * np.maximum(frequencyMultiplier[:, None], wavenumberMultiplier[None, :]) */
PyObject *native_fkEnvelopeMultiply(PyObject *Py_UNUSED(self), PyObject *args) { return runFKProduct(args, 1); }
