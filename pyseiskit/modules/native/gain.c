/* Gain kernels: time and exponential gains (a factor per sample), amplitude power, AGC and
 * Gaussian AGC, as pyseiskit.gain computed them with numpy, bit for bit. */
#include "native.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* about 1 MiB of float32 per thread at least: below that, starting a thread costs more than it saves */
#define MINIMUM_ITEMS_PER_THREAD (1 << 18)
/* traces gained together by the AGCs: their results are written to the sample-major output
 * one row of this many traces at a time */
#define AGC_TRACES_PER_BLOCK 64
/* samples whose windows are summed together, one per vector lane */
#define AGC_LANES 128

static Py_ssize_t perThread(Py_ssize_t itemSize)
{
    Py_ssize_t items = MINIMUM_ITEMS_PER_THREAD / (itemSize > 0 ? itemSize : 1);
    return items > 0 ? items : 1;
}

/* ---------------------------------------------------------------- scale by sample ----- */

typedef struct {
    const float *input;
    float *output;
    const float *factors;
    Py_ssize_t numberSamples, numberTraces;
    int traceMajor;
} ScaleContext;

static void scaleRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    const ScaleContext *c = (const ScaleContext *)argument;
    if (c->traceMajor) {
        /* ranges of traces */
        for (Py_ssize_t trace = begin; trace < end; ++trace) {
            const float *in = c->input + trace * c->numberSamples;
            float *out = c->output + trace * c->numberSamples;
            for (Py_ssize_t sample = 0; sample < c->numberSamples; ++sample)
                out[sample] = in[sample] * c->factors[sample];
        }
    } else {
        /* ranges of samples (rows) */
        for (Py_ssize_t sample = begin; sample < end; ++sample) {
            const float *in = c->input + sample * c->numberTraces;
            float *out = c->output + sample * c->numberTraces;
            const float factor = c->factors[sample];
            for (Py_ssize_t trace = 0; trace < c->numberTraces; ++trace)
                out[trace] = in[trace] * factor;
        }
    }
}

/* scaleSamples(input, output, factors, numberSamples, numberTraces, traceMajor):
 * output = input * factors[sample], in float32 (numpy's float32 multiply) */
PyObject *native_scaleSamples(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *inputObject, *outputObject, *factorsObject;
    Py_ssize_t numberSamples, numberTraces;
    int traceMajor;
    if (!PyArg_ParseTuple(args, "OOOnnp", &inputObject, &outputObject, &factorsObject, &numberSamples, &numberTraces, &traceMajor))
        return NULL;
    NativeBuffer input, output, factors;
    if (acquireBuffer(inputObject, &input, "f", 0) < 0)
        return NULL;
    if (acquireBuffer(outputObject, &output, "f", 1) < 0) {
        releaseBuffer(&input);
        return NULL;
    }
    if (acquireBuffer(factorsObject, &factors, "f", 0) < 0) {
        releaseBuffer(&input);
        releaseBuffer(&output);
        return NULL;
    }
    if (input.count != numberSamples * numberTraces || output.count != input.count || factors.count != numberSamples) {
        PyErr_SetString(PyExc_ValueError, "scaleSamples: sizes do not match");
    } else {
        ScaleContext context = {input.view.buf, output.view.buf, factors.view.buf, numberSamples, numberTraces, traceMajor};
        Py_BEGIN_ALLOW_THREADS
        if (traceMajor)
            parallelFor(numberTraces, perThread(numberSamples), scaleRange, &context);
        else
            parallelFor(numberSamples, perThread(numberTraces), scaleRange, &context);
        Py_END_ALLOW_THREADS
    }
    releaseBuffer(&input);
    releaseBuffer(&output);
    releaseBuffer(&factors);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}

/* ------------------------------------------------------------------------- copy ----- */

typedef struct {
    const char *input;
    char *output;
} CopyContext;

static void copyRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    const CopyContext *c = (const CopyContext *)argument;
    memcpy(c->output + begin, c->input + begin, (size_t)(end - begin));
}

/* copy(input, output): output = input, bytes of any contiguous buffers of the same size */
PyObject *native_copy(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *inputObject, *outputObject;
    if (!PyArg_ParseTuple(args, "OO", &inputObject, &outputObject))
        return NULL;
    Py_buffer input, output;
    if (PyObject_GetBuffer(inputObject, &input, PyBUF_ANY_CONTIGUOUS) < 0)
        return NULL;
    if (PyObject_GetBuffer(outputObject, &output, PyBUF_ANY_CONTIGUOUS | PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&input);
        return NULL;
    }
    if (input.len != output.len) {
        PyErr_SetString(PyExc_ValueError, "copy: sizes do not match");
    } else {
        CopyContext context = {input.buf, output.buf};
        Py_BEGIN_ALLOW_THREADS
        parallelFor(input.len, 4 * MINIMUM_ITEMS_PER_THREAD, copyRange, &context);
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&input);
    PyBuffer_Release(&output);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}

/* ------------------------------------------------------------- amplitude power ----- */

enum { POWER_SQUARE_ROOT = 0, POWER_SQUARE = 1, POWER_GENERAL = 2 };

typedef struct {
    const float *input;
    float *output;
    int mode;
    double power;
    float negativeZeroResult;
} PowerContext;

NATIVE_MULTIVERSION
static void squareRootRange(const float *in, float *out, Py_ssize_t count)
{
    /* np.copysign(np.sqrt(np.abs(x), dtype=float32), x) */
    for (Py_ssize_t i = 0; i < count; ++i)
        out[i] = copysignf(sqrtf(fabsf(in[i])), in[i]);
}

NATIVE_MULTIVERSION
static void squareRange(const float *in, float *out, Py_ssize_t count)
{
    /* np.copysign(|x| * |x|, x), then -0.0 samples become 0.0 (SU: -0.0 * -0.0) */
    for (Py_ssize_t i = 0; i < count; ++i) {
        float magnitude = fabsf(in[i]);
        float square = copysignf(magnitude * magnitude, in[i]);
        out[i] = (in[i] == 0.0f) ? 0.0f : square;
    }
}

static void powerRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    const PowerContext *c = (const PowerContext *)argument;
    const float *in = c->input + begin;
    float *out = c->output + begin;
    Py_ssize_t count = end - begin;
    if (c->mode == POWER_SQUARE_ROOT) {
        squareRootRange(in, out, count);
    } else if (c->mode == POWER_SQUARE) {
        squareRange(in, out, count);
    } else if (c->power == 0.0) {
        /* *** pow(x, 0) is 1 for every x, NaN included: no call needed */
        for (Py_ssize_t i = 0; i < count; ++i)
            out[i] = (in[i] == 0.0f && signbit(in[i])) ? c->negativeZeroResult : copysignf(1.0f, in[i]);
    } else {
        /* the C library's pow in double precision, rounded to float32, with the sample's sign */
        const double power = c->power;
        for (Py_ssize_t i = 0; i < count; ++i) {
            float value = in[i];
            float raised = (float)pow((double)fabsf(value), power);
            out[i] = (value == 0.0f && signbit(value)) ? c->negativeZeroResult : copysignf(raised, value);
        }
    }
}

/* amplitudePower(input, output, mode, power, negativeZeroResult): elementwise, any layout */
PyObject *native_amplitudePower(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *inputObject, *outputObject;
    int mode;
    double power, negativeZeroResult;
    if (!PyArg_ParseTuple(args, "OOidd", &inputObject, &outputObject, &mode, &power, &negativeZeroResult))
        return NULL;
    NativeBuffer input, output;
    if (acquireBuffer(inputObject, &input, "f", 0) < 0)
        return NULL;
    if (acquireBuffer(outputObject, &output, "f", 1) < 0) {
        releaseBuffer(&input);
        return NULL;
    }
    if (input.count != output.count) {
        PyErr_SetString(PyExc_ValueError, "amplitudePower: sizes do not match");
    } else {
        PowerContext context = {input.view.buf, output.view.buf, mode, power, (float)negativeZeroResult};
        /* pow costs about as much as copying 100 samples: fewer items per thread */
        Py_ssize_t minimum = mode == POWER_GENERAL && power != 0.0 ? 1024 : MINIMUM_ITEMS_PER_THREAD;
        Py_BEGIN_ALLOW_THREADS
        parallelFor(input.count, minimum, powerRange, &context);
        Py_END_ALLOW_THREADS
    }
    releaseBuffer(&input);
    releaseBuffer(&output);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}

/* ------------------------------------------------------------------------ AGCs ----- */

typedef struct {
    const float *input;
    float *output; /* sample-major (numpy order 'C'), as the numpy version returned */
    Py_ssize_t numberSamples, numberTraces;
    int traceMajor;
    Py_ssize_t halfWindow;
    const float *weights; /* Gaussian AGC: weight of each distance (halfWindow of them) */
} AGCContext;

/* the trace's samples, from either layout */
static void loadTrace(const AGCContext *c, Py_ssize_t trace, float *samples)
{
    if (c->traceMajor) {
        memcpy(samples, c->input + trace * c->numberSamples, (size_t)c->numberSamples * sizeof(float));
    } else {
        for (Py_ssize_t sample = 0; sample < c->numberSamples; ++sample)
            samples[sample] = c->input[sample * c->numberTraces + trace];
    }
}

/* Sum of the squares in each sample's window, as the numpy version added them: every window
 * from its first sample on, in float32. `padded` holds halfWindow zeros, the squares, and
 * halfWindow + AGC_LANES zeros: sample i's window is padded[i .. i + 2 * halfWindow - 1].
 * Zeros before the trace start are added to +0.0 sums (x + 0 = x: the running sums of the
 * first windows stay the same), zeros after it to the last windows' sums (the same). */
NATIVE_MULTIVERSION
static void sumWindows(const float *padded, Py_ssize_t numberSamples, Py_ssize_t halfWindow, float *sums)
{
    const Py_ssize_t windowLength = 2 * halfWindow;
    for (Py_ssize_t first = 0; first < numberSamples; first += AGC_LANES) {
        float accumulators[AGC_LANES];
        const float *window = padded + first;
        for (int lane = 0; lane < AGC_LANES; ++lane)
            accumulators[lane] = window[lane];
        for (Py_ssize_t offset = 1; offset < windowLength; ++offset) {
            const float *terms = window + offset;
            for (int lane = 0; lane < AGC_LANES; ++lane)
                accumulators[lane] += terms[lane];
        }
        Py_ssize_t lanes = numberSamples - first < AGC_LANES ? numberSamples - first : AGC_LANES;
        memcpy(sums + first, accumulators, (size_t)lanes * sizeof(float));
    }
    /* *** a NaN sum: added again in order, so it carries numpy's NaN bits (see orderedAddFloat);
     * *** sums of numbers are the same in any operand order */
    for (Py_ssize_t sample = 0; sample < numberSamples; ++sample) {
        if (sums[sample] != sums[sample]) {
            float sum = padded[sample];
            for (Py_ssize_t offset = 1; offset < windowLength; ++offset)
                sum = orderedAddFloat(sum, padded[sample + offset]);
            sums[sample] = sum;
        }
    }
}

/* Gaussian weighted energy: the sample's square, then for each distance the weighted square
 * before it and the one after it, in float32 (products rounded, then added). `padded` holds
 * halfWindow zeros, the squares, and halfWindow + AGC_LANES zeros; out-of-trace terms are
 * weight * 0 = +0.0, added to sums that are +0.0 or more: they change nothing. */
NATIVE_MULTIVERSION
static void sumWeightedWindows(const float *padded, Py_ssize_t numberSamples, Py_ssize_t halfWindow, const float *weights, float *sums)
{
    for (Py_ssize_t first = 0; first < numberSamples; first += AGC_LANES) {
        float accumulators[AGC_LANES];
        const float *center = padded + halfWindow + first;
        for (int lane = 0; lane < AGC_LANES; ++lane)
            accumulators[lane] = center[lane];
        for (Py_ssize_t distance = 1; distance < halfWindow; ++distance) {
            const float weight = weights[distance];
            const float *before = center - distance;
            const float *after = center + distance;
            for (int lane = 0; lane < AGC_LANES; ++lane) {
                float earlier = weight * before[lane];
                accumulators[lane] += earlier;
                float later = weight * after[lane];
                accumulators[lane] += later;
            }
        }
        Py_ssize_t lanes = numberSamples - first < AGC_LANES ? numberSamples - first : AGC_LANES;
        memcpy(sums + first, accumulators, (size_t)lanes * sizeof(float));
    }
    /* *** NaN sums again in order (see sumWindows) */
    for (Py_ssize_t sample = 0; sample < numberSamples; ++sample) {
        if (sums[sample] != sums[sample]) {
            const float *center = padded + halfWindow + sample;
            float sum = center[0];
            for (Py_ssize_t distance = 1; distance < halfWindow; ++distance) {
                sum = orderedAddFloat(sum, weights[distance] * center[-distance]);
                sum = orderedAddFloat(sum, weights[distance] * center[distance]);
            }
            sums[sample] = sum;
        }
    }
}

/* (float)(numerator / sqrt(energy)) in double precision where `keep`, else +0.0: computed
 * everywhere and masked with integer operations, so the loops vectorize (a select would be
 * an FP branch the compiler keeps scalar) */
static inline float gainOrZero(float numerator, float energy, int keep)
{
    float quotient = (float)((double)numerator / sqrt((double)energy));
    uint32_t bits;
    memcpy(&bits, &quotient, sizeof(bits));
    bits &= -(uint32_t)(keep != 0);
    memcpy(&quotient, &bits, sizeof(bits));
    return quotient;
}

/* Gaussian AGC: gained = sample / sqrt(energy), 0 where the energy is 0 */
NATIVE_MULTIVERSION
static void divideByRoots(const float *samples, const float *energies, float *gained, Py_ssize_t count)
{
    for (Py_ssize_t i = 0; i < count; ++i)
        gained[i] = gainOrZero(samples[i], energies[i], energies[i] != 0.0f);
}

/* AGC: the mean squares (window sums divided by SU's window lengths), then the gains */
NATIVE_MULTIVERSION
static void gainByMeanSquares(const float *samples, float *sums, const float *windowLengths, float *gained, Py_ssize_t numberSamples, Py_ssize_t half)
{
    const Py_ssize_t rampOffStart = numberSamples - half;
    for (Py_ssize_t i = 0; i < numberSamples; ++i)
        sums[i] = sums[i] / windowLengths[i];
    /* SU zeroes samples whose window is all zeros; in the last half window, zero samples */
    for (Py_ssize_t i = 0; i < rampOffStart; ++i)
        gained[i] = gainOrZero(samples[i], sums[i], sums[i] != 0.0f);
    for (Py_ssize_t i = rampOffStart; i < numberSamples; ++i)
        gained[i] = gainOrZero(samples[i], sums[i], samples[i] != 0.0f);
    /* SU gains the first sample with the sample right after the first half window */
    gained[0] = gainOrZero(samples[half], sums[0], sums[0] != 0.0f);
}

static void agcRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int gaussian)
{
    const AGCContext *c = (const AGCContext *)argument;
    const Py_ssize_t ns = c->numberSamples, half = c->halfWindow;
    const Py_ssize_t paddedLength = ns + 2 * half + AGC_LANES;
    /* the block's gains, one trace after another; rows apart by a little more than a trace,
     * so the rows read together below don't share cache sets */
    const Py_ssize_t blockStride = (ns + 15) / 16 * 16 + 16;
    float *samples = malloc((size_t)ns * sizeof(float));
    float *padded = calloc((size_t)paddedLength, sizeof(float));
    float *sums = malloc((size_t)ns * sizeof(float));
    float *windowLengths = malloc((size_t)ns * sizeof(float));
    float *block = malloc((size_t)blockStride * AGC_TRACES_PER_BLOCK * sizeof(float));
    if (!samples || !padded || !sums || !windowLengths || !block)
        abort(); /* a few hundred KiB per thread */
    /* how many samples SU divides each window's sum by */
    const Py_ssize_t rampOffStart = ns - half;
    for (Py_ssize_t sample = 0; sample < ns; ++sample) {
        if (sample < half)
            windowLengths[sample] = (float)(half + sample);
        else if (sample < rampOffStart)
            windowLengths[sample] = (float)(2 * half);
        else
            windowLengths[sample] = (float)(2 * half - 1 - (sample - rampOffStart));
    }

    for (Py_ssize_t firstTrace = begin; firstTrace < end; firstTrace += AGC_TRACES_PER_BLOCK) {
        Py_ssize_t blockTraces = end - firstTrace < AGC_TRACES_PER_BLOCK ? end - firstTrace : AGC_TRACES_PER_BLOCK;
        for (Py_ssize_t blockTrace = 0; blockTrace < blockTraces; ++blockTrace) {
            loadTrace(c, firstTrace + blockTrace, samples);
            float *squares = padded + half;
            for (Py_ssize_t sample = 0; sample < ns; ++sample)
                squares[sample] = samples[sample] * samples[sample];
            float *gained = block + blockTrace * blockStride;
            if (gaussian) {
                sumWeightedWindows(padded, ns, half, c->weights, sums);
                divideByRoots(samples, sums, gained, ns);
            } else {
                sumWindows(padded, ns, half, sums);
                gainByMeanSquares(samples, sums, windowLengths, gained, ns, half);
            }
        }
        /* rows of the block into the sample-major output: each row reads the block's traces
         * one sample further (lines that stay in cache) and writes one contiguous run */
        for (Py_ssize_t sample = 0; sample < ns; ++sample) {
            float *row = c->output + sample * c->numberTraces + firstTrace;
            for (Py_ssize_t blockTrace = 0; blockTrace < blockTraces; ++blockTrace)
                row[blockTrace] = block[blockTrace * blockStride + sample];
        }
    }
    free(samples);
    free(padded);
    free(sums);
    free(windowLengths);
    free(block);
}

static void agcBoxRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread) { agcRange(argument, begin, end, 0); }
static void agcGaussianRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread) { agcRange(argument, begin, end, 1); }

static PyObject *runAGC(PyObject *args, int gaussian)
{
    PyObject *inputObject, *outputObject, *weightsObject = NULL;
    Py_ssize_t numberSamples, numberTraces, halfWindow;
    int traceMajor;
    if (gaussian) {
        if (!PyArg_ParseTuple(args, "OOnnpnO", &inputObject, &outputObject, &numberSamples, &numberTraces, &traceMajor, &halfWindow, &weightsObject))
            return NULL;
    } else if (!PyArg_ParseTuple(args, "OOnnpn", &inputObject, &outputObject, &numberSamples, &numberTraces, &traceMajor, &halfWindow)) {
        return NULL;
    }
    NativeBuffer input, output, weights = {.acquired = 0};
    if (acquireBuffer(inputObject, &input, "f", 0) < 0)
        return NULL;
    if (acquireBuffer(outputObject, &output, "f", 1) < 0) {
        releaseBuffer(&input);
        return NULL;
    }
    if (gaussian && acquireBuffer(weightsObject, &weights, "f", 0) < 0) {
        releaseBuffer(&input);
        releaseBuffer(&output);
        return NULL;
    }
    if (input.count != numberSamples * numberTraces || output.count != input.count || halfWindow < 1
        || 2 * halfWindow > numberSamples || (gaussian && weights.count < halfWindow)) {
        PyErr_SetString(PyExc_ValueError, "agc: sizes do not match");
    } else {
        AGCContext context = {input.view.buf, output.view.buf, numberSamples, numberTraces, traceMajor, halfWindow,
                              gaussian ? weights.view.buf : NULL};
        /* work per trace grows with the window */
        Py_ssize_t workPerTrace = numberSamples * (2 * halfWindow + 1);
        Py_ssize_t minimum = (1 << 20) / (workPerTrace > 0 ? workPerTrace : 1);
        Py_BEGIN_ALLOW_THREADS
        parallelFor(numberTraces, minimum > 0 ? minimum : 1, gaussian ? agcGaussianRange : agcBoxRange, &context);
        Py_END_ALLOW_THREADS
    }
    releaseBuffer(&input);
    releaseBuffer(&output);
    releaseBuffer(&weights);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}

/* agc(input, output, numberSamples, numberTraces, traceMajor, halfWindow) */
PyObject *native_agc(PyObject *Py_UNUSED(self), PyObject *args) { return runAGC(args, 0); }

/* gagc(input, output, numberSamples, numberTraces, traceMajor, halfWindow, weights) */
PyObject *native_gagc(PyObject *Py_UNUSED(self), PyObject *args) { return runAGC(args, 1); }
