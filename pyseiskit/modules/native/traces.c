/* Stacking of adjacent traces (sustack) and muting (sumute), as numpy computed them. */
#include "native.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MINIMUM_ITEMS_PER_THREAD (1 << 18)
/* samples of one stack summed together: a work item is a stack's block of samples */
#define STACK_SAMPLES_PER_BLOCK 1024

/* ---------------------------------------------------------------------- stack ----- */

typedef struct {
    const float *input;
    Py_ssize_t numberSamples, numberTraces;
    int traceMajor;
    const int64_t *stackStarts; /* stacks + 1 boundaries: stack i is traces [starts[i], starts[i + 1]) */
    Py_ssize_t blocksPerStack;
    float *output;              /* trace-major (numpy order 'F'): samples x stacks */
    const double *divisors;     /* divisor of each non-zero count, or NULL: plain sums */
} StackContext;

NATIVE_MULTIVERSION
static void addTrace(float *sums, int32_t *counts, const float *trace, Py_ssize_t count, int countNonZero)
{
    for (Py_ssize_t i = 0; i < count; ++i)
        sums[i] += trace[i];
    if (countNonZero)
        for (Py_ssize_t i = 0; i < count; ++i)
            counts[i] += trace[i] != 0.0f;
}

static void stackRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    (void)thread;
    const StackContext *c = (const StackContext *)argument;
    const Py_ssize_t ns = c->numberSamples, ntr = c->numberTraces;
    float *sums = malloc(STACK_SAMPLES_PER_BLOCK * sizeof(float));
    float *gathered = malloc(STACK_SAMPLES_PER_BLOCK * sizeof(float));
    int32_t *counts = malloc(STACK_SAMPLES_PER_BLOCK * sizeof(int32_t));
    if (!sums || !gathered || !counts)
        abort();
    const int countNonZero = c->divisors != NULL;
    for (Py_ssize_t item = begin; item < end; ++item) {
        Py_ssize_t stack = item / c->blocksPerStack;
        Py_ssize_t firstSample = (item % c->blocksPerStack) * STACK_SAMPLES_PER_BLOCK;
        Py_ssize_t samples = ns - firstSample < STACK_SAMPLES_PER_BLOCK ? ns - firstSample : STACK_SAMPLES_PER_BLOCK;
        if (samples <= 0)
            continue;
        Py_ssize_t firstTrace = (Py_ssize_t)c->stackStarts[stack], endTrace = (Py_ssize_t)c->stackStarts[stack + 1];
        memset(counts, 0, (size_t)samples * sizeof(int32_t));
        /* the first trace, then each next one added, in order (float32 sums, as numpy) */
        for (Py_ssize_t trace = firstTrace; trace < endTrace; ++trace) {
            const float *values;
            if (c->traceMajor) {
                values = c->input + trace * ns + firstSample;
            } else {
                for (Py_ssize_t i = 0; i < samples; ++i)
                    gathered[i] = c->input[(firstSample + i) * ntr + trace];
                values = gathered;
            }
            if (trace == firstTrace) {
                memcpy(sums, values, (size_t)samples * sizeof(float));
                if (countNonZero)
                    for (Py_ssize_t i = 0; i < samples; ++i)
                        counts[i] = values[i] != 0.0f;
            } else {
                addTrace(sums, counts, values, samples, countNonZero);
            }
        }
        for (Py_ssize_t i = 0; i < samples; ++i) {
            if (sums[i] != sums[i]) {
                /* a NaN sum: again in order, for numpy's NaN bits (see orderedAddFloat) */
                Py_ssize_t sample = firstSample + i;
                float sum = c->traceMajor ? c->input[firstTrace * ns + sample] : c->input[sample * ntr + firstTrace];
                for (Py_ssize_t trace = firstTrace + 1; trace < endTrace; ++trace)
                    sum = orderedAddFloat(sum, c->traceMajor ? c->input[trace * ns + sample] : c->input[sample * ntr + trace]);
                sums[i] = sum;
            }
        }
        float *out = c->output + stack * ns + firstSample;
        if (countNonZero) {
            /* divided in double precision, then rounded to float32 */
            for (Py_ssize_t i = 0; i < samples; ++i)
                out[i] = (float)((double)sums[i] / c->divisors[counts[i]]);
        } else {
            memcpy(out, sums, (size_t)samples * sizeof(float));
        }
    }
    free(sums);
    free(gathered);
    free(counts);
}

/* stack(input, numberSamples, numberTraces, traceMajor, stackStarts, output, divisors or None) */
PyObject *native_stack(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *inputObject, *startsObject, *outputObject, *divisorsObject;
    Py_ssize_t numberSamples, numberTraces;
    int traceMajor;
    if (!PyArg_ParseTuple(args, "OnnpOOO", &inputObject, &numberSamples, &numberTraces, &traceMajor, &startsObject, &outputObject, &divisorsObject))
        return NULL;
    NativeBuffer input = {.acquired = 0}, starts = {.acquired = 0}, output = {.acquired = 0}, divisors = {.acquired = 0};
    if (acquireBuffer(inputObject, &input, "f", 0) < 0 || acquireBuffer(startsObject, &starts, "i8", 0) < 0
        || acquireBuffer(outputObject, &output, "f", 1) < 0
        || (divisorsObject != Py_None && acquireBuffer(divisorsObject, &divisors, "d", 0) < 0))
        goto done;
    Py_ssize_t stacks = starts.count - 1;
    if (input.count != numberSamples * numberTraces || stacks < 0 || output.count != numberSamples * stacks) {
        PyErr_SetString(PyExc_ValueError, "stack: sizes do not match");
        goto done;
    }
    const int64_t *boundaries = starts.view.buf;
    for (Py_ssize_t stack = 0; stack < stacks; ++stack) {
        if (boundaries[stack] < 0 || boundaries[stack] >= boundaries[stack + 1] || boundaries[stack + 1] > numberTraces
            || (divisorsObject != Py_None && boundaries[stack + 1] - boundaries[stack] >= divisors.count)) {
            PyErr_SetString(PyExc_ValueError, "stack: bad stack boundaries");
            goto done;
        }
    }
    {
        Py_ssize_t blocksPerStack = (numberSamples + STACK_SAMPLES_PER_BLOCK - 1) / STACK_SAMPLES_PER_BLOCK;
        if (blocksPerStack < 1)
            blocksPerStack = 1;
        StackContext context = {input.view.buf, numberSamples, numberTraces, traceMajor, boundaries, blocksPerStack, output.view.buf,
                                divisorsObject != Py_None ? divisors.view.buf : NULL};
        Py_ssize_t perItem = STACK_SAMPLES_PER_BLOCK * (numberTraces / (stacks > 0 ? stacks : 1) + 1);
        Py_ssize_t minimum = MINIMUM_ITEMS_PER_THREAD / perItem;
        Py_BEGIN_ALLOW_THREADS
        parallelFor(stacks * blocksPerStack, minimum > 0 ? minimum : 1, stackRange, &context);
        Py_END_ALLOW_THREADS
    }
done:
    releaseBuffer(&input);
    releaseBuffer(&starts);
    releaseBuffer(&output);
    releaseBuffer(&divisors);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}

/* ----------------------------------------------------------------------- mute ----- */

typedef struct {
    const float *input;
    float *output; /* the same layout */
    Py_ssize_t numberSamples, numberTraces;
    int traceMajor, below;
    const int64_t *mutedSamples; /* per trace */
    const float *taperWeights;
    Py_ssize_t taperSamples;
    int outputZeroed; /* the output holds +0.0 everywhere already */
} MuteContext;

/* sample s of a trace whose mute length is m: zeroed, tapered or kept, as applyMute's numpy
 * code did (above: zeros before m, the taper from m on, never at sample 0; below: zeros
 * from ns - m on, the taper before them) */
static inline float muteSample(const MuteContext *c, float value, Py_ssize_t s, int64_t m)
{
    const Py_ssize_t ns = c->numberSamples;
    if (!c->below) {
        if (s < m)
            return 0.0f;
        int64_t k = s - m;
        if (k < c->taperSamples && s > 0)
            return value * c->taperWeights[k];
        return value;
    }
    if (s >= ns - m)
        return 0.0f;
    int64_t k = ns - m - 1 - s;
    if (k < c->taperSamples && m + k > 0)
        return value * c->taperWeights[k];
    return value;
}

static void muteRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    (void)thread;
    const MuteContext *c = (const MuteContext *)argument;
    const Py_ssize_t ns = c->numberSamples, ntr = c->numberTraces;
    if (c->traceMajor) {
        for (Py_ssize_t trace = begin; trace < end; ++trace) {
            const float *in = c->input + trace * ns;
            float *out = c->output + trace * ns;
            const int64_t m = c->mutedSamples[trace];
            /* the zeros, the taper and the rest as runs */
            Py_ssize_t zeroStart, zeroEnd;
            if (!c->below) {
                zeroStart = 0;
                zeroEnd = m > 0 ? (m < ns ? (Py_ssize_t)m : ns) : 0;
            } else {
                zeroStart = ns - m > 0 ? ns - (Py_ssize_t)m : 0;
                zeroEnd = m > 0 ? ns : zeroStart;
                if (zeroStart > ns)
                    zeroStart = zeroEnd = ns;
            }
            if (zeroEnd <= zeroStart) {
                memcpy(out, in, (size_t)ns * sizeof(float));
            } else {
                /* the samples around the zeros; the zeros themselves only when the output
                 * isn't zeroed already (a fresh calloc's pages are) */
                memcpy(out, in, (size_t)zeroStart * sizeof(float));
                memcpy(out + zeroEnd, in + zeroEnd, (size_t)(ns - zeroEnd) * sizeof(float));
                if (!c->outputZeroed)
                    memset(out + zeroStart, 0, (size_t)(zeroEnd - zeroStart) * sizeof(float));
            }
            for (Py_ssize_t k = 0; k < c->taperSamples; ++k) {
                Py_ssize_t s = !c->below ? (Py_ssize_t)(m + k) : (Py_ssize_t)(ns - m - 1 - k);
                if (s >= 0 && s < ns)
                    out[s] = muteSample(c, in[s], s, m);
            }
        }
    } else {
        for (Py_ssize_t s = begin; s < end; ++s) {
            const float *in = c->input + s * ntr;
            float *out = c->output + s * ntr;
            for (Py_ssize_t trace = 0; trace < ntr; ++trace)
                out[trace] = muteSample(c, in[trace], s, c->mutedSamples[trace]);
        }
    }
}

/* mute(input, output, numberSamples, numberTraces, traceMajor, mutedSamples, taperWeights, below[, outputZeroed]) */
PyObject *native_mute(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *inputObject, *outputObject, *mutedObject, *weightsObject;
    Py_ssize_t numberSamples, numberTraces;
    int traceMajor, below, outputZeroed = 0;
    if (!PyArg_ParseTuple(args, "OOnnpOOp|p", &inputObject, &outputObject, &numberSamples, &numberTraces, &traceMajor, &mutedObject, &weightsObject, &below,
                          &outputZeroed))
        return NULL;
    NativeBuffer input = {.acquired = 0}, output = {.acquired = 0}, muted = {.acquired = 0}, weights = {.acquired = 0};
    if (acquireBuffer(inputObject, &input, "f", 0) < 0 || acquireBuffer(outputObject, &output, "f", 1) < 0
        || acquireBuffer(mutedObject, &muted, "i8", 0) < 0 || acquireBuffer(weightsObject, &weights, "f", 0) < 0)
        goto done;
    if (input.count != numberSamples * numberTraces || output.count != input.count || muted.count != numberTraces) {
        PyErr_SetString(PyExc_ValueError, "mute: sizes do not match");
        goto done;
    }
    {
        MuteContext context = {input.view.buf, output.view.buf, numberSamples, numberTraces, traceMajor, below, muted.view.buf,
                               weights.view.buf, weights.count, outputZeroed};
        Py_ssize_t items = traceMajor ? numberTraces : numberSamples;
        Py_ssize_t itemSize = traceMajor ? numberSamples : numberTraces;
        Py_ssize_t minimum = MINIMUM_ITEMS_PER_THREAD / (itemSize > 0 ? itemSize : 1);
        Py_BEGIN_ALLOW_THREADS
        parallelFor(items, minimum > 0 ? minimum : 1, muteRange, &context);
        Py_END_ALLOW_THREADS
    }
done:
    releaseBuffer(&input);
    releaseBuffer(&output);
    releaseBuffer(&muted);
    releaseBuffer(&weights);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}
