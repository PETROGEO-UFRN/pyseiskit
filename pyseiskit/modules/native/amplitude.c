/* Amplitude kernels: clipping, order statistics of magnitudes, per-trace statistics for the
 * normalizations, and applying a per-trace or global scale, as numpy computed them. */
#include "native.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MINIMUM_ITEMS_PER_THREAD (1 << 18)

/* ------------------------------------------------------------------------- clip ----- */

typedef struct {
    const float *input;
    void *output;
    int outputIsDouble;
    double lower, upper;
} ClipContext;

/* numpy's clip loop: a NaN limit gives that limit (the lower one first) everywhere; otherwise
 * a NaN sample stays NaN, and the others are raised to the lower limit, then lowered to the
 * upper one, each only when strictly beyond it (a sample equal to a zero limit keeps its own
 * zero sign; with lower > upper, everything becomes upper) */
#define CLIP(x, lower, upper) (isnan(x) ? (x) : ((x) < (lower) ? (lower) : (x)) > (upper) ? (upper) : ((x) < (lower) ? (lower) : (x)))

NATIVE_MULTIVERSION
static void clipToFloat(const float *in, float *out, Py_ssize_t count, float lower, float upper)
{
    if (isnan(lower) || isnan(upper)) {
        const float limit = isnan(lower) ? lower : upper;
        for (Py_ssize_t i = 0; i < count; ++i)
            out[i] = limit;
        return;
    }
    for (Py_ssize_t i = 0; i < count; ++i) {
        float value = in[i];
        out[i] = CLIP(value, lower, upper);
    }
}

NATIVE_MULTIVERSION
static void clipToDouble(const float *in, double *out, Py_ssize_t count, double lower, double upper)
{
    if (isnan(lower) || isnan(upper)) {
        const double limit = isnan(lower) ? lower : upper;
        for (Py_ssize_t i = 0; i < count; ++i)
            out[i] = limit;
        return;
    }
    for (Py_ssize_t i = 0; i < count; ++i) {
        double value = (double)in[i];
        out[i] = CLIP(value, lower, upper);
    }
}

static void clipRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    const ClipContext *c = (const ClipContext *)argument;
    if (c->outputIsDouble)
        clipToDouble(c->input + begin, (double *)c->output + begin, end - begin, c->lower, c->upper);
    else
        clipToFloat(c->input + begin, (float *)c->output + begin, end - begin, (float)c->lower, (float)c->upper);
}

/* clip(input, output, lower, upper): float32 input, float32 or float64 output (same layout);
 * for a float32 output the limits must be float32 values */
PyObject *native_clip(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *inputObject, *outputObject;
    double lower, upper;
    if (!PyArg_ParseTuple(args, "OOdd", &inputObject, &outputObject, &lower, &upper))
        return NULL;
    NativeBuffer input, output;
    if (acquireBuffer(inputObject, &input, "f", 0) < 0)
        return NULL;
    int outputIsDouble = 1;
    if (acquireBuffer(outputObject, &output, "d", 1) < 0) {
        PyErr_Clear();
        outputIsDouble = 0;
        if (acquireBuffer(outputObject, &output, "f", 1) < 0) {
            releaseBuffer(&input);
            return NULL;
        }
    }
    if (input.count != output.count) {
        PyErr_SetString(PyExc_ValueError, "clip: sizes do not match");
    } else {
        ClipContext context = {input.view.buf, output.view.buf, outputIsDouble, lower, upper};
        Py_BEGIN_ALLOW_THREADS
        parallelFor(input.count, MINIMUM_ITEMS_PER_THREAD, clipRange, &context);
        Py_END_ALLOW_THREADS
    }
    releaseBuffer(&input);
    releaseBuffer(&output);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}

/* ------------------------------------------------- order statistics of magnitudes ----- */

/* The magnitude's bits order magnitudes as the floats do (sign bit cleared, so +0 and -0 are
 * the same key, as they are the same magnitude). Above 0x7f800000 (inf) are NaNs. */
#define MAGNITUDE_MASK 0x7fffffffu
#define INFINITY_KEY 0x7f800000u
/* the selection's first digit: the 11 highest of the keys' 31 bits (exponent and 2 bits of
 * mantissa), so each bucket spans magnitudes within a factor of 1.25 */
#define BUCKET_SHIFT 20
#define BUCKETS (1u << 11)
/* copies of each thread's histogram, filled in turn: consecutive equal keys (e.g. zeros)
 * don't wait on each other's increments */
#define HISTOGRAM_COPIES 4

typedef struct {
    const uint32_t *keys;
    uint64_t *histograms; /* BUCKETS per thread (the copies added up) */
    uint32_t *largest;    /* per thread: largest key, to find NaNs */
} HistogramContext;

static void histogramRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    const HistogramContext *c = (const HistogramContext *)argument;
    uint32_t *copies = calloc((size_t)HISTOGRAM_COPIES * BUCKETS, sizeof(uint32_t));
    if (copies == NULL)
        abort();
    const uint32_t *keys = c->keys;
    uint64_t *histogram = c->histograms + (size_t)thread * BUCKETS;
    uint32_t largest = 0;
    Py_ssize_t i = begin;
    while (i < end) {
        /* 32-bit counts: flushed before they can overflow */
        Py_ssize_t chunkEnd = end - i > (1 << 30) ? i + (1 << 30) : end;
        for (; i + HISTOGRAM_COPIES <= chunkEnd; i += HISTOGRAM_COPIES) {
            for (int copy = 0; copy < HISTOGRAM_COPIES; ++copy) {
                uint32_t key = keys[i + copy] & MAGNITUDE_MASK;
                largest = key > largest ? key : largest;
                ++copies[copy * BUCKETS + (key >> BUCKET_SHIFT)];
            }
        }
        for (; i < chunkEnd; ++i) {
            uint32_t key = keys[i] & MAGNITUDE_MASK;
            largest = key > largest ? key : largest;
            ++copies[key >> BUCKET_SHIFT];
        }
        for (int copy = 0; copy < HISTOGRAM_COPIES; ++copy) {
            for (uint32_t bucket = 0; bucket < BUCKETS; ++bucket) {
                histogram[bucket] += copies[copy * BUCKETS + bucket];
                copies[copy * BUCKETS + bucket] = 0;
            }
        }
    }
    c->largest[thread] = largest;
    free(copies);
}

typedef struct {
    const uint32_t *keys;
    uint32_t bucket;
    float *candidates;
    const uint64_t *offsets; /* per thread: where its candidates go */
} GatherContext;

static void gatherRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    const GatherContext *c = (const GatherContext *)argument;
    float *out = c->candidates + c->offsets[thread];
    const uint32_t *keys = c->keys;
    const uint32_t bucket = c->bucket;
    for (Py_ssize_t i = begin; i < end; ++i) {
        uint32_t key = keys[i] & MAGNITUDE_MASK;
        if ((key >> BUCKET_SHIFT) == bucket) {
            memcpy(out, &key, sizeof(float));
            ++out;
        }
    }
}

/* absoluteOrderStatistics(input, ranks) -> list of float magnitudes, or None when the input holds a
 * NaN. The magnitudes |x| at the given ranks (0-based) of the sorted magnitudes: what
 * np.partition(np.abs(x).ravel(), ranks) leaves at those positions. A counting pass over the
 * highest bits of the magnitudes finds the bucket of each rank; the bucket's magnitudes are
 * gathered and the rank selected among them. */
PyObject *native_absoluteOrderStatistics(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *inputObject, *ranksObject;
    if (!PyArg_ParseTuple(args, "OO", &inputObject, &ranksObject))
        return NULL;
    PyObject *ranksSequence = PySequence_Fast(ranksObject, "ranks must be a sequence");
    if (ranksSequence == NULL)
        return NULL;
    Py_ssize_t rankCount = PySequence_Fast_GET_SIZE(ranksSequence);
    NativeBuffer input;
    if (acquireBuffer(inputObject, &input, "f", 0) < 0) {
        Py_DECREF(ranksSequence);
        return NULL;
    }
    uint64_t *ranks = malloc((size_t)(rankCount > 0 ? rankCount : 1) * sizeof(uint64_t));
    for (Py_ssize_t r = 0; ranks && r < rankCount; ++r) {
        long long rank = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(ranksSequence, r));
        if (rank < 0 || rank >= input.count) {
            if (!PyErr_Occurred())
                PyErr_SetString(PyExc_ValueError, "rank out of range");
            break;
        }
        ranks[r] = (uint64_t)rank;
    }
    Py_DECREF(ranksSequence);
    if (ranks == NULL)
        PyErr_NoMemory();
    if (PyErr_Occurred()) {
        free(ranks);
        releaseBuffer(&input);
        return NULL;
    }

    int threads = countThreads(input.count, MINIMUM_ITEMS_PER_THREAD);
    uint64_t *histograms = calloc((size_t)threads * BUCKETS, sizeof(uint64_t));
    uint64_t *counts = calloc(BUCKETS, sizeof(uint64_t));
    uint64_t *offsets = calloc((size_t)threads, sizeof(uint64_t));
    uint32_t *largest = calloc((size_t)threads, sizeof(uint32_t));
    float *results = calloc((size_t)(rankCount > 0 ? rankCount : 1), sizeof(float));
    float *candidates = NULL;
    uint32_t gatheredBucket = BUCKETS; /* none yet */
    int anyNaN = 0, failed = 0;
    if (!histograms || !counts || !offsets || !largest || !results) {
        PyErr_NoMemory();
    } else {
        Py_BEGIN_ALLOW_THREADS
        HistogramContext histogramContext = {input.view.buf, histograms, largest};
        parallelFor(input.count, MINIMUM_ITEMS_PER_THREAD, histogramRange, &histogramContext);
        for (int thread = 0; thread < threads; ++thread) {
            anyNaN |= largest[thread] > INFINITY_KEY;
            for (uint32_t bucket = 0; bucket < BUCKETS; ++bucket)
                counts[bucket] += histograms[(size_t)thread * BUCKETS + bucket];
        }
        for (Py_ssize_t r = 0; r < rankCount && !anyNaN && !failed; ++r) {
            uint32_t bucket = 0;
            uint64_t before = 0;
            while (bucket + 1 < BUCKETS && before + counts[bucket] <= ranks[r]) {
                before += counts[bucket];
                ++bucket;
            }
            if (bucket != gatheredBucket) {
                /* the bucket's magnitudes, each thread's at the offset its counts give */
                free(candidates);
                candidates = malloc((size_t)(counts[bucket] > 0 ? counts[bucket] : 1) * sizeof(float));
                if (candidates == NULL) {
                    failed = 1;
                    break;
                }
                uint64_t offset = 0;
                for (int thread = 0; thread < threads; ++thread) {
                    offsets[thread] = offset;
                    offset += histograms[(size_t)thread * BUCKETS + bucket];
                }
                GatherContext gatherContext = {input.view.buf, bucket, candidates, offsets};
                parallelFor(input.count, MINIMUM_ITEMS_PER_THREAD, gatherRange, &gatherContext);
                gatheredBucket = bucket;
            }
            /* (selections in the same bucket only move values around: the set stays the same) */
            Py_ssize_t rank = (Py_ssize_t)(ranks[r] - before);
            selectKth(candidates, (Py_ssize_t)counts[bucket], rank);
            results[r] = candidates[rank];
        }
        Py_END_ALLOW_THREADS
    }
    PyObject *values = NULL;
    if (failed) {
        PyErr_NoMemory();
    } else if (!PyErr_Occurred()) {
        if (anyNaN) {
            values = Py_NewRef(Py_None);
        } else {
            values = PyList_New(rankCount);
            for (Py_ssize_t r = 0; values && r < rankCount; ++r)
                PyList_SET_ITEM(values, r, PyFloat_FromDouble((double)results[r]));
        }
    }
    free(histograms);
    free(counts);
    free(offsets);
    free(largest);
    free(results);
    free(candidates);
    free(ranks);
    releaseBuffer(&input);
    return values;
}

/* ----------------------------------------------------------- largest magnitude ----- */

typedef struct {
    const float *input;
    float *partial; /* per thread */
    int threads;
    Py_ssize_t count;
} MaxContext;

/* np.max(np.abs(x)), NaN-propagating: magnitudes' bits order as the magnitudes, and NaNs'
 * bits are above infinity's, so an integer maximum finds both (and vectorizes) */
NATIVE_MULTIVERSION
static uint32_t largestMagnitudeKey(const uint32_t *keys, Py_ssize_t count)
{
    uint32_t largest = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        uint32_t key = keys[i] & MAGNITUDE_MASK;
        largest = key > largest ? key : largest;
    }
    return largest;
}

static float largestMagnitude(const float *in, Py_ssize_t count)
{
    uint32_t largest = largestMagnitudeKey((const uint32_t *)in, count);
    float magnitude;
    memcpy(&magnitude, &largest, sizeof(float));
    return largest > INFINITY_KEY ? NAN : magnitude;
}

static void maxRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    MaxContext *c = (MaxContext *)argument;
    c->partial[thread] = largestMagnitude(c->input + begin, end - begin);
}

/* absoluteMax(input) -> float: np.max(np.abs(x)) of a float32 array (NaN if it holds one) */
PyObject *native_absoluteMax(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *inputObject;
    if (!PyArg_ParseTuple(args, "O", &inputObject))
        return NULL;
    NativeBuffer input;
    if (acquireBuffer(inputObject, &input, "f", 0) < 0)
        return NULL;
    float partial[256];
    int threads = countThreads(input.count, MINIMUM_ITEMS_PER_THREAD);
    float largest = 0.0f;
    MaxContext context = {input.view.buf, partial, threads, input.count};
    Py_BEGIN_ALLOW_THREADS
    parallelFor(input.count, MINIMUM_ITEMS_PER_THREAD, maxRange, &context);
    for (int thread = 0; thread < threads && input.count > 0; ++thread) {
        if (isnan(partial[thread]))
            largest = NAN;
        else if (!isnan(largest) && partial[thread] > largest)
            largest = partial[thread];
    }
    Py_END_ALLOW_THREADS
    releaseBuffer(&input);
    return PyFloat_FromDouble((double)largest);
}

/* ---------------------------------------------------------------- rescale ----- */

typedef struct {
    const float *input;
    float *output;
    float divisor, multiplier;
    int multiply;
} RescaleContext;

NATIVE_MULTIVERSION
static void rescaleRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    const RescaleContext *c = (const RescaleContext *)argument;
    const float *in = c->input;
    float *out = c->output;
    const float divisor = c->divisor, multiplier = c->multiplier;
    if (c->multiply) {
        for (Py_ssize_t i = begin; i < end; ++i) {
            float normalized = in[i] / divisor;
            out[i] = normalized * multiplier;
        }
    } else {
        for (Py_ssize_t i = begin; i < end; ++i)
            out[i] = in[i] / divisor;
    }
}

/* rescale(input, output, divisor, multiplier, multiply): output = input / divisor (* multiplier),
 * in float32, rounding after each operation as numpy */
PyObject *native_rescale(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *inputObject, *outputObject;
    double divisor, multiplier;
    int multiply;
    if (!PyArg_ParseTuple(args, "OOddp", &inputObject, &outputObject, &divisor, &multiplier, &multiply))
        return NULL;
    NativeBuffer input, output;
    if (acquireBuffer(inputObject, &input, "f", 0) < 0)
        return NULL;
    if (acquireBuffer(outputObject, &output, "f", 1) < 0) {
        releaseBuffer(&input);
        return NULL;
    }
    if (input.count != output.count) {
        PyErr_SetString(PyExc_ValueError, "rescale: sizes do not match");
    } else {
        RescaleContext context = {input.view.buf, output.view.buf, (float)divisor, (float)multiplier, multiply};
        Py_BEGIN_ALLOW_THREADS
        parallelFor(input.count, MINIMUM_ITEMS_PER_THREAD, rescaleRange, &context);
        Py_END_ALLOW_THREADS
    }
    releaseBuffer(&input);
    releaseBuffer(&output);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}
