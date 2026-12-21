/* Per-trace statistics for the normalizations, and applying one value per trace. */
#include "native.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MINIMUM_ITEMS_PER_THREAD (1 << 18)
/* numpy's pairwise summation: blocks up to this size are summed with 8 accumulators */
#define PAIRWISE_BLOCK 128

enum { STATISTIC_MAX_MAGNITUDE = 0, STATISTIC_MEAN_SQUARE = 1, STATISTIC_MEDIAN_MAGNITUDE = 2, STATISTIC_MEDIAN = 3 };
enum { APPLY_DIVIDE = 0, APPLY_SUBTRACT = 1 };

/* numpy's float32 pairwise sum (FLOAT_pairwise_sum), the order np.add.reduce adds a
 * contiguous axis in; ADD is a plain or an ordered add (see orderedAddFloat) */
#define PAIRWISE_SUM(name, ADD)                                                                        \
    static float name(const float *values, Py_ssize_t count)                                           \
    {                                                                                                  \
        if (count < 8) {                                                                               \
            float sum = 0.0f;                                                                          \
            for (Py_ssize_t i = 0; i < count; ++i)                                                     \
                sum = ADD(sum, values[i]);                                                             \
            return sum;                                                                                \
        }                                                                                              \
        if (count <= PAIRWISE_BLOCK) {                                                                 \
            float r[8];                                                                                \
            for (int j = 0; j < 8; ++j)                                                                \
                r[j] = values[j];                                                                      \
            Py_ssize_t i;                                                                              \
            for (i = 8; i < count - (count % 8); i += 8)                                               \
                for (int j = 0; j < 8; ++j)                                                            \
                    r[j] = ADD(r[j], values[i + j]);                                                   \
            float sum = ADD(ADD(ADD(r[0], r[1]), ADD(r[2], r[3])), ADD(ADD(r[4], r[5]), ADD(r[6], r[7]))); \
            for (; i < count; ++i)                                                                     \
                sum = ADD(sum, values[i]);                                                             \
            return sum;                                                                                \
        }                                                                                              \
        Py_ssize_t half = count / 2;                                                                   \
        half -= half % 8;                                                                              \
        return ADD(name(values, half), name(values + half, count - half));                             \
    }

#define PLAIN_ADD(a, b) ((a) + (b))
PAIRWISE_SUM(pairwiseSum, PLAIN_ADD)
PAIRWISE_SUM(orderedPairwiseSum, orderedAddFloat)

#define MAGNITUDE_MASK 0x7fffffffu
#define INFINITY_KEY 0x7f800000u

/* largest[i] = max(largest[i], magnitude key of row[i]) (see largestMagnitude) */
NATIVE_MULTIVERSION
static void maximumKeys(const uint32_t *row, uint32_t *largest, Py_ssize_t count)
{
    for (Py_ssize_t i = 0; i < count; ++i) {
        uint32_t key = row[i] & MAGNITUDE_MASK;
        largest[i] = key > largest[i] ? key : largest[i];
    }
}

/* np.max(np.abs(x)) of one trace, NaN if it holds one: an integer maximum of the bits */
NATIVE_MULTIVERSION
static float largestMagnitude(const float *samples, Py_ssize_t count)
{
    uint32_t largest = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        uint32_t key = ((const uint32_t *)samples)[i] & MAGNITUDE_MASK;
        largest = key > largest ? key : largest;
    }
    float magnitude;
    memcpy(&magnitude, &largest, sizeof(float));
    return largest > INFINITY_KEY ? NAN : magnitude;
}

typedef struct {
    const float *input;
    float *statistics;
    unsigned char *needsNumpy;
    Py_ssize_t numberSamples, numberTraces;
    int traceMajor, kind;
} StatisticsContext;

/* ---- medians by radix selection on order keys ----
 * A float's order key is an unsigned integer that sorts as the float does (NaNs aside):
 * the magnitude's bits for |x|, or the bits with the sign flipped (all bits for negatives)
 * for x. The value of a given rank is then found by bucketing keys between the smallest and
 * largest, keeping only the bucket that holds the rank, until one key is left. Each pass is a
 * plain loop over the keys; the selected key is one of the samples, so its float is exact. */
#define MEDIAN_BUCKETS 1024
#define MEDIAN_SMALL 16

/* the trace's keys, their range, and whether it holds a NaN */
NATIVE_MULTIVERSION
static int orderKeys(const float *samples, uint32_t *keys, Py_ssize_t count, int magnitude, uint32_t *smallest, uint32_t *largest)
{
    uint32_t low = 0xffffffffu, high = 0;
    int nanCount = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        uint32_t bits;
        memcpy(&bits, &samples[i], sizeof(bits));
        uint32_t signMask = (uint32_t)((int32_t)bits >> 31);
        uint32_t key = magnitude ? bits & MAGNITUDE_MASK : bits ^ (signMask | 0x80000000u);
        nanCount += (bits & MAGNITUDE_MASK) > INFINITY_KEY;
        keys[i] = key;
        low = key < low ? key : low;
        high = key > high ? key : high;
    }
    *smallest = low;
    *largest = high;
    return nanCount != 0;
}

static float keyToFloat(uint32_t key, int magnitude)
{
    uint32_t bits = magnitude ? key : (key & 0x80000000u ? key ^ 0x80000000u : ~key);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

/* the key of the given rank (0 = smallest); `candidates` holds count items of scratch */
static uint32_t selectKeyRank(const uint32_t *keys, Py_ssize_t count, Py_ssize_t rank, uint32_t low, uint32_t high, uint32_t *candidates)
{
    uint32_t counts[MEDIAN_BUCKETS];
    const uint32_t *source = keys;
    for (;;) {
        if (low == high)
            return low;
        if (count <= MEDIAN_SMALL) {
            /* a few keys left: insertion sort */
            uint32_t sorted[MEDIAN_SMALL];
            for (Py_ssize_t i = 0; i < count; ++i) {
                uint32_t key = source[i];
                Py_ssize_t j = i;
                for (; j > 0 && sorted[j - 1] > key; --j)
                    sorted[j] = sorted[j - 1];
                sorted[j] = key;
            }
            return sorted[rank];
        }
        uint32_t span = high - low;
        int shift = 0;
        while ((span >> shift) >= MEDIAN_BUCKETS)
            ++shift;
        Py_ssize_t buckets = (Py_ssize_t)(span >> shift) + 1;
        memset(counts, 0, (size_t)buckets * sizeof(uint32_t));
        for (Py_ssize_t i = 0; i < count; ++i)
            ++counts[(source[i] - low) >> shift];
        Py_ssize_t bucket = 0, before = 0;
        while (before + counts[bucket] <= rank)
            before += counts[bucket++];
        rank -= before;
        /* the bucket's keys: copied once out of `keys`, then compacted in place */
        uint32_t bucketKey = (uint32_t)bucket;
        Py_ssize_t kept = 0;
        for (Py_ssize_t i = 0; i < count; ++i) {
            uint32_t key = source[i];
            candidates[kept] = key;
            kept += ((key - low) >> shift) == bucketKey;
        }
        uint32_t bucketLow = low + (bucketKey << shift);
        uint32_t bucketHigh = bucketLow + ((1u << shift) - 1u);
        bucketHigh = bucketHigh < bucketLow ? 0xffffffffu : bucketHigh; /* (the top bucket) */
        high = bucketHigh < high ? bucketHigh : high;
        low = bucketLow;
        source = candidates;
        count = kept;
    }
}

static void statisticsRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    (void)thread;
    const StatisticsContext *c = (const StatisticsContext *)argument;
    const Py_ssize_t ns = c->numberSamples, ntr = c->numberTraces;

    if (!c->traceMajor && (c->kind == STATISTIC_MAX_MAGNITUDE || c->kind == STATISTIC_MEAN_SQUARE)) {
        /* sample-major: np.max / np.add.reduce along a non-contiguous axis go row by row */
        if (c->kind == STATISTIC_MAX_MAGNITUDE) {
            /* the largest magnitude's bits (see largestMagnitude) */
            uint32_t *largest = malloc((size_t)(end - begin) * sizeof(uint32_t));
            if (largest == NULL)
                abort();
            for (Py_ssize_t trace = begin; trace < end; ++trace)
                largest[trace - begin] = 0;
            for (Py_ssize_t sample = 0; sample < ns; ++sample)
                maximumKeys((const uint32_t *)(c->input + sample * ntr) + begin, largest, end - begin);
            for (Py_ssize_t trace = begin; trace < end; ++trace) {
                float magnitude;
                memcpy(&magnitude, &largest[trace - begin], sizeof(float));
                c->statistics[trace] = largest[trace - begin] > INFINITY_KEY ? NAN : magnitude;
            }
            free(largest);
            return;
        }
        float *running = c->statistics;
        for (Py_ssize_t trace = begin; trace < end; ++trace)
            running[trace] = c->input[trace] * c->input[trace];
        for (Py_ssize_t sample = 1; sample < ns; ++sample) {
            const float *row = c->input + sample * ntr;
            for (Py_ssize_t trace = begin; trace < end; ++trace)
                running[trace] += row[trace] * row[trace];
        }
        for (Py_ssize_t trace = begin; trace < end; ++trace) {
            if (running[trace] != running[trace]) {
                /* a NaN sum: again in order, for numpy's NaN bits */
                float sum = c->input[trace] * c->input[trace];
                for (Py_ssize_t sample = 1; sample < ns; ++sample) {
                    float value = c->input[sample * ntr + trace];
                    sum = orderedAddFloat(sum, value * value);
                }
                running[trace] = sum;
            }
        }
        for (Py_ssize_t trace = begin; trace < end; ++trace)
            running[trace] = (float)((double)running[trace] / (double)ns);
        return;
    }

    float *values = malloc((size_t)(ns > 0 ? ns : 1) * sizeof(float));
    uint32_t *keys = malloc((size_t)(ns > 0 ? ns : 1) * sizeof(uint32_t));
    uint32_t *candidates = malloc((size_t)(ns > 0 ? ns : 1) * sizeof(uint32_t));
    if (values == NULL || keys == NULL || candidates == NULL)
        abort();
    for (Py_ssize_t trace = begin; trace < end; ++trace) {
        const float *samples;
        if (c->traceMajor) {
            samples = c->input + trace * ns;
        } else {
            for (Py_ssize_t sample = 0; sample < ns; ++sample)
                values[sample] = c->input[sample * ntr + trace];
            samples = values;
        }
        float statistic = 0.0f;
        unsigned char needsNumpy = 0;
        if (c->kind == STATISTIC_MAX_MAGNITUDE) {
            statistic = largestMagnitude(samples, ns);
        } else if (c->kind == STATISTIC_MEAN_SQUARE) {
            /* np.mean(np.square(x), axis=0): float32 squares, pairwise sum, divided in double */
            for (Py_ssize_t sample = 0; sample < ns; ++sample)
                values[sample] = samples[sample] * samples[sample];
            float sum = 0.0f + pairwiseSum(values, ns);
            if (sum != sum)
                sum = orderedAddFloat(0.0f, orderedPairwiseSum(values, ns)); /* NaN bits as numpy's */
            statistic = (float)((double)sum / (double)ns);
        } else {
            /* np.median: the middle order statistic, or the mean of the two middle ones */
            const int magnitude = c->kind == STATISTIC_MEDIAN_MAGNITUDE;
            uint32_t low, high;
            int nan = orderKeys(samples, keys, ns, magnitude, &low, &high);
            Py_ssize_t middle = ns / 2;
            if (nan || ns == 0) {
                needsNumpy = 1;
            } else {
                float upper = keyToFloat(selectKeyRank(keys, ns, middle, low, high, candidates), magnitude);
                /* *** np.median is np.mean of the middle value(s), a sum from +0.0: a zero
                 * *** median is +0.0 whichever zeros are in the middle (adding +0.0 first changes
                 * *** nothing else) */
                if (ns % 2 == 1) {
                    statistic = 0.0f + upper;
                } else {
                    float lower = keyToFloat(selectKeyRank(keys, ns, middle - 1, low, high, candidates), magnitude);
                    /* the mean of two float32 values: float32 sum, divided by 2 in double */
                    float sum = (0.0f + lower) + upper;
                    statistic = (float)((double)sum / 2.0);
                }
            }
        }
        c->statistics[trace] = statistic;
        c->needsNumpy[trace] = needsNumpy;
    }
    free(values);
    free(keys);
    free(candidates);
}

/* traceStatistics(input, statistics, needsNumpy, numberSamples, numberTraces, traceMajor, kind):
 * one float32 value per trace; needsNumpy[trace] = 1 where the median must come from numpy */
PyObject *native_traceStatistics(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *inputObject, *statisticsObject, *needsNumpyObject;
    Py_ssize_t numberSamples, numberTraces;
    int traceMajor, kind;
    if (!PyArg_ParseTuple(args, "OOOnnpi", &inputObject, &statisticsObject, &needsNumpyObject, &numberSamples, &numberTraces, &traceMajor, &kind))
        return NULL;
    NativeBuffer input, statistics, needsNumpy;
    if (acquireBuffer(inputObject, &input, "f", 0) < 0)
        return NULL;
    if (acquireBuffer(statisticsObject, &statistics, "f", 1) < 0) {
        releaseBuffer(&input);
        return NULL;
    }
    if (acquireBuffer(needsNumpyObject, &needsNumpy, "B", 1) < 0) {
        releaseBuffer(&input);
        releaseBuffer(&statistics);
        return NULL;
    }
    if (input.count != numberSamples * numberTraces || statistics.count != numberTraces || needsNumpy.count != numberTraces
        || kind < STATISTIC_MAX_MAGNITUDE || kind > STATISTIC_MEDIAN || numberSamples < 1) {
        PyErr_SetString(PyExc_ValueError, "traceStatistics: sizes do not match");
    } else {
        memset(needsNumpy.view.buf, 0, (size_t)numberTraces);
        StatisticsContext context = {input.view.buf, statistics.view.buf, needsNumpy.view.buf, numberSamples, numberTraces, traceMajor, kind};
        Py_ssize_t perTrace = kind >= STATISTIC_MEDIAN_MAGNITUDE ? 8 * numberSamples : numberSamples;
        Py_ssize_t minimum = MINIMUM_ITEMS_PER_THREAD / (perTrace > 0 ? perTrace : 1);
        Py_BEGIN_ALLOW_THREADS
        parallelFor(numberTraces, minimum > 0 ? minimum : 1, statisticsRange, &context);
        Py_END_ALLOW_THREADS
    }
    releaseBuffer(&input);
    releaseBuffer(&statistics);
    releaseBuffer(&needsNumpy);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}

typedef struct {
    const float *input;
    float *output;
    const float *values;
    Py_ssize_t numberSamples, numberTraces;
    int traceMajor, operation;
} ApplyContext;

NATIVE_MULTIVERSION
static void applyRun(const float *in, float *out, Py_ssize_t count, float value, int operation)
{
    if (operation == APPLY_DIVIDE)
        for (Py_ssize_t i = 0; i < count; ++i)
            out[i] = in[i] / value;
    else
        for (Py_ssize_t i = 0; i < count; ++i)
            out[i] = in[i] - value;
}

NATIVE_MULTIVERSION
static void applyRow(const float *in, float *out, Py_ssize_t count, const float *values, int operation)
{
    if (operation == APPLY_DIVIDE)
        for (Py_ssize_t i = 0; i < count; ++i)
            out[i] = in[i] / values[i];
    else
        for (Py_ssize_t i = 0; i < count; ++i)
            out[i] = in[i] - values[i];
}

static void applyRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    (void)thread;
    const ApplyContext *c = (const ApplyContext *)argument;
    if (c->traceMajor) {
        for (Py_ssize_t trace = begin; trace < end; ++trace)
            applyRun(c->input + trace * c->numberSamples, c->output + trace * c->numberSamples, c->numberSamples, c->values[trace], c->operation);
    } else {
        for (Py_ssize_t sample = begin; sample < end; ++sample)
            applyRow(c->input + sample * c->numberTraces, c->output + sample * c->numberTraces, c->numberTraces, c->values, c->operation);
    }
}

/* applyPerTrace(input, output, values, numberSamples, numberTraces, traceMajor, operation):
 * output = input / values[trace] (operation 0) or input - values[trace] (1), in float32 */
PyObject *native_applyPerTrace(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *inputObject, *outputObject, *valuesObject;
    Py_ssize_t numberSamples, numberTraces;
    int traceMajor, operation;
    if (!PyArg_ParseTuple(args, "OOOnnpi", &inputObject, &outputObject, &valuesObject, &numberSamples, &numberTraces, &traceMajor, &operation))
        return NULL;
    NativeBuffer input, output, values;
    if (acquireBuffer(inputObject, &input, "f", 0) < 0)
        return NULL;
    if (acquireBuffer(outputObject, &output, "f", 1) < 0) {
        releaseBuffer(&input);
        return NULL;
    }
    if (acquireBuffer(valuesObject, &values, "f", 0) < 0) {
        releaseBuffer(&input);
        releaseBuffer(&output);
        return NULL;
    }
    if (input.count != numberSamples * numberTraces || output.count != input.count || values.count != numberTraces) {
        PyErr_SetString(PyExc_ValueError, "applyPerTrace: sizes do not match");
    } else {
        ApplyContext context = {input.view.buf, output.view.buf, values.view.buf, numberSamples, numberTraces, traceMajor, operation};
        Py_ssize_t items = traceMajor ? numberTraces : numberSamples;
        Py_ssize_t itemSize = traceMajor ? numberSamples : numberTraces;
        Py_ssize_t minimum = MINIMUM_ITEMS_PER_THREAD / (itemSize > 0 ? itemSize : 1);
        Py_BEGIN_ALLOW_THREADS
        parallelFor(items, minimum > 0 ? minimum : 1, applyRange, &context);
        Py_END_ALLOW_THREADS
    }
    releaseBuffer(&input);
    releaseBuffer(&output);
    releaseBuffer(&values);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}
