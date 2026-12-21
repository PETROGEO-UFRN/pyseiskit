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
    if (values == NULL)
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
            int nan = 0;
            for (Py_ssize_t sample = 0; sample < ns; ++sample) {
                float value = c->kind == STATISTIC_MEDIAN_MAGNITUDE ? fabsf(samples[sample]) : samples[sample];
                nan |= isnan(value);
                values[sample] = value;
            }
            Py_ssize_t middle = ns / 2;
            if (nan || ns == 0) {
                needsNumpy = 1;
            } else {
                selectKth(values, ns, middle);
                float upper = values[middle];
                if (ns % 2 == 1) {
                    /* *** a zero's sign depends on which zero numpy's partition leaves there */
                    needsNumpy = upper == 0.0f;
                    statistic = upper;
                } else {
                    float lower = values[0];
                    for (Py_ssize_t i = 1; i < middle; ++i)
                        lower = values[i] > lower ? values[i] : lower;
                    needsNumpy = upper == 0.0f || lower == 0.0f;
                    /* the mean of two float32 values: float32 sum, divided by 2 in double */
                    float sum = lower + upper;
                    statistic = (float)((double)sum / 2.0);
                }
            }
        }
        c->statistics[trace] = statistic;
        c->needsNumpy[trace] = needsNumpy;
    }
    free(values);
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
