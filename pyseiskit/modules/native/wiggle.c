/* Wiggle patches (filled lobes): each trace's polygon, built in its final order, with the
 * values the numpy version computed before sorting them into that order. */
#include "native.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const float *data;
    Py_ssize_t numberSamples, numberTraces;
    int traceMajor, negate;
    const double *times, *offsets;
    int64_t *pointsPerTrace; /* filled by the counting pass */
    const int64_t *firstPoints;
    double *amplitudes, *polygonTimes; /* 2 entries per point */
} WiggleContext;

/* the trace's samples (negated for negative lobes, as np.negative), and a 0 after them */
static void loadWiggleTrace(const WiggleContext *c, Py_ssize_t trace, float *samples)
{
    const Py_ssize_t ns = c->numberSamples, ntr = c->numberTraces;
    const float *data = c->data;
    if (c->traceMajor)
        memcpy(samples, data + trace * ns, (size_t)ns * sizeof(float));
    else
        for (Py_ssize_t sample = 0; sample < ns; ++sample)
            samples[sample] = data[sample * ntr + trace];
    if (c->negate)
        for (Py_ssize_t sample = 0; sample < ns; ++sample)
            samples[sample] = -samples[sample];
    samples[ns] = 0.0f;
}

/* (bitwise operators: no branches, the loops vectorize) */
static inline int isCrossing(float current, float next) { return ((current < 0.0f) & (next > 0.0f)) | ((current > 0.0f) & (next < 0.0f)); }

static void countRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    (void)thread;
    WiggleContext *c = (WiggleContext *)argument;
    const Py_ssize_t ns = c->numberSamples;
    float *samples = malloc((size_t)(ns + 1) * sizeof(float));
    if (samples == NULL)
        abort();
    for (Py_ssize_t trace = begin; trace < end; ++trace) {
        loadWiggleTrace(c, trace, samples);
        int32_t points = 0;
        for (Py_ssize_t sample = 0; sample < ns; ++sample)
            points += samples[sample] >= 0.0f;
        for (Py_ssize_t sample = 0; sample + 1 < ns; ++sample)
            points += isCrossing(samples[sample], samples[sample + 1]);
        c->pointsPerTrace[trace] = points;
    }
    free(samples);
}

/* the zero crossing after each sample (where there is one), linearly interpolated as the numpy
 * expression t0 + (t1 - t0) * (0 - a0) / (a1 - a0), each operation in its type */
NATIVE_MULTIVERSION
static void crossingTimes(const float *samples, const double *sampleTimes, double *times, Py_ssize_t count)
{
    for (Py_ssize_t sample = 0; sample < count; ++sample) {
        float current = samples[sample], next = samples[sample + 1];
        float difference = next - current;
        float safeDifference = difference == 0.0f ? (float)1e-10 : difference;
        double startTime = sampleTimes[sample];
        double step = orderedSubtractDouble(sampleTimes[sample + 1], startTime);
        double scaled = step * (double)(0.0f - current);
        times[sample] = orderedAddDouble(startTime, scaled / (double)safeDifference);
    }
}

static void fillRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    (void)thread;
    const WiggleContext *c = (const WiggleContext *)argument;
    const Py_ssize_t ns = c->numberSamples;
    /* a trace's points in order, at most 2 per sample: written at the next free slot whether
     * the point exists or not, the slot only kept when it does (no unpredictable branches) */
    double *times = malloc((size_t)(2 * ns + 2) * sizeof(double));
    double *wiggle = malloc((size_t)(2 * ns + 2) * sizeof(double));
    double *crossings = malloc((size_t)(ns + 1) * sizeof(double));
    float *samples = malloc((size_t)(ns + 1) * sizeof(float));
    if (!times || !wiggle || !crossings || !samples)
        abort();
    const double *sampleTimes = c->times;
    const int negate = c->negate;
    for (Py_ssize_t trace = begin; trace < end; ++trace) {
        loadWiggleTrace(c, trace, samples);
        crossingTimes(samples, sampleTimes, crossings, ns - 1);
        const double offset = c->offsets[trace];
        /* the wiggle is offset +- the amplitude: a crossing's amplitude is 0.0 */
        const double crossingWiggle = negate ? orderedSubtractDouble(offset, 0.0) : orderedAddDouble(offset, 0.0);
        int64_t point = 0;
        for (Py_ssize_t sample = 0; sample < ns; ++sample) {
            float current = samples[sample];
            double amplitude = (double)current;
            times[point] = sampleTimes[sample];
            wiggle[point] = negate ? orderedSubtractDouble(offset, amplitude) : orderedAddDouble(offset, amplitude);
            point += current >= 0.0f;
            times[point] = crossings[sample];
            wiggle[point] = crossingWiggle;
            point += (sample + 1 < ns) & isCrossing(current, samples[sample + 1]);
        }
        /* the polygon: the baseline forward through the points, then the wiggle backward */
        const int64_t points = c->pointsPerTrace[trace];
        double *outAmplitudes = c->amplitudes + 2 * c->firstPoints[trace];
        double *outTimes = c->polygonTimes + 2 * c->firstPoints[trace];
        for (int64_t i = 0; i < points; ++i) {
            outAmplitudes[i] = offset;
            outTimes[i] = times[i];
            outAmplitudes[2 * points - 1 - i] = wiggle[i];
            outTimes[2 * points - 1 - i] = times[i];
        }
    }
    free(times);
    free(wiggle);
    free(crossings);
    free(samples);
}

/* wigglePatchesCount(data, numberSamples, numberTraces, traceMajor, negate, pointsPerTrace) */
PyObject *native_wigglePatchesCount(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *dataObject, *countsObject;
    Py_ssize_t numberSamples, numberTraces;
    int traceMajor, negate;
    if (!PyArg_ParseTuple(args, "OnnppO", &dataObject, &numberSamples, &numberTraces, &traceMajor, &negate, &countsObject))
        return NULL;
    NativeBuffer data = {.acquired = 0}, counts = {.acquired = 0};
    if (acquireBuffer(dataObject, &data, "f", 0) < 0 || acquireBuffer(countsObject, &counts, "i8", 1) < 0)
        goto done;
    if (data.count != numberSamples * numberTraces || counts.count != numberTraces || numberSamples < 1) {
        PyErr_SetString(PyExc_ValueError, "wigglePatchesCount: sizes do not match");
        goto done;
    }
    {
        WiggleContext context = {data.view.buf, numberSamples, numberTraces, traceMajor, negate, NULL, NULL, counts.view.buf, NULL, NULL, NULL};
        Py_ssize_t minimum = (1 << 17) / numberSamples;
        Py_BEGIN_ALLOW_THREADS
        parallelFor(numberTraces, minimum > 0 ? minimum : 1, countRange, &context);
        Py_END_ALLOW_THREADS
    }
done:
    releaseBuffer(&data);
    releaseBuffer(&counts);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}

/* wigglePatchesFill(data, numberSamples, numberTraces, traceMajor, negate, times, offsets,
 *                   pointsPerTrace, firstPoints, amplitudes, polygonTimes) */
PyObject *native_wigglePatchesFill(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *dataObject, *timesObject, *offsetsObject, *countsObject, *firstObject, *amplitudesObject, *polygonTimesObject;
    Py_ssize_t numberSamples, numberTraces;
    int traceMajor, negate;
    if (!PyArg_ParseTuple(args, "OnnppOOOOOO", &dataObject, &numberSamples, &numberTraces, &traceMajor, &negate, &timesObject, &offsetsObject,
                          &countsObject, &firstObject, &amplitudesObject, &polygonTimesObject))
        return NULL;
    NativeBuffer data = {.acquired = 0}, times = {.acquired = 0}, offsets = {.acquired = 0}, counts = {.acquired = 0}, first = {.acquired = 0},
                 amplitudes = {.acquired = 0}, polygonTimes = {.acquired = 0};
    if (acquireBuffer(dataObject, &data, "f", 0) < 0 || acquireBuffer(timesObject, &times, "d", 0) < 0
        || acquireBuffer(offsetsObject, &offsets, "d", 0) < 0 || acquireBuffer(countsObject, &counts, "i8", 0) < 0
        || acquireBuffer(firstObject, &first, "i8", 0) < 0 || acquireBuffer(amplitudesObject, &amplitudes, "d", 1) < 0
        || acquireBuffer(polygonTimesObject, &polygonTimes, "d", 1) < 0)
        goto done;
    {
        const int64_t *pointCounts = counts.view.buf, *firstPoints = first.view.buf;
        int64_t total = numberTraces > 0 ? firstPoints[numberTraces - 1] + pointCounts[numberTraces - 1] : 0;
        if (data.count != numberSamples * numberTraces || times.count != numberSamples || offsets.count < numberTraces
            || counts.count != numberTraces || first.count != numberTraces || amplitudes.count != 2 * total || polygonTimes.count != 2 * total
            || numberSamples < 1) {
            PyErr_SetString(PyExc_ValueError, "wigglePatchesFill: sizes do not match");
            goto done;
        }
        WiggleContext context = {data.view.buf, numberSamples, numberTraces, traceMajor, negate, times.view.buf, offsets.view.buf,
                                 counts.view.buf, firstPoints, amplitudes.view.buf, polygonTimes.view.buf};
        Py_ssize_t minimum = (1 << 17) / numberSamples;
        Py_BEGIN_ALLOW_THREADS
        parallelFor(numberTraces, minimum > 0 ? minimum : 1, fillRange, &context);
        Py_END_ALLOW_THREADS
    }
done:
    releaseBuffer(&data);
    releaseBuffer(&times);
    releaseBuffer(&offsets);
    releaseBuffer(&counts);
    releaseBuffer(&first);
    releaseBuffer(&amplitudes);
    releaseBuffer(&polygonTimes);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}
