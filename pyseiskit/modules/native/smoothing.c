/* Moving-average smoothing of a velocity model: scipy.ndimage.convolve1d box sums along time,
 * then along CDPs (mode 'constant', cval 0), divided by the counts of samples inside the
 * model, as the numpy/scipy code computed them. */
#include "native.h"

#include <stdlib.h>
#include <string.h>

#define MINIMUM_ITEMS_PER_THREAD (1 << 16)
#define SMOOTH_LANES 32

/* ndimage's symmetric-filter loop with weights of 1: sum[i] = x[i] * 1, then for distances
 * from the widest in, sum += (x[i - d] + x[i + d]) * 1, in double precision. `padded` holds
 * `half` zeros, the line, and `half + SMOOTH_LANES` zeros (the cval). */
NATIVE_MULTIVERSION
static void boxSumLine(const double *padded, Py_ssize_t length, Py_ssize_t half, float *sums, Py_ssize_t sumStride)
{
    for (Py_ssize_t first = 0; first < length; first += SMOOTH_LANES) {
        double accumulators[SMOOTH_LANES];
        const double *center = padded + half + first;
        for (int lane = 0; lane < SMOOTH_LANES; ++lane)
            accumulators[lane] = center[lane] * 1.0;
        for (Py_ssize_t distance = half; distance >= 1; --distance) {
            const double *before = center - distance, *after = center + distance;
            for (int lane = 0; lane < SMOOTH_LANES; ++lane) {
                double pair = before[lane] + after[lane];
                accumulators[lane] += pair * 1.0;
            }
        }
        Py_ssize_t lanes = length - first < SMOOTH_LANES ? length - first : SMOOTH_LANES;
        for (Py_ssize_t lane = 0; lane < lanes; ++lane) {
            double sum = accumulators[lane];
            if (sum != sum) {
                /* *** a NaN sum: added again in ndimage's operand order, for its NaN bits (see
                 * *** orderedAddDouble); sums of numbers are the same in any operand order */
                sum = center[lane] * 1.0;
                for (Py_ssize_t distance = half; distance >= 1; --distance)
                    sum = orderedAddDouble(sum, orderedAddDouble(center[lane - distance], center[lane + distance]) * 1.0);
            }
            sums[(first + lane) * sumStride] = (float)sum;
        }
    }
}

typedef struct {
    const float *input;
    Py_ssize_t numberSamples, numberCdps;
    int traceMajor;
    Py_ssize_t halfTime, halfCdps;
    float *timeSums; /* sample-major (order 'C') */
    float *output;   /* sample-major (order 'C') */
} SmoothContext;

/* pass 1: box sums along time, one CDP column at a time */
static void timePassRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    (void)thread;
    const SmoothContext *c = (const SmoothContext *)argument;
    const Py_ssize_t ns = c->numberSamples, nc = c->numberCdps, half = c->halfTime;
    double *padded = calloc((size_t)(ns + 2 * half + SMOOTH_LANES), sizeof(double));
    if (padded == NULL)
        abort();
    for (Py_ssize_t cdp = begin; cdp < end; ++cdp) {
        for (Py_ssize_t sample = 0; sample < ns; ++sample)
            padded[half + sample] = (double)(c->traceMajor ? c->input[cdp * ns + sample] : c->input[sample * nc + cdp]);
        boxSumLine(padded, ns, half, c->timeSums + cdp, nc);
    }
    free(padded);
}

/* pass 2: box sums along CDPs, one time row at a time, divided by the count of model samples
 * in the box (the same box sums of an all-ones model: exact integers) */
static void cdpPassRange(void *argument, Py_ssize_t begin, Py_ssize_t end, int thread)
{
    (void)thread;
    const SmoothContext *c = (const SmoothContext *)argument;
    const Py_ssize_t ns = c->numberSamples, nc = c->numberCdps, half = c->halfCdps;
    double *padded = calloc((size_t)(nc + 2 * half + SMOOTH_LANES), sizeof(double));
    if (padded == NULL)
        abort();
    for (Py_ssize_t sample = begin; sample < end; ++sample) {
        const float *row = c->timeSums + sample * nc;
        float *out = c->output + sample * nc;
        for (Py_ssize_t cdp = 0; cdp < nc; ++cdp)
            padded[half + cdp] = (double)row[cdp];
        boxSumLine(padded, nc, half, out, 1);
        /* samples of the time box inside the model, times CDPs of the CDP box inside it */
        Py_ssize_t timeLow = sample - c->halfTime < 0 ? 0 : sample - c->halfTime;
        Py_ssize_t timeHigh = sample + c->halfTime > ns - 1 ? ns - 1 : sample + c->halfTime;
        float timeCount = (float)(timeHigh - timeLow + 1);
        for (Py_ssize_t cdp = 0; cdp < nc; ++cdp) {
            Py_ssize_t cdpLow = cdp - half < 0 ? 0 : cdp - half;
            Py_ssize_t cdpHigh = cdp + half > nc - 1 ? nc - 1 : cdp + half;
            float count = (float)((double)timeCount * (double)(cdpHigh - cdpLow + 1));
            out[cdp] = out[cdp] / count;
        }
    }
    free(padded);
}

/* boxSmooth(input, output, numberSamples, numberCdps, traceMajor, halfTime, halfCdps):
 * output (float32, order 'C') = box sums / box counts */
PyObject *native_boxSmooth(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *inputObject, *outputObject;
    Py_ssize_t numberSamples, numberCdps, halfTime, halfCdps;
    int traceMajor;
    if (!PyArg_ParseTuple(args, "OOnnpnn", &inputObject, &outputObject, &numberSamples, &numberCdps, &traceMajor, &halfTime, &halfCdps))
        return NULL;
    NativeBuffer input, output;
    if (acquireBuffer(inputObject, &input, "f", 0) < 0)
        return NULL;
    if (acquireBuffer(outputObject, &output, "f", 1) < 0) {
        releaseBuffer(&input);
        return NULL;
    }
    float *timeSums = NULL;
    if (input.count != numberSamples * numberCdps || output.count != input.count || halfTime < 0 || halfCdps < 0) {
        PyErr_SetString(PyExc_ValueError, "boxSmooth: sizes do not match");
    } else if ((timeSums = malloc((size_t)(input.count > 0 ? input.count : 1) * sizeof(float))) == NULL) {
        PyErr_NoMemory();
    } else {
        SmoothContext context = {input.view.buf, numberSamples, numberCdps, traceMajor, halfTime, halfCdps, timeSums, output.view.buf};
        Py_ssize_t perColumn = numberSamples * (halfTime + 1);
        Py_ssize_t perRow = numberCdps * (halfCdps + 1);
        Py_ssize_t minimumColumns = MINIMUM_ITEMS_PER_THREAD / (perColumn > 0 ? perColumn : 1);
        Py_ssize_t minimumRows = MINIMUM_ITEMS_PER_THREAD / (perRow > 0 ? perRow : 1);
        Py_BEGIN_ALLOW_THREADS
        parallelFor(numberCdps, minimumColumns > 0 ? minimumColumns : 1, timePassRange, &context);
        parallelFor(numberSamples, minimumRows > 0 ? minimumRows : 1, cdpPassRange, &context);
        Py_END_ALLOW_THREADS
    }
    free(timeSums);
    releaseBuffer(&input);
    releaseBuffer(&output);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}
