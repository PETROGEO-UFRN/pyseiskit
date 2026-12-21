/* Shared declarations of pyseiskit's native kernels.
 *
 * Every kernel reproduces, operation for operation, the numpy code it replaces: the same
 * precision, the same rounding points and the same summation order, so the results are bit
 * for bit the same. That is why the module is compiled with strict floating point
 * (-ffp-contract=off, no fast-math): a fused multiply-add or a reordered sum would round
 * differently.
 *
 * Arrays reach the kernels through the buffer protocol (no numpy C API at build time; the
 * buffer cache in pool.c reaches numpy's allocator API at run time).
 * A gather is (samples x traces); `traceMajor` tells how it is laid out in memory:
 *   traceMajor = 1: each trace's samples next to each other (numpy order 'F', as in SU files),
 *                   sample s of trace t at t * numberSamples + s
 *   traceMajor = 0: each sample's traces next to each other (numpy order 'C'),
 *                   sample s of trace t at s * numberTraces + t
 */
#ifndef PYSEISKIT_NATIVE_H
#define PYSEISKIT_NATIVE_H

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stddef.h>

/* *** hot loops get a copy per instruction set (wider vectors, same operations in the same
 * *** order: vector lanes never mix, so the results do not depend on the copy that runs) */
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__linux__)
#define NATIVE_MULTIVERSION __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define NATIVE_MULTIVERSION
#endif

/* *** NaN signs and payloads: x86 adds return the first operand's NaN (quieted) when both are
 * *** NaN, and C lets the compiler swap the operands of +. These adds fix the order, so a NaN
 * *** result carries the same bits as the numpy/scipy loop it replaces (sum = a + b) */
static inline float orderedAddFloat(float a, float b)
{
    float sum = a + b;
    return sum != sum ? (a != a ? a + a : b != b ? b + b : sum) : sum;
}

static inline double orderedAddDouble(double a, double b)
{
    double sum = a + b;
    return sum != sum ? (a != a ? a + a : b != b ? b + b : sum) : sum;
}

static inline double orderedSubtractDouble(double a, double b)
{
    double difference = a - b;
    return difference != difference ? (a != a ? a + a : b != b ? b + b : difference) : difference;
}

/* ---------- parallel.c ---------- */

/* does [begin, end) of the work; thread: 0 to countThreads() - 1, one range each */
typedef void (*RangeFunction)(void *context, Py_ssize_t begin, Py_ssize_t end, int thread);

/* Splits [0, count) into contiguous ranges, one per thread, and runs them in parallel on the
 * CPUs this process may use (PYSEISKIT_NUM_THREADS caps them). Each thread gets at least
 * `minimumPerThread` items. Threads are started per call: nothing lives between calls, so
 * forking a process that uses pyseiskit is always safe. Call it without the GIL. */
void parallelFor(Py_ssize_t count, Py_ssize_t minimumPerThread, RangeFunction function, void *context);

/* how many threads parallelFor would use for `count` items */
int countThreads(Py_ssize_t count, Py_ssize_t minimumPerThread);

/* ---------- buffers.c ---------- */

/* A contiguous buffer of float32 ('f'), float64 ('d'), complex64 ('Zf') or complex128 ('Zd'),
 * or of int64 ('q'/'l') */
typedef struct {
    Py_buffer view;
    int acquired;
    Py_ssize_t count; /* items */
} NativeBuffer;

/* format: one of "f", "d", "Zf", "Zd", "i8" (any 8-byte signed integer). Returns 0 on success,
 * -1 with a Python error set. */
int acquireBuffer(PyObject *object, NativeBuffer *buffer, const char *format, int writable);
void releaseBuffer(NativeBuffer *buffer);

/* ---------- select.c ---------- */

/* moves the k-th smallest of `count` values (no NaNs) to values[k], smaller ones before it,
 * larger or equal ones after it */
void selectKth(float *values, Py_ssize_t count, Py_ssize_t k);

/* ---------- module functions (one file per domain) ---------- */
/* gain.c */
PyObject *native_scaleSamples(PyObject *self, PyObject *args);
PyObject *native_amplitudePower(PyObject *self, PyObject *args);
PyObject *native_copy(PyObject *self, PyObject *args);
PyObject *native_agc(PyObject *self, PyObject *args);
PyObject *native_gagc(PyObject *self, PyObject *args);
/* amplitude.c */
PyObject *native_clip(PyObject *self, PyObject *args);
PyObject *native_absoluteOrderStatistics(PyObject *self, PyObject *args);
PyObject *native_absoluteMax(PyObject *self, PyObject *args);
PyObject *native_rescale(PyObject *self, PyObject *args);
/* normalization.c */
PyObject *native_traceStatistics(PyObject *self, PyObject *args);
PyObject *native_applyPerTrace(PyObject *self, PyObject *args);
/* traces.c */
PyObject *native_stack(PyObject *self, PyObject *args);
PyObject *native_mute(PyObject *self, PyObject *args);
/* smoothing.c */
PyObject *native_boxSmooth(PyObject *self, PyObject *args);
/* wiggle.c */
PyObject *native_wigglePatchesCount(PyObject *self, PyObject *args);
PyObject *native_wigglePatchesFill(PyObject *self, PyObject *args);
/* layout.c */
PyObject *native_copyToSampleMajor(PyObject *self, PyObject *args);
/* pool.c */
int initializePool(void);
PyObject *native_usePool(PyObject *self, PyObject *args);
PyObject *native_restoreAllocator(PyObject *self, PyObject *previous);
PyObject *native_poolStatistics(PyObject *self, PyObject *args);
/* fk.c */
PyObject *native_fkPad(PyObject *self, PyObject *args);
PyObject *native_conjugate(PyObject *self, PyObject *args);
PyObject *native_negateOddTraces(PyObject *self, PyObject *args);
PyObject *native_fkDipMultiply(PyObject *self, PyObject *args);
PyObject *native_fkEnvelopeMultiply(PyObject *self, PyObject *args);

#endif
