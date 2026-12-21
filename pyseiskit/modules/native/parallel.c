/* Threads for the kernels: one call, one set of threads, joined before returning. */
#define _GNU_SOURCE
#include "native.h"

#include <stdlib.h>
#ifndef _WIN32
#include <pthread.h>
#include <unistd.h>
#endif
#ifdef __linux__
#include <sched.h>
#endif

#define MAXIMUM_THREADS 256

static int countAllowedCPUs(void)
{
#if defined(_WIN32)
    /* *** no POSIX threads: one thread, the same results */
    return 1;
#else
#ifdef __linux__
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        int count = CPU_COUNT(&allowed);
        if (count > 0)
            return count;
    }
#endif
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    return online > 0 ? (int)online : 1;
#endif
}

int countThreads(Py_ssize_t count, Py_ssize_t minimumPerThread)
{
    /* *** the CPUs allowed now: a process pinned after import (e.g. a benchmark worker)
     * *** uses its own CPUs, not the machine's */
    int threads = countAllowedCPUs();
    const char *limit = getenv("PYSEISKIT_NUM_THREADS");
    if (limit != NULL && atoi(limit) > 0 && atoi(limit) < threads)
        threads = atoi(limit);
    if (threads > MAXIMUM_THREADS)
        threads = MAXIMUM_THREADS;
    if (minimumPerThread < 1)
        minimumPerThread = 1;
    Py_ssize_t byWork = count / minimumPerThread;
    if (byWork < threads)
        threads = byWork < 1 ? 1 : (int)byWork;
    return threads;
}

typedef struct {
    RangeFunction function;
    void *context;
    Py_ssize_t begin, end;
    int thread;
} ThreadTask;

static void *runTask(void *argument)
{
    ThreadTask *task = (ThreadTask *)argument;
    task->function(task->context, task->begin, task->end, task->thread);
    return NULL;
}

void parallelFor(Py_ssize_t count, Py_ssize_t minimumPerThread, RangeFunction function, void *context)
{
    if (count <= 0)
        return;
    int threads = countThreads(count, minimumPerThread);
    if (threads <= 1) {
        function(context, 0, count, 0);
        return;
    }
#ifndef _WIN32
    ThreadTask tasks[MAXIMUM_THREADS];
    pthread_t handles[MAXIMUM_THREADS];
    int started[MAXIMUM_THREADS];
    for (int thread = 0; thread < threads; ++thread) {
        tasks[thread].function = function;
        tasks[thread].context = context;
        tasks[thread].begin = count * thread / threads;
        tasks[thread].end = count * (thread + 1) / threads;
        tasks[thread].thread = thread;
    }
    /* the calling thread does the first range; a thread that fails to start is run here too */
    for (int thread = 1; thread < threads; ++thread)
        started[thread] = pthread_create(&handles[thread], NULL, runTask, &tasks[thread]) == 0;
    runTask(&tasks[0]);
    for (int thread = 1; thread < threads; ++thread) {
        if (started[thread])
            pthread_join(handles[thread], NULL);
        else
            runTask(&tasks[thread]);
    }
#endif
}
