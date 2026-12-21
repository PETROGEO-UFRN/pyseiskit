/* A cache of large array buffers, for the native paths' outputs.
 *
 * *** A new large numpy array is fresh memory from the kernel: the first write to each page
 * *** faults, and the kernel zeroes the page first. On a 160 MB gather that costs as much as
 * *** the whole pass of a light kernel (a gain, a clip). Arrays allocated through this cache
 * *** (see allocation.py) give their buffer back to it when they are freed, and the next
 * *** output of a similar size reuses it, its pages already mapped.
 *
 * The cache is a numpy memory handler (NEP 49), set only around the native paths' np.empty
 * calls: the arrays are ordinary numpy arrays (they own their data, no base), and they keep
 * the handler, so freeing or resizing one goes through it. Buffers under POOL_MINIMUM_BYTES go
 * straight to malloc, as numpy's default handler does. At most POOL_SLOTS buffers, of at most
 * PYSEISKIT_POOL_BYTES bytes in all (default 1 GiB; 0 turns the cache off), are kept; the
 * oldest are freed first.
 *
 * The numpy C API is reached at run time through its _ARRAY_API table (the functions' table
 * indices are part of numpy's ABI), so the module still builds without numpy's headers. */
#include "native.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define POOL_MINIMUM_BYTES ((size_t)1 << 20)
#define POOL_SLOTS 8
#define POOL_DEFAULT_LIMIT ((size_t)1 << 30)
/* a block: [header | padding up to 64 bytes | data], the data 64-byte aligned */
#define POOL_HEADER_BYTES 64

/* numpy's PyDataMem_Handler, version 1 (numpy/ndarraytypes.h) */
typedef struct {
    void *ctx;
    void *(*malloc)(void *ctx, size_t size);
    void *(*calloc)(void *ctx, size_t elements, size_t elementSize);
    void *(*realloc)(void *ctx, void *pointer, size_t newSize);
    void (*free)(void *ctx, void *pointer, size_t size);
} DataAllocator;

typedef struct {
    char name[127];
    uint8_t version;
    DataAllocator allocator;
} DataHandler;

/* numpy C API table indices (numpy/__multiarray_api.h) */
#define API_GET_FEATURE_VERSION 211
#define API_SET_HANDLER 304
#define FEATURE_VERSION_HANDLERS 0x0f /* NPY_1_22_API_VERSION */

typedef struct {
    void *original;  /* what malloc/calloc returned */
    size_t size;     /* data bytes in use */
    size_t capacity; /* data bytes the block holds */
} BlockHeader;

#ifdef _WIN32
/* (no cache on Windows: the arrays are numpy's own) */
#define POOL_AVAILABLE 0
#define lockPool()
#define unlockPool()
#else
#include <pthread.h>
#define POOL_AVAILABLE 1
static pthread_mutex_t poolLock = PTHREAD_MUTEX_INITIALIZER;
#define lockPool() pthread_mutex_lock(&poolLock)
#define unlockPool() pthread_mutex_unlock(&poolLock)
#endif
static void *slots[POOL_SLOTS]; /* data pointers, oldest first */
static size_t slotSizes[POOL_SLOTS];
static int slotCount = 0;
static size_t pooledBytes = 0;
static size_t poolLimit = POOL_DEFAULT_LIMIT;

static PyObject *(*setHandler)(PyObject *) = NULL;
static PyObject *handlerCapsule = NULL;

static BlockHeader *headerOf(void *data) { return (BlockHeader *)((char *)data - POOL_HEADER_BYTES); }

static void *newBlock(size_t size, int zeroed)
{
    if (size > SIZE_MAX - 2 * POOL_HEADER_BYTES)
        return NULL;
    size_t total = size + 2 * POOL_HEADER_BYTES; /* room to align the data */
    void *original = zeroed ? calloc(1, total) : malloc(total);
    if (original == NULL)
        return NULL;
    uintptr_t data = ((uintptr_t)original + POOL_HEADER_BYTES + 63) & ~(uintptr_t)63;
    BlockHeader *header = headerOf((void *)data);
    header->original = original;
    header->size = size;
    header->capacity = size;
    return (void *)data;
}

static void freeBlock(void *data) { free(headerOf(data)->original); }

/* the cached block that fits best (at least size, at most a quarter more), or NULL */
static void *takeCached(size_t size)
{
    void *found = NULL;
    lockPool();
    int best = -1;
    for (int i = 0; i < slotCount; ++i)
        if (slotSizes[i] >= size && slotSizes[i] - size <= size / 4 && (best < 0 || slotSizes[i] < slotSizes[best]))
            best = i;
    if (best >= 0) {
        found = slots[best];
        pooledBytes -= slotSizes[best];
        memmove(&slots[best], &slots[best + 1], (size_t)(slotCount - best - 1) * sizeof(void *));
        memmove(&slotSizes[best], &slotSizes[best + 1], (size_t)(slotCount - best - 1) * sizeof(size_t));
        --slotCount;
    }
    unlockPool();
    if (found != NULL)
        headerOf(found)->size = size;
    return found;
}

static void *poolMalloc(void *context, size_t size)
{
    (void)context;
    if (size >= POOL_MINIMUM_BYTES) {
        void *cached = takeCached(size);
        if (cached != NULL)
            return cached;
    }
    return newBlock(size, 0);
}

static void *poolCalloc(void *context, size_t elements, size_t elementSize)
{
    (void)context;
    if (elementSize != 0 && elements > SIZE_MAX / elementSize)
        return NULL;
    /* fresh zeroed pages: cheaper than clearing a cached block */
    return newBlock(elements * elementSize, 1);
}

static void poolFree(void *context, void *data, size_t size)
{
    (void)context;
    (void)size; /* numpy's idea of the size; the header knows the block's */
    if (data == NULL)
        return;
    size_t capacity = headerOf(data)->capacity;
    if (capacity >= POOL_MINIMUM_BYTES && capacity <= poolLimit) {
        void *evicted[POOL_SLOTS + 1];
        int evictedCount = 0;
        lockPool();
        while (slotCount > 0 && (slotCount == POOL_SLOTS || pooledBytes + capacity > poolLimit)) {
            evicted[evictedCount++] = slots[0];
            pooledBytes -= slotSizes[0];
            memmove(&slots[0], &slots[1], (size_t)(slotCount - 1) * sizeof(void *));
            memmove(&slotSizes[0], &slotSizes[1], (size_t)(slotCount - 1) * sizeof(size_t));
            --slotCount;
        }
        slots[slotCount] = data;
        slotSizes[slotCount] = capacity;
        ++slotCount;
        pooledBytes += capacity;
        unlockPool();
        for (int i = 0; i < evictedCount; ++i)
            freeBlock(evicted[i]);
        return;
    }
    freeBlock(data);
}

static void *poolRealloc(void *context, void *data, size_t newSize)
{
    if (data == NULL)
        return poolMalloc(context, newSize);
    size_t oldSize = headerOf(data)->size;
    void *moved = poolMalloc(context, newSize);
    if (moved == NULL)
        return NULL;
    memcpy(moved, data, oldSize < newSize ? oldSize : newSize);
    poolFree(context, data, oldSize);
    return moved;
}

static DataHandler handler = {
    "pyseiskit_buffer_cache", 1, {NULL, poolMalloc, poolCalloc, poolRealloc, poolFree},
};

/* sets up the cache; leaves it off (usePool returns None) when numpy can't take a handler */
int initializePool(void)
{
    const char *limit = getenv("PYSEISKIT_POOL_BYTES");
    if (limit != NULL && *limit != '\0') {
        char *end;
        unsigned long long value = strtoull(limit, &end, 10);
        poolLimit = *end == '\0' ? (size_t)value : POOL_DEFAULT_LIMIT;
    }
    if (poolLimit == 0 || !POOL_AVAILABLE)
        return 0;
    const char *moduleNames[] = {"numpy._core._multiarray_umath", "numpy.core._multiarray_umath"};
    for (int i = 0; i < 2 && setHandler == NULL; ++i) {
        PyObject *numpyModule = PyImport_ImportModule(moduleNames[i]);
        if (numpyModule == NULL) {
            PyErr_Clear();
            continue;
        }
        PyObject *apiCapsule = PyObject_GetAttrString(numpyModule, "_ARRAY_API");
        Py_DECREF(numpyModule);
        if (apiCapsule == NULL) {
            PyErr_Clear();
            continue;
        }
        void **api = PyCapsule_GetPointer(apiCapsule, NULL);
        Py_DECREF(apiCapsule); /* the table lives as long as numpy, which never unloads */
        if (api == NULL) {
            PyErr_Clear();
            continue;
        }
        unsigned int (*featureVersion)(void) = (unsigned int (*)(void))api[API_GET_FEATURE_VERSION];
        if (featureVersion() >= FEATURE_VERSION_HANDLERS)
            setHandler = (PyObject * (*)(PyObject *)) api[API_SET_HANDLER];
    }
    if (setHandler == NULL)
        return 0;
    handlerCapsule = PyCapsule_New(&handler, "mem_handler", NULL);
    if (handlerCapsule == NULL) {
        setHandler = NULL;
        return -1;
    }
    return 0;
}

/* usePool(): makes the cache numpy's handler (in this context); returns the previous handler
 * for restoreAllocator, or None when the cache is off */
PyObject *native_usePool(PyObject *Py_UNUSED(self), PyObject *Py_UNUSED(args))
{
    if (setHandler == NULL)
        Py_RETURN_NONE;
    return setHandler(handlerCapsule);
}

/* restoreAllocator(previous): puts back the handler usePool returned */
PyObject *native_restoreAllocator(PyObject *Py_UNUSED(self), PyObject *previous)
{
    if (setHandler == NULL || previous == Py_None)
        Py_RETURN_NONE;
    PyObject *replaced = setHandler(previous);
    if (replaced == NULL)
        return NULL;
    Py_DECREF(replaced);
    Py_RETURN_NONE;
}

/* poolStatistics(): (cached blocks, cached bytes, limit) */
PyObject *native_poolStatistics(PyObject *Py_UNUSED(self), PyObject *Py_UNUSED(args))
{
    lockPool();
    int count = slotCount;
    size_t bytes = pooledBytes;
    unlockPool();
    return Py_BuildValue("(inn)", count, (Py_ssize_t)bytes, (Py_ssize_t)(setHandler != NULL ? poolLimit : 0));
}
