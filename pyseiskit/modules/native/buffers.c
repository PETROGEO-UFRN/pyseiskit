/* Buffer protocol helpers: contiguous arrays of a known item type. */
#include "native.h"

#include <string.h>

static int formatMatches(const char *actual, const char *wanted, Py_ssize_t itemSize)
{
    if (actual == NULL)
        actual = "B";
    /* *** numpy may prefix a byte order: '<' or '=' are this machine's ('>' is not accepted) */
    if (actual[0] == '<' || actual[0] == '=' || actual[0] == '@')
        ++actual;
    if (strcmp(wanted, "i8") == 0)
        return itemSize == 8 && (strcmp(actual, "q") == 0 || strcmp(actual, "l") == 0);
    return strcmp(actual, wanted) == 0;
}

int acquireBuffer(PyObject *object, NativeBuffer *buffer, const char *format, int writable)
{
    buffer->acquired = 0;
    int flags = PyBUF_ANY_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(object, &buffer->view, flags) < 0)
        return -1;
    buffer->acquired = 1;
    if (!formatMatches(buffer->view.format, format, buffer->view.itemsize)) {
        PyErr_Format(PyExc_ValueError, "expected a contiguous array of format '%s', got '%s'", format,
                     buffer->view.format ? buffer->view.format : "B");
        releaseBuffer(buffer);
        return -1;
    }
    buffer->count = buffer->view.itemsize ? buffer->view.len / buffer->view.itemsize : 0;
    return 0;
}

void releaseBuffer(NativeBuffer *buffer)
{
    if (buffer->acquired) {
        PyBuffer_Release(&buffer->view);
        buffer->acquired = 0;
    }
}
