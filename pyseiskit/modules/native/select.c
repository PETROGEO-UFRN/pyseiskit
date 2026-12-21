/* Selection of order statistics (nth_element). */
#include "native.h"

static void swapFloats(float *a, float *b)
{
    float t = *a;
    *a = *b;
    *b = t;
}

/* moves the k-th smallest value to values[k], smaller ones before it, larger after
 * (no NaNs: the caller checks) */
void selectKth(float *values, Py_ssize_t count, Py_ssize_t k)
{
    Py_ssize_t low = 0, high = count - 1;
    while (high > low) {
        Py_ssize_t middle = low + (high - low) / 2;
        /* median of three as the pivot, at values[high] */
        if (values[middle] < values[low])
            swapFloats(&values[middle], &values[low]);
        if (values[high] < values[low])
            swapFloats(&values[high], &values[low]);
        if (values[middle] < values[high])
            swapFloats(&values[middle], &values[high]);
        float pivot = values[high];
        Py_ssize_t store = low;
        for (Py_ssize_t i = low; i < high; ++i) {
            if (values[i] < pivot) {
                swapFloats(&values[i], &values[store]);
                ++store;
            }
        }
        swapFloats(&values[store], &values[high]);
        /* values equal to the pivot all went right of `store`: skip past them when k is there */
        if (k < store) {
            high = store - 1;
        } else if (k == store) {
            return;
        } else {
            Py_ssize_t equal = store + 1;
            for (Py_ssize_t i = store + 1; i <= high; ++i) {
                if (values[i] == pivot) {
                    swapFloats(&values[i], &values[equal]);
                    ++equal;
                }
            }
            if (k < equal)
                return; /* values[k] equals the pivot */
            low = equal;
        }
    }
}

