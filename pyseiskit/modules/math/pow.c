#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <string.h>

/* results = pow(bases, power) with the C library's pow, in double precision, stored in the
   results' precision (float32 or float64) */
static PyObject *raiseToPower(PyObject *Py_UNUSED(self), PyObject *args)
{
	PyObject *basesObject, *resultsObject;
	double power;
	if (!PyArg_ParseTuple(args, "OOd", &basesObject, &resultsObject, &power))
		return NULL;

	Py_buffer bases, results;
	if (PyObject_GetBuffer(basesObject, &bases, PyBUF_ANY_CONTIGUOUS | PyBUF_FORMAT) < 0)
		return NULL;
	if (PyObject_GetBuffer(resultsObject, &results, PyBUF_ANY_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE) < 0) {
		PyBuffer_Release(&bases);
		return NULL;
	}
	int basesAreFloat = strcmp(bases.format, "f") == 0;
	int resultsAreFloat = strcmp(results.format, "f") == 0;
	if ((!basesAreFloat && strcmp(bases.format, "d") != 0) || (!resultsAreFloat && strcmp(results.format, "d") != 0)
	    || bases.len / bases.itemsize != results.len / results.itemsize) {
		PyBuffer_Release(&bases);
		PyBuffer_Release(&results);
		PyErr_SetString(PyExc_ValueError, "bases and results must be float32 or float64 arrays of the same size and layout");
		return NULL;
	}

	Py_ssize_t count = bases.len / bases.itemsize;
	Py_BEGIN_ALLOW_THREADS
	for (Py_ssize_t i = 0; i < count; ++i) {
		double base = basesAreFloat ? ((const float *)bases.buf)[i] : ((const double *)bases.buf)[i];
		double raised = pow(base, power);
		if (resultsAreFloat)
			((float *)results.buf)[i] = raised;
		else
			((double *)results.buf)[i] = raised;
	}
	Py_END_ALLOW_THREADS

	PyBuffer_Release(&bases);
	PyBuffer_Release(&results);
	Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
	{"pow", raiseToPower, METH_VARARGS, "results = pow(bases, power), the C library's pow in double precision."},
	{NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, .m_name = "pow", .m_size = -1, .m_methods = methods};

PyMODINIT_FUNC PyInit_pow(void) { return PyModule_Create(&module); }
