#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <string.h>

/* results = exp(exponents) with the C library's exp, in double precision, stored in the
   results' precision (float32 or float64) */
static PyObject *exponentiate(PyObject *Py_UNUSED(self), PyObject *args)
{
	PyObject *exponentsObject, *resultsObject;
	if (!PyArg_ParseTuple(args, "OO", &exponentsObject, &resultsObject))
		return NULL;

	Py_buffer exponents, results;
	if (PyObject_GetBuffer(exponentsObject, &exponents, PyBUF_ANY_CONTIGUOUS | PyBUF_FORMAT) < 0)
		return NULL;
	if (PyObject_GetBuffer(resultsObject, &results, PyBUF_ANY_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE) < 0) {
		PyBuffer_Release(&exponents);
		return NULL;
	}
	int exponentsAreFloat = strcmp(exponents.format, "f") == 0;
	int resultsAreFloat = strcmp(results.format, "f") == 0;
	if ((!exponentsAreFloat && strcmp(exponents.format, "d") != 0) || (!resultsAreFloat && strcmp(results.format, "d") != 0)
	    || exponents.len / exponents.itemsize != results.len / results.itemsize) {
		PyBuffer_Release(&exponents);
		PyBuffer_Release(&results);
		PyErr_SetString(PyExc_ValueError, "exponents and results must be float32 or float64 arrays of the same size and layout");
		return NULL;
	}

	Py_ssize_t count = exponents.len / exponents.itemsize;
	Py_BEGIN_ALLOW_THREADS
	for (Py_ssize_t i = 0; i < count; ++i) {
		double exponent = exponentsAreFloat ? ((const float *)exponents.buf)[i] : ((const double *)exponents.buf)[i];
		double raised = exp(exponent);
		if (resultsAreFloat)
			((float *)results.buf)[i] = raised;
		else
			((double *)results.buf)[i] = raised;
	}
	Py_END_ALLOW_THREADS

	PyBuffer_Release(&exponents);
	PyBuffer_Release(&results);
	Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
	{"exp", exponentiate, METH_VARARGS, "results = exp(exponents), the C library's exp in double precision."},
	{NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, .m_name = "exp", .m_size = -1, .m_methods = methods};

PyMODINIT_FUNC PyInit_exp(void) { return PyModule_Create(&module); }
