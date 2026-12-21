from collections.abc import Buffer

def exp(exponents: Buffer, results: Buffer, /) -> None:
    """
    results = exp(exponents), with the C library's exp in double precision, stored in
    results' precision. exponents and results: float32 or float64 arrays of the same size and
    memory layout (e.g. results = np.empty_like(exponents)).
    """
