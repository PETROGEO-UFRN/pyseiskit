from collections.abc import Buffer

def pow(bases: Buffer, results: Buffer, power: float, /) -> None:
    """
    results = bases ** power, with the C library's pow in double precision, stored in
    results' precision. bases and results: float32 or float64 arrays of the same size and
    memory layout (e.g. results = np.empty_like(bases)).
    """
