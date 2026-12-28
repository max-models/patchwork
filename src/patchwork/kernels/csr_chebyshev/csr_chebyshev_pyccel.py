"""The signature of the ``csr_chebyshev`` kernel, which has no Pyccel version."""


def csr_chebyshev(
    ptr: "int32[:]",
    idx: "int32[:]",
    val: "float[:]",
    inverse_diagonal: "float[:]",
    a: "float",
    c: "float",
    b: "float[:]",
    x: "float[:]",
    d: "float[:]",
    out: "float[:]",
) -> None:
    """``d = a d + c D^-1 (b - A x)``, ``out = x + d``."""
    raise NotImplementedError("csr_chebyshev has C++, NumPy and CUDA versions only")
