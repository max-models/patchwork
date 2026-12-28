"""The signature of the ``csr_combine`` kernel, which has no Pyccel version."""


def csr_combine(
    ptr: "int32[:]",
    idx: "int32[:]",
    val: "float[:]",
    alpha: "float",
    beta: "float",
    b: "float[:]",
    x: "float[:]",
    out: "float[:]",
) -> None:
    """``out = alpha b + beta A x``."""
    raise NotImplementedError("csr_combine has C++, NumPy and CUDA versions only")
