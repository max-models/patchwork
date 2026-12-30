"""The signature of the ``dense_apply`` kernel, which has no Pyccel version."""

from typing import TypeVar

S = TypeVar("S", "float32", "float64")  # noqa: F821 -- Pyccel types


def dense_apply(matrix: "S[:,:]", x: "S[:]", out: "S[:]") -> None:
    """``out = A x`` for a dense matrix ``A`` in C order, all in one precision."""
    raise NotImplementedError("dense_apply has C++, NumPy and CUDA versions only")
