"""The signature of the ``cg_dot`` kernel, which has no Pyccel version."""

from typing import TypeVar

V = TypeVar("V", "float32", "float64")  # noqa: F821 -- Pyccel types


def cg_dot(num_threads: int, a: "V[:]", b: "float[:]", total: "float[:]") -> None:
    """``total[0] = a @ b``."""
    raise NotImplementedError("cg_dot has C++ and NumPy versions only")
