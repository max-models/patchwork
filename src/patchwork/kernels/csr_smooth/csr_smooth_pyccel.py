"""The signature of the ``csr_smooth`` kernel, which has no Pyccel version."""

from typing import TypeVar

I = TypeVar("I", "int32", "int64")  # noqa: E741, F821 -- Pyccel types
V = TypeVar("V", "float32", "float64")  # noqa: F821 -- Pyccel types


def csr_smooth(
    ptr: "I[:]",
    idx: "I[:]",
    val: "V[:]",
    inverse_diagonal: "V[:]",
    keep: float,
    scale: float,
    from_zero: int,
    num_threads: int,
    b: "V[:]",
    step: "V[:]",
    x: "V[:]",
) -> None:
    """``step = keep step + scale D^-1 (b - A x)``, then ``x += step``."""
    raise NotImplementedError("csr_smooth has C++ and NumPy versions only")
