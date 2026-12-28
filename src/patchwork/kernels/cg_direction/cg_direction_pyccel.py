"""The signature of the ``cg_direction`` kernel, which has no Pyccel version."""

from typing import TypeVar

V = TypeVar("V", "float32", "float64")  # noqa: F821 -- Pyccel types


def cg_direction(
    keep: float, scale: float, num_threads: int, z: "V[:]", direction: "float[:]"
) -> None:
    """``direction = keep direction + scale z``."""
    raise NotImplementedError("cg_direction has C++ and NumPy versions only")
