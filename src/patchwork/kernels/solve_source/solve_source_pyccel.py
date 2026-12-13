"""The right-hand side of a solve on a plain grid, on the OpenMP threads.

The Pyccel version (CPU) of the ``solve_source`` kernel; ``solve_source_numpy.py`` is the
NumPy version with the same arguments. One pass for ``charge[start:] * weights + constant``,
the multiplication, the addition and the copy of three NumPy calls (about 35 us on a
33 x 32 x 32 box on one thread), with the charge in any float type.
"""

from typing import TypeVar

S = TypeVar("S", "float32", "float64")  # noqa: F821 -- Pyccel types


def solve_source(
    data: "float[:]",
    charge: "S[:]",
    weights: "float[:]",
    constant: "float[:]",
    start: int,
) -> None:
    """Set ``data[i] = charge[start + i] * weights[i] + constant[i]`` (the lengths unchecked)."""
    # fmt: off
    #$ omp parallel for schedule(static)
    # fmt: on
    for i in range(data.shape[0]):
        data[i] = charge[start + i] * weights[i] + constant[i]
