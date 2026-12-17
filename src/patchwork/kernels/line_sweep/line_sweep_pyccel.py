"""The Thomas sweeps of many tridiagonal systems with factors computed beforehand.

The Pyccel version (CPU) of the ``line_sweep`` kernel; ``line_sweep_numpy.py`` is the
NumPy version with the same arguments. ``data`` holds ``rows`` rows of ``modes``
values in C order (``data[row * modes + mode]``), one system per mode, whose rows are
``(off, d, off)`` with zero beyond the ends; ``upper`` and ``inverse`` (the same
layout) are the eliminated upper diagonal and the inverse pivots. ``data`` is replaced
by the solution, the modes in the innermost loop. The arrays are all 32- or all
64-bit floats.
"""

from typing import TypeVar

S = TypeVar("S", "float32", "float64")  # noqa: F821 -- Pyccel types


def line_sweep(
    data: "S[:]", upper: "S[:]", inverse: "S[:]", off: float, modes: int
) -> None:
    """Replace ``data`` by the solution of its systems (see the module)."""
    rows = data.shape[0] // modes
    for m in range(modes):
        data[m] = data[m] * inverse[m]
    for row in range(1, rows):
        base = row * modes
        for m in range(modes):
            data[base + m] = (data[base + m] - off * data[base - modes + m]) * inverse[
                base + m
            ]
    for row in range(rows - 2, -1, -1):
        base = row * modes
        for m in range(modes):
            data[base + m] = data[base + m] - upper[base + m] * data[base + modes + m]
