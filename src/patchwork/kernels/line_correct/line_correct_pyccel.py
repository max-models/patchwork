"""The values beyond the ends of tridiagonal systems added to their solutions.

The Pyccel version (CPU) of the ``line_correct`` kernel; ``line_correct_numpy.py`` is
the NumPy version with the same arguments. ``data``, ``left`` and ``right`` hold rows
of ``modes`` values in C order (``data[row * modes + mode]``): the solutions with zero
beyond the ends, and the responses to a value 1 just before the first row and just
after the last. ``before`` and ``after`` are those values per mode; ``data`` becomes
``data + before * left + after * right``. The arrays are all 32- or all 64-bit
floats.
"""

from typing import TypeVar

S = TypeVar("S", "float32", "float64")  # noqa: F821 -- Pyccel types


def line_correct(
    data: "S[:]",
    left: "S[:]",
    right: "S[:]",
    before: "S[:]",
    after: "S[:]",
) -> None:
    """Add the responses to the values beyond the ends (see the module)."""
    modes = before.shape[0]
    rows = data.shape[0] // modes
    for row in range(rows):
        base = row * modes
        for m in range(modes):
            data[base + m] = (
                data[base + m] + before[m] * left[base + m] + after[m] * right[base + m]
            )
