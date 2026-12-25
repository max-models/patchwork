"""The cell of a position on a line of sorted nodes, for the Pyccel kernels.

The Pyccel version of ``line_cell.cuh`` (CUDA) and ``line_cell.py`` (NumPy), what
``linear_cell_pyccel.py`` is on a uniform axis. ``points`` are the cell boundaries,
``buckets`` and ``inverse_bucket`` the table of `patchwork.LineGrid`. A Pyccel kernel,
also of another package, takes a position to the line, then finds its cell and the
weight of the cell's right node::

    from patchwork.kernels.line_cell_pyccel import line_cell, line_fraction, line_position

    x = line_position(x, points[0], points[num_cells], periodic)
    cell = line_cell(x, points, buckets, inverse_bucket)
    fraction = line_fraction(x, points[cell], points[cell + 1])

and cunumpy's kernel cache (``PyccelCache``) builds this module with the kernel.
``floor`` is NumPy's, a float: ``math.floor`` gives an integer, which a far or infinite
position overflows. `line_cell` is a plain function, not ``@inline``: its local variables are private to the
thread that calls it. The comparisons are written so that a NaN falls into cell 0.
"""

from numpy import floor
from pyccel.decorators import inline


@inline
def line_turns(x: float, lower: float, upper: float, periodic: int) -> float:
    """Return the number of whole periods ``x`` is away from the line, 0 if bounded."""
    return (
        0.0
        if periodic == 0 or (x >= lower and x < upper)
        else floor((x - lower) / (upper - lower))
    )


@inline
def line_position(x: float, lower: float, upper: float, periodic: int) -> float:
    """Return ``x`` wrapped into the period; unchanged on a bounded line."""
    return (
        x
        if periodic == 0 or (x >= lower and x < upper)
        else x - (upper - lower) * floor((x - lower) / (upper - lower))
    )


def line_cell(
    x: float,
    points: "float[:]",
    buckets: "int32[:]",  # noqa: F821
    inverse_bucket: float,
) -> int:
    """Return the cell of ``x``, the first or last one for a position outside."""
    last = buckets.shape[0] - 2
    scaled = (x - points[0]) * inverse_bucket
    # compared before the conversion: an int of a huge number or a NaN is undefined
    bucket = 0
    if scaled >= last:
        bucket = last
    elif scaled > 0.0:
        bucket = int(scaled)
    low = int(buckets[bucket])
    high = int(buckets[bucket + 1])
    while low < high:
        middle = (low + high + 1) // 2
        if x >= points[middle]:
            low = middle
        else:
            high = middle - 1
    return low


@inline
def line_fraction(x: float, left: float, right: float) -> float:
    """Return the weight of the right node, clamped to ``[0, 1]``; NaN for a NaN ``x``."""
    return 0.0 if x < left else (1.0 if x > right else (x - left) / (right - left))
