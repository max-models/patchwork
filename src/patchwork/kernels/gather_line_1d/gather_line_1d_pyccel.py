"""Linear interpolation of a field on a line of sorted nodes at the markers.

The Pyccel version (CPU) of the ``gather_line_1d`` kernel; ``gather_line_1d_cuda.cu``
next to this file is the CUDA version (GPU) and ``gather_line_1d_numpy.py`` the NumPy
version, with the same arguments. Loaded by `patchwork.kernels.catalog`; this file is
compiled with Pyccel there.
"""

from typing import TypeVar

from patchwork.kernels.line_cell_pyccel import line_cell, line_fraction, line_position

# The markers' element type (positions and result): float32 or float64 (the field and
# the arithmetic are float64).
S = TypeVar("S", "float32", "float64")


def gather_line_1d(
    positions: "S[:,:]",  # noqa: F821
    field: "float[:,:]",
    result: "S[:,:]",  # noqa: F821
    points: "float[:]",
    buckets: "int32[:]",
    inverse_bucket: float,
    periodic: int,
) -> None:
    """Interpolate ``field`` (nodes, components) at the markers into ``result``.

    ``positions`` is ``(1, N)`` and ``result`` ``(components, N)``; the last four
    arguments are the ``geometry`` of a `patchwork.LineGrid`.
    """
    num_markers = positions.shape[1]
    num_components = field.shape[1]
    num_cells = points.shape[0] - 1
    lower = points[0]
    upper = points[num_cells]
    # fmt: off
    #$ omp parallel for private(x, left, right, fraction, component) schedule(dynamic, 4096)
    # fmt: on
    for marker in range(num_markers):
        x = float(positions[0, marker])
        x = line_position(x, lower, upper, periodic)
        left = line_cell(x, points, buckets, inverse_bucket)
        fraction = line_fraction(x, points[left], points[left + 1])
        right = left + 1
        if periodic == 1 and right == num_cells:
            right = 0
        for component in range(num_components):
            result[component, marker] = (1.0 - fraction) * field[
                left, component
            ] + fraction * field[right, component]
