"""The edge (Whitney) field of a line of sorted nodes at the markers.

The Pyccel version (CPU) of the ``gather_edges_line_1d`` kernel;
``gather_edges_line_1d_cuda.cu`` next to this file is the CUDA version (GPU) and
``gather_edges_line_1d_numpy.py`` the NumPy version, with the same arguments. Loaded by
`patchwork.kernels.catalog`; this file is compiled with Pyccel there.

``edges`` ``(nodes, 1)`` holds the line integral along every cell, from its left node on
(on a bounded line the last node has no cell and its entry is not read); the field in the
cell of a marker is that integral divided by the width of the cell.
"""

from typing import TypeVar

from patchwork.kernels.line_cell_pyccel import line_cell, line_position

# The markers' element type: float32 or float64 (the field and the arithmetic are float64).
S = TypeVar("S", "float32", "float64")


def gather_edges_line_1d(
    positions: "S[:,:]",  # noqa: F821
    edges: "float[:,:]",
    result: "S[:,:]",  # noqa: F821
    points: "float[:]",
    buckets: "int32[:]",
    inverse_bucket: float,
    periodic: int,
) -> None:
    """Write the field of ``edges`` at ``positions`` ``(1, N)`` into ``result`` ``(1, N)``.

    The last four arguments are the ``geometry`` of a `patchwork.LineGrid`. The field at a
    NaN position is NaN.
    """
    num_markers = positions.shape[1]
    lower = points[0]
    upper = points[points.shape[0] - 1]
    # fmt: off
    #$ omp parallel for private(x, cell) schedule(dynamic, 4096)
    # fmt: on
    for marker in range(num_markers):
        x = float(positions[0, marker])
        x = line_position(x, lower, upper, periodic)
        # false for a NaN only; Pyccel takes `x == x` or `x >= lower or x < lower` as true
        if x <= upper or x > lower:
            cell = line_cell(x, points, buckets, inverse_bucket)
            result[0, marker] = edges[cell, 0] / (points[cell + 1] - points[cell])
        else:
            result[0, marker] = x
