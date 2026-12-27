"""The one-component bilinear deposit on contiguous rows, serial.

The Pyccel version (CPU) of the ``scatter_rows_2d`` kernel, the reference of the C++ version
``scatter_rows_2d_cpp.cpp`` (which runs on OpenMP threads, each into its own grid). Same nodes,
weights and operations as the one-component loop of ``scatter_linear_2d``: a marker with a
zero value deposits nothing, whatever its position. The markers' rows and values are
float32 or float64 (one compiled version each); the field and the arithmetic are float64.
"""

from typing import TypeVar

from patchwork.kernels.linear_cell_pyccel import (
    cell_fraction,
    clamped_left_node,
    next_node,
    wrapped_position,
)

# The markers' element type: float32 or float64 (the field and the arithmetic are float64).
S = TypeVar("S", "float32", "float64")


def scatter_rows_2d(
    px: "S[:]",  # noqa: F821
    py: "S[:]",  # noqa: F821
    values: "S[:]",  # noqa: F821
    field: "float[:]",
    lower_x: float,
    lower_y: float,
    cell_size_x: float,
    cell_size_y: float,
    num_x: int,
    num_y: int,
    periodic_x: int,
    periodic_y: int,
) -> None:
    """Add ``values`` at the positions ``(px, py)`` to the nodes of ``field``.

    ``field`` is the grid ``(nx, ny)`` flattened: node ``(i, j)`` is entry ``i * ny + j``.
    The grid arguments are those of ``scatter_linear_2d``.
    """
    inverse_x = 1.0 / cell_size_x
    inverse_y = 1.0 / cell_size_y
    last_x = num_x - 2 + periodic_x
    last_y = num_y - 2 + periodic_y
    for marker in range(px.shape[0]):
        single = float(values[marker])
        if single == 0.0:
            continue
        rel_x = wrapped_position(
            (float(px[marker]) - lower_x) * inverse_x, num_x, periodic_x
        )
        i_left = clamped_left_node(rel_x, last_x)
        fx = cell_fraction(rel_x, i_left)
        i_right = next_node(i_left, num_x)
        rel_y = wrapped_position(
            (float(py[marker]) - lower_y) * inverse_y, num_y, periodic_y
        )
        j_left = clamped_left_node(rel_y, last_y)
        fy = cell_fraction(rel_y, j_left)
        j_right = next_node(j_left, num_y)
        gx = 1.0 - fx
        gy = 1.0 - fy
        row_left = i_left * num_y
        row_right = i_right * num_y
        field[row_left + j_left] += gx * gy * single
        field[row_right + j_left] += fx * gy * single
        field[row_left + j_right] += gx * fy * single
        field[row_right + j_right] += fx * fy * single
