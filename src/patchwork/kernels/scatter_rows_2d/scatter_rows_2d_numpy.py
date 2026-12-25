"""The NumPy version of the ``scatter_rows_2d`` kernel: ``scatter_linear_2d``'s on the rows."""

from __future__ import annotations

import numpy as np

from patchwork.kernels.scatter_linear_2d.scatter_linear_2d_numpy import (
    scatter_linear_2d,
)


def scatter_rows_2d(
    px, py, values, field,
    lower_x, lower_y, cell_size_x, cell_size_y, num_x, num_y, periodic_x, periodic_y,
) -> None:  # fmt: skip
    """Add ``values`` at the positions to ``field`` (see the Pyccel version)."""
    scatter_linear_2d(
        np.stack([px, py]),
        values[None, :],
        field.reshape(num_x, num_y, 1),
        lower_x, lower_y, cell_size_x, cell_size_y, num_x, num_y, periodic_x, periodic_y,
    )  # fmt: skip
