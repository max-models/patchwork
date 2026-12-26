"""The NumPy version of the ``scatter_rows_3d`` kernel: ``scatter_linear_3d``'s on the rows.

The reference of the C++ version (same arguments), run without a C++ compiler.
"""

from typing import TypeVar

import numpy as np

from patchwork.kernels.scatter_linear_3d.scatter_linear_3d_numpy import (
    scatter_linear_3d,
)

# the element type of the markers' rows and values, for the C++ version too
S = TypeVar("S", "float32", "float64")  # noqa: F821


def scatter_rows_3d(
    px: "S[:]",
    py: "S[:]",
    pz: "S[:]",
    values: "S[:]",
    field: "float[:]",
    lower_x: float,
    lower_y: float,
    lower_z: float,
    cell_size_x: float,
    cell_size_y: float,
    cell_size_z: float,
    num_x: int,
    num_y: int,
    num_z: int,
    periodic_x: int,
    periodic_y: int,
    periodic_z: int,
) -> None:
    """Add ``values`` at the positions ``(px, py, pz)`` to the nodes of ``field``.

    ``field`` is the grid ``(nx, ny, nz)`` flattened: node ``(i, j, k)`` is entry
    ``(i * ny + j) * nz + k``. The grid arguments are those of ``scatter_linear_3d``. The
    rows and the values share one element type, float32 or float64; the field and the
    arithmetic are float64. A marker with a zero value deposits nothing, whatever its
    position.

    Parameters
    ----------
    px, py, pz : np.ndarray
        The positions of the markers along each axis.
    values : np.ndarray
        What each marker deposits.
    field : np.ndarray
        The node values, added to in place.
    lower_x, lower_y, lower_z : float
        The position of the first node.
    cell_size_x, cell_size_y, cell_size_z : float
        The node spacing.
    num_x, num_y, num_z : int
        The number of nodes.
    periodic_x, periodic_y, periodic_z : int
        1 for a periodic axis, 0 for a bounded one.

    Raises:
    ------
    TypeError
        If the rows and the values do not share one element type, the field is not float64
        or an array does not have one dimension.
    """
    if any(a.ndim != 1 for a in (px, py, pz, values, field)):
        raise TypeError(
            "the marker rows, the values and the field must have 1 dimension"
        )
    if len({a.dtype for a in (px, py, pz, values)}) > 1 or field.dtype != np.float64:
        raise TypeError(
            "the marker rows and the values must share one element type and the field "
            "be float64"
        )
    scatter_linear_3d(
        np.stack([px, py, pz]).astype(np.float64),
        values[None, :].astype(np.float64),
        field.reshape(-1, 1),
        lower_x, lower_y, lower_z, cell_size_x, cell_size_y, cell_size_z,
        num_x, num_y, num_z, periodic_x, periodic_y, periodic_z,
    )  # fmt: skip
