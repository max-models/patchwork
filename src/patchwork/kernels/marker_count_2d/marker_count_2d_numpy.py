"""The NumPy version of the ``marker_count_2d`` kernel, run without a compiler."""

from __future__ import annotations

import numpy as np


def marker_count_2d(
    x: np.ndarray,
    y: np.ndarray,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    dx: float,
    dy: float,
    nx: int,
    ny: int,
    counts: np.ndarray,
) -> None:
    """Count the points ``(x, y)`` in each cell of the uniform grid ``(nx, ny)``.

    A point on the upper bounds belongs to the last cell; points outside or
    not finite are not counted. ``counts`` is a flat ``(nx * ny,)`` grid in C
    order, zeroed here.
    """
    counts[:] = 0.0
    if not np.size(x):
        return
    inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    if not inside.any():
        return
    ix = np.floor((x[inside] - x0) / dx).astype(np.int64)
    iy = np.floor((y[inside] - y0) / dy).astype(np.int64)
    np.clip(ix, 0, nx - 1, out=ix)
    np.clip(iy, 0, ny - 1, out=iy)
    counts[:] += np.bincount(ix * ny + iy, minlength=nx * ny)
