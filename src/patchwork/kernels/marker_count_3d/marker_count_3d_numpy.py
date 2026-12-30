"""The NumPy version of the ``marker_count_3d`` kernel, run without a compiler."""

from __future__ import annotations

import numpy as np


def marker_count_3d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    dx: float,
    dy: float,
    dz: float,
    nx: int,
    ny: int,
    nz: int,
    counts: np.ndarray,
) -> None:
    """Count the points ``(x, y, z)`` in each cell of the uniform grid ``(nx, ny, nz)``.

    A point on the upper bounds belongs to the last cell; points outside or
    not finite are not counted. ``counts`` is a flat ``(nx * ny * nz,)`` grid
    in C order, zeroed here.
    """
    counts[:] = 0.0
    if not np.size(x):
        return
    inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1)
    if not inside.any():
        return
    ix = np.floor((x[inside] - x0) / dx).astype(np.int64)
    iy = np.floor((y[inside] - y0) / dy).astype(np.int64)
    iz = np.floor((z[inside] - z0) / dz).astype(np.int64)
    np.clip(ix, 0, nx - 1, out=ix)
    np.clip(iy, 0, ny - 1, out=iy)
    np.clip(iz, 0, nz - 1, out=iz)
    counts[:] += np.bincount((ix * ny + iy) * nz + iz, minlength=nx * ny * nz)
