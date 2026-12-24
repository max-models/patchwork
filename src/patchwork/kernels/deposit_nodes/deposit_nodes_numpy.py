"""The NumPy version of the ``deposit_nodes`` kernel (see ``deposit_nodes_pyccel.py``)."""

import numpy as np

from patchwork.kernels.deposit_nodes_1d.deposit_nodes_1d_numpy import (
    cells_across_walls,
)


def deposit_nodes(
    points,
    charges,
    origin,
    spacing,
    cells,
    periodic,
    leaf_map,
    cell_corners,
    cell_lower,
    cell_span,
    cell_patch,
    found,
    charge,
) -> None:
    """Add the charges of the points to ``charge`` and their patches to ``found``."""
    points = points[:, : charges.shape[0]]  # points may have room to spare
    position = (points - origin[:, None]) / spacing[:, None]
    valid = np.isfinite(position).all(axis=0)
    cell, local = [], []
    for axis in range(2):
        index = np.floor(np.where(valid, position[axis], 0.0)).astype(np.int64)
        if periodic[axis]:
            index = index % cells[axis]
            wrapped = position[axis] - cells[axis] * np.floor(
                position[axis] / cells[axis]
            )
        else:
            valid &= (position[axis] >= 0.0) & (position[axis] <= cells[axis])
            index = np.clip(index, 0, cells[axis] - 1)
            wrapped = position[axis]
        cell.append(index)
        local.append(wrapped)
    leaf = leaf_map[cell[0], cell[1]]
    found[:] = np.where(valid & (leaf >= 0), cell_patch[np.maximum(leaf, 0)], -1)
    # a point that is not valid takes no leaf cell: not finite, or beyond a face
    leaf[~valid] = 0
    cells_across_walls(leaf, cell, local, leaf_map, origin, spacing, cells, periodic)
    valid &= leaf >= 0
    leaf = leaf[valid]
    span = cell_span[leaf]
    fx = (local[0][valid] - cell_lower[leaf, 0]) / span
    fy = (local[1][valid] - cell_lower[leaf, 1]) / span
    value = charges[valid]
    weights = ((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy)
    for corner, weight in enumerate(weights):
        charge += np.bincount(
            cell_corners[leaf, corner], weights=weight * value, minlength=charge.size
        )
