"""The NumPy version of the ``gather_nodes`` kernel (see ``gather_nodes_pyccel.py``)."""

import numpy as np

from patchwork.kernels.deposit_nodes_1d.deposit_nodes_1d_numpy import (
    cells_across_walls,
)


def gather_nodes(
    points,
    origin,
    spacing,
    cells,
    periodic,
    leaf_map,
    cell_corners,
    cell_lower,
    cell_span,
    grid,
    result,
) -> None:
    """Gather the nodal values at the points (zero outside the domain)."""
    result[:] = 0.0
    points = points[:, : result.shape[0]]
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
    leaf[~valid] = -1
    cells_across_walls(leaf, cell, local, leaf_map, origin, spacing, cells, periodic)
    valid &= leaf >= 0
    leaf = leaf[valid]
    span = cell_span[leaf]
    fx = (local[0][valid] - cell_lower[leaf, 0]) / span
    fy = (local[1][valid] - cell_lower[leaf, 1]) / span
    weights = ((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy)
    values = np.zeros(leaf.size)
    for corner, weight in enumerate(weights):
        values += weight * grid[cell_corners[leaf, corner]]
    result[valid] = values
