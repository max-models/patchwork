"""Interpolate a node field at points on a 3D patch hierarchy (cloud-in-cell).

The Pyccel version of ``gather_nodes_3d``; ``gather_nodes_3d_numpy.py`` next to
this file is the NumPy version, and the transpose of ``deposit_nodes_3d``.
"""

from math import floor

import numpy as np

EPSILON = 2.220446049250313e-16


def _across(
    local: float, cell: int, cells: int, periodic: int, origin: float, spacing: float
) -> int:
    """The cell across the lattice plane a position is on, -1 if it is on none."""
    near = floor(local + 0.5)
    tolerance = 8.0 * EPSILON * (cells + abs(origin) / spacing)
    if not (abs(local - near) <= tolerance):
        return -1
    other = int(near)
    if cell >= other:
        other = other - 1
    if other < 0:
        other = cells - 1 if periodic == 1 else -1
    elif other > cells - 1:
        other = 0 if periodic == 1 else -1
    return other


def gather_nodes_3d(
    points: "float[:,:]",
    origin: "float[:]",
    spacing: "float[:]",
    cells: "int[:]",
    periodic: "int[:]",
    leaf_map: "int[:,:,:]",
    cell_corners: "int[:,:]",
    cell_lower: "int[:,:]",
    cell_span: "int[:]",
    grid: "float[:]",
    result: "float[:]",
) -> None:
    """Gather the nodal values at the points (see the module)."""
    cell = [0, 0, 0]
    local = [0.0, 0.0, 0.0]
    across = [0, 0, 0]
    crossed = [0, 0, 0]
    for point in range(result.shape[0]):
        result[point] = 0.0
        skip = False
        for axis in range(3):
            position = (points[axis, point] - origin[axis]) / spacing[axis]
            if not (position > -1.0e300 and position < 1.0e300):
                skip = True
                break
            number = cells[axis]
            wrapped = position
            if periodic[axis] == 1:
                if not (position >= 0.0 and position < number):
                    wrapped = position - number * np.floor(position / number)
                index = int(np.floor(wrapped))
                if index > number - 1:
                    index = number - 1
                if index < 0:
                    index = 0
            else:
                if position < 0.0 or position > number:
                    skip = True
                    break
                index = int(floor(position))
                if index > number - 1:
                    index = number - 1
            cell[axis] = index
            local[axis] = wrapped
        if skip:
            continue
        leaf = leaf_map[cell[0], cell[1], cell[2]]
        if leaf < 0:
            for axis in range(3):
                across[axis] = _across(
                    local[axis],
                    cell[axis],
                    cells[axis],
                    periodic[axis],
                    origin[axis],
                    spacing[axis],
                )
            for bits in (1, 2, 4, 3, 5, 6, 7):
                if leaf < 0:
                    possible = True
                    for axis in range(3):
                        crossed[axis] = cell[axis]
                        if (bits >> axis) & 1 == 1:
                            crossed[axis] = across[axis]
                            if across[axis] < 0:
                                possible = False
                    if possible:
                        leaf = leaf_map[crossed[0], crossed[1], crossed[2]]
                    if leaf >= 0:
                        for axis in range(3):
                            if (bits >> axis) & 1 == 1:
                                if floor(local[axis] + 0.5) <= cell[axis]:
                                    local[axis] = 1.0 * across[axis] + 1.0
                                else:
                                    local[axis] = 1.0 * across[axis]
            if leaf < 0:
                continue
        span = cell_span[leaf]
        fx = (local[0] - cell_lower[leaf, 0]) / span
        fy = (local[1] - cell_lower[leaf, 1]) / span
        fz = (local[2] - cell_lower[leaf, 2]) / span
        gx = 1.0 - fx
        gy = 1.0 - fy
        gz = 1.0 - fz
        result[point] = (
            gx * gy * gz * grid[cell_corners[leaf, 0]]
            + fx * gy * gz * grid[cell_corners[leaf, 1]]
            + gx * fy * gz * grid[cell_corners[leaf, 2]]
            + fx * fy * gz * grid[cell_corners[leaf, 3]]
            + gx * gy * fz * grid[cell_corners[leaf, 4]]
            + fx * gy * fz * grid[cell_corners[leaf, 5]]
            + gx * fy * fz * grid[cell_corners[leaf, 6]]
            + fx * fy * fz * grid[cell_corners[leaf, 7]]
        )
