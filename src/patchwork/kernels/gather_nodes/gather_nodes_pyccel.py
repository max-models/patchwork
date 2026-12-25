"""Interpolate a node field at points on a patch hierarchy (cloud-in-cell).

The Pyccel version (CPU) of the ``gather_nodes`` kernel; ``gather_nodes_numpy.py``
next to this file is the NumPy version. It is the transpose of ``deposit_nodes``:
the same leaf lookup, weights and corners, reading a value instead of adding a
charge. ``result[point]`` is zero for a point outside the domain.
"""

from math import floor

import numpy as np


def _across(
    local: float, cell: int, cells: int, periodic: int, origin: float, spacing: float
) -> int:
    """The cell across the lattice plane a position is on, -1 if it is on none."""
    near = floor(local + 0.5)
    tolerance = 8.0 * 2.220446049250313e-16 * (cells + abs(origin) / spacing)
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


def gather_nodes(
    points: "float[:,:]",
    origin: "float[:]",
    spacing: "float[:]",
    cells: "int[:]",
    periodic: "int[:]",
    leaf_map: "int[:,:]",
    cell_corners: "int[:,:]",
    cell_lower: "int[:,:]",
    cell_span: "int[:]",
    grid: "float[:]",
    result: "float[:]",
) -> None:
    """Gather the nodal values at the points (see the module)."""
    num_x = cells[0]
    num_y = cells[1]
    inverse_x = 1.0 / spacing[0]
    inverse_y = 1.0 / spacing[1]
    for point in range(result.shape[0]):
        result[point] = 0.0
        position_x = (points[0, point] - origin[0]) * inverse_x
        position_y = (points[1, point] - origin[1]) * inverse_y
        if not (position_x > -1.0e300 and position_x < 1.0e300):
            continue
        if not (position_y > -1.0e300 and position_y < 1.0e300):
            continue
        cell_x = int(floor(position_x))
        cell_y = int(floor(position_y))
        local_x = position_x
        local_y = position_y
        if periodic[0] == 1:
            if not (position_x >= 0.0 and position_x < num_x):
                local_x = position_x - num_x * np.floor(position_x / num_x)
            cell_x = int(np.floor(local_x))
            if cell_x > num_x - 1:
                cell_x = num_x - 1
            if cell_x < 0:
                cell_x = 0
        else:
            if position_x < 0.0 or position_x > num_x:
                continue
            if cell_x > num_x - 1:
                cell_x = num_x - 1
        if periodic[1] == 1:
            if not (position_y >= 0.0 and position_y < num_y):
                local_y = position_y - num_y * np.floor(position_y / num_y)
            cell_y = int(np.floor(local_y))
            if cell_y > num_y - 1:
                cell_y = num_y - 1
            if cell_y < 0:
                cell_y = 0
        else:
            if position_y < 0.0 or position_y > num_y:
                continue
            if cell_y > num_y - 1:
                cell_y = num_y - 1
        leaf = leaf_map[cell_x, cell_y]
        if leaf < 0:
            across_x = _across(
                local_x, cell_x, num_x, periodic[0], origin[0], spacing[0]
            )
            plane_x = 1.0 * across_x
            if floor(local_x + 0.5) <= cell_x:
                plane_x = across_x + 1.0
            across_y = _across(
                local_y, cell_y, num_y, periodic[1], origin[1], spacing[1]
            )
            plane_y = 1.0 * across_y
            if floor(local_y + 0.5) <= cell_y:
                plane_y = across_y + 1.0
            if across_x >= 0:
                leaf = leaf_map[across_x, cell_y]
                if leaf >= 0:
                    local_x = plane_x
            if leaf < 0 and across_y >= 0:
                leaf = leaf_map[cell_x, across_y]
                if leaf >= 0:
                    local_y = plane_y
            if leaf < 0 and across_x >= 0 and across_y >= 0:
                leaf = leaf_map[across_x, across_y]
                local_x = plane_x
                local_y = plane_y
            if leaf < 0:
                continue
        span = cell_span[leaf]
        fraction_x = (local_x - cell_lower[leaf, 0]) / span
        fraction_y = (local_y - cell_lower[leaf, 1]) / span
        result[point] = (
            (1.0 - fraction_x) * (1.0 - fraction_y) * grid[cell_corners[leaf, 0]]
            + fraction_x * (1.0 - fraction_y) * grid[cell_corners[leaf, 1]]
            + (1.0 - fraction_x) * fraction_y * grid[cell_corners[leaf, 2]]
            + fraction_x * fraction_y * grid[cell_corners[leaf, 3]]
        )
