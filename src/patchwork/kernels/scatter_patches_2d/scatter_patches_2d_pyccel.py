"""Linear deposit of marker charges into the nodes of many 2D patches at once.

The Pyccel version (CPU) of the ``scatter_patches_2d`` kernel; see the C++
version next to this file for the interface. A marker outside the domain, in a
gap, or with a non-finite position deposits nothing; one on the wall of a gap
(within 8 eps of a lattice plane) deposits into the leaf cell across it, with
the wall as the end of its cell. The map gives the local patch (``-1`` in a gap,
``-2`` on another rank, which sets ``status[0] = 1``). The arithmetic is double.
"""

from math import floor
from typing import TypeVar

import numpy as np

S = TypeVar("S", "float32", "float64")

#: The spacing of float64 at 1.
EPSILON = 2.220446049250313e-16


def _across(
    local: float,
    cell: int,
    cells: int,
    periodic: int,
    origin: float,
    spacing: float,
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


def scatter_patches_2d(
    points: "S[:,:]",  # noqa: F821
    values: "S[:]",  # noqa: F821
    origin: "float[:]",
    spacing: "float[:]",
    cells: "int[:]",
    periodic: "int[:]",
    map_shift: int,
    patch_map: "int32[:]",
    patch_base: "int[:]",
    patch_strides: "int[:,:]",
    patch_shift: "int32[:]",
    patch_inv_span: "float[:]",
    field: "float[:]",
    status: "int[:]",
) -> None:
    """Add the charges of the markers to ``field`` (see the module)."""
    num_x = cells[0]
    num_y = cells[1]
    map_y = num_y >> map_shift
    nx = 1.0 * num_x
    ny = 1.0 * num_y
    inverse_x = 1.0 / spacing[0]
    inverse_y = 1.0 / spacing[1]
    origin_x = origin[0]
    origin_y = origin[1]
    for point in range(values.shape[0]):
        position_x = (float(points[0, point]) - origin_x) * inverse_x
        position_y = (float(points[1, point]) - origin_y) * inverse_y
        if not (position_x > -1.0e300 and position_x < 1.0e300):
            continue
        if not (position_y > -1.0e300 and position_y < 1.0e300):
            continue
        local_x = position_x
        local_y = position_y
        if periodic[0] == 1:
            if not (position_x >= 0.0 and position_x < nx):
                local_x = position_x - nx * np.floor(position_x / nx)
            cell_x = int(np.floor(local_x))
            if cell_x > num_x - 1:
                cell_x = num_x - 1
            if cell_x < 0:
                cell_x = 0
        else:
            if position_x < 0.0 or position_x > nx:
                continue
            cell_x = int(position_x)
            if cell_x > num_x - 1:
                cell_x = num_x - 1
        if periodic[1] == 1:
            if not (position_y >= 0.0 and position_y < ny):
                local_y = position_y - ny * np.floor(position_y / ny)
            cell_y = int(np.floor(local_y))
            if cell_y > num_y - 1:
                cell_y = num_y - 1
            if cell_y < 0:
                cell_y = 0
        else:
            if position_y < 0.0 or position_y > ny:
                continue
            cell_y = int(position_y)
            if cell_y > num_y - 1:
                cell_y = num_y - 1
        patch = int(patch_map[(cell_x >> map_shift) * map_y + (cell_y >> map_shift)])
        if patch < 0:
            if patch == -2:
                status[0] = 1
                continue
            across_x = _across(
                local_x, cell_x, num_x, periodic[0], origin_x, spacing[0]
            )
            across_y = _across(
                local_y, cell_y, num_y, periodic[1], origin_y, spacing[1]
            )
            cross_x = 0
            cross_y = 0
            found = -1
            if across_x >= 0:
                q = int(
                    patch_map[(across_x >> map_shift) * map_y + (cell_y >> map_shift)]
                )
                if q >= 0:
                    found = q
                    cross_x = 1
            if found < 0 and across_y >= 0:
                q = int(
                    patch_map[(cell_x >> map_shift) * map_y + (across_y >> map_shift)]
                )
                if q >= 0:
                    found = q
                    cross_y = 1
            if found < 0 and across_x >= 0 and across_y >= 0:
                q = int(
                    patch_map[(across_x >> map_shift) * map_y + (across_y >> map_shift)]
                )
                if q >= 0:
                    found = q
                    cross_x = 1
                    cross_y = 1
            if found < 0:
                continue
            patch = int(found)
            if cross_x == 1:
                if floor(local_x + 0.5) <= cell_x:
                    local_x = 1.0 * across_x + 1.0
                else:
                    local_x = 1.0 * across_x
                cell_x = across_x
            if cross_y == 1:
                if floor(local_y + 0.5) <= cell_y:
                    local_y = 1.0 * across_y + 1.0
                else:
                    local_y = 1.0 * across_y
                cell_y = across_y
        shift = patch_shift[patch]
        node_x = cell_x >> shift
        node_y = cell_y >> shift
        lower_x = node_x << shift
        lower_y = node_y << shift
        sx = patch_strides[patch, 0]
        sy = patch_strides[patch, 1]
        inverse = patch_inv_span[patch]
        fraction_x = (local_x - lower_x) * inverse
        fraction_y = (local_y - lower_y) * inverse
        base = patch_base[patch] + node_x * sx + node_y * sy
        value = float(values[point])
        lower = (1.0 - fraction_y) * value
        upper = fraction_y * value
        field[base] += (1.0 - fraction_x) * lower
        field[base + sx] += fraction_x * lower
        field[base + sy] += (1.0 - fraction_x) * upper
        field[base + sx + sy] += fraction_x * upper
