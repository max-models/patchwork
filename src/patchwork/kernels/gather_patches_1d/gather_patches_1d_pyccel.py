"""Linear gather from the nodes of many 1D patches at once.

The Pyccel version (CPU) of the ``gather_patches_1d`` kernel; see the C++
version next to this file for the interface. It is the transpose of
``scatter_patches_1d``: a marker outside the domain, in a gap or on the wall of
a gap follows the same rule and gathers zero if no local patch holds it. The map
gives the local patch (``-1`` in a gap, ``-2`` on another rank, which sets
``status[0] = 1``). The arithmetic is double.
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


def gather_patches_1d(
    points: "S[:,:]",  # noqa: F821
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
    result: "float[:]",
    status: "int[:]",
) -> None:
    """Gather the field at the markers into ``result`` (see the module)."""
    num_x = cells[0]
    inverse_x = 1.0 / spacing[0]
    origin_x = origin[0]
    for point in range(result.shape[0]):
        result[point] = 0.0
        position_x = (float(points[0, point]) - origin_x) * inverse_x
        if not np.isfinite(position_x):
            continue
        local_x = position_x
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
            cell_x = int(position_x)
            if cell_x > num_x - 1:
                cell_x = num_x - 1
        patch = int(patch_map[cell_x >> map_shift])
        if patch < 0:
            across_x = _across(
                local_x, cell_x, num_x, periodic[0], origin_x, spacing[0]
            )
            if across_x < 0:
                if patch == -2:
                    status[0] = 1
                continue
            found = int(patch_map[across_x >> map_shift])
            if found < 0:
                if patch == -2:
                    status[0] = 1
                continue
            patch = int(found)
            if floor(local_x + 0.5) <= cell_x:
                local_x = 1.0 * across_x + 1.0
            else:
                local_x = 1.0 * across_x
            cell_x = across_x
        shift = patch_shift[patch]
        node = cell_x >> shift
        lower = node << shift
        sx = patch_strides[patch, 0]
        fraction_x = (local_x - lower) * patch_inv_span[patch]
        base = patch_base[patch] + node * sx
        result[point] = (1.0 - fraction_x) * field[base] + fraction_x * field[base + sx]
