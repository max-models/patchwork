"""Linear gather from the nodes of many 2D patches at once.

The Pyccel version (CPU) of the ``gather_patches_2d`` kernel; see the C++
version next to this file for the interface. It is the transpose of
``scatter_patches_2d``: a marker outside the domain, in a gap or on the wall of
a gap follows the same rule and gathers zero if no local patch holds it. The map
gives the local patch (``-1`` in a gap, ``-2`` on another rank, which sets
``status[0] = 1``). The arithmetic is double.
"""

from math import floor
from typing import TypeVar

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


def gather_patches_2d(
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
    num_y = cells[1]
    map_y = num_y >> map_shift
    low_x = origin[0]
    high_x = origin[2]
    low_y = origin[1]
    high_y = origin[3]
    for point in range(result.shape[0]):
        result[point] = 0.0
        x = float(points[0, point])
        if periodic[0] == 1 and not (x >= low_x and x < high_x):
            x = low_x + (x - low_x) % (high_x - low_x)
            if x > high_x:
                x = high_x
        # also False for NaN
        if not (x >= low_x and x <= high_x):
            continue
        local_x = (x - low_x) / spacing[0]
        cell_x = int(local_x)
        if cell_x > num_x - 1:
            cell_x = num_x - 1
        y = float(points[1, point])
        if periodic[1] == 1 and not (y >= low_y and y < high_y):
            y = low_y + (y - low_y) % (high_y - low_y)
            if y > high_y:
                y = high_y
        # also False for NaN
        if not (y >= low_y and y <= high_y):
            continue
        local_y = (y - low_y) / spacing[1]
        cell_y = int(local_y)
        if cell_y > num_y - 1:
            cell_y = num_y - 1
        patch = int(patch_map[(cell_x >> map_shift) * map_y + (cell_y >> map_shift)])
        if patch < 0:
            if patch == -2:
                status[0] = 1
                continue
            across_x = _across(local_x, cell_x, num_x, periodic[0], low_x, spacing[0])
            across_y = _across(local_y, cell_y, num_y, periodic[1], low_y, spacing[1])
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
        gx = 1.0 - fraction_x
        gy = 1.0 - fraction_y
        result[point] = (
            gx * gy * field[base]
            + fraction_x * gy * field[base + sx]
            + gx * fraction_y * field[base + sy]
            + fraction_x * fraction_y * field[base + sx + sy]
        )
