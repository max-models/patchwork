"""Linear deposit of marker charges into the nodes of many 3D patches at once.

The Pyccel version (CPU) of the ``scatter_patches_3d`` kernel; see the C++
version next to this file for the interface. A marker outside the domain, in a
gap, or with a non-finite position deposits nothing; one on the wall of a gap
(within 8 eps of a lattice plane) deposits into the leaf cell across it, with
the wall as the end of its cell. The map gives the local patch (``-1`` in a gap,
``-2`` on another rank, which sets ``status[0] = 1``). The arithmetic is double.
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


def scatter_patches_3d(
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
    num_z = cells[2]
    map_y = num_y >> map_shift
    map_z = num_z >> map_shift
    low_x = origin[0]
    high_x = origin[3]
    low_y = origin[1]
    high_y = origin[4]
    low_z = origin[2]
    high_z = origin[5]
    for point in range(values.shape[0]):
        x = float(points[0, point])
        if periodic[0] == 1 and not (x >= low_x and x < high_x):
            if not (abs((x - low_x) / spacing[0]) < 1.0e300):
                continue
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
            if not (abs((y - low_y) / spacing[1]) < 1.0e300):
                continue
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
        z = float(points[2, point])
        if periodic[2] == 1 and not (z >= low_z and z < high_z):
            if not (abs((z - low_z) / spacing[2]) < 1.0e300):
                continue
            z = low_z + (z - low_z) % (high_z - low_z)
            if z > high_z:
                z = high_z
        # also False for NaN
        if not (z >= low_z and z <= high_z):
            continue
        local_z = (z - low_z) / spacing[2]
        cell_z = int(local_z)
        if cell_z > num_z - 1:
            cell_z = num_z - 1
        patch = int(
            patch_map[
                ((cell_x >> map_shift) * map_y + (cell_y >> map_shift)) * map_z
                + (cell_z >> map_shift)
            ]
        )
        if patch < 0:
            if patch == -2:
                status[0] = 1
                continue
            across_x = _across(local_x, cell_x, num_x, periodic[0], low_x, spacing[0])
            across_y = _across(local_y, cell_y, num_y, periodic[1], low_y, spacing[1])
            across_z = _across(local_z, cell_z, num_z, periodic[2], low_z, spacing[2])
            # the axes to cross, as bits: x, y, z, xy, xz, yz, xyz
            for bits in (1, 2, 4, 3, 5, 6, 7):
                if patch < 0:
                    # (Pyccel writes (bits & 2) == 2 to C without the parentheses)
                    bit_x = bits & 1
                    bit_y = bits & 2
                    bit_z = bits & 4
                    if bit_x != 0 and across_x < 0:
                        continue
                    if bit_y != 0 and across_y < 0:
                        continue
                    if bit_z != 0 and across_z < 0:
                        continue
                    crossed_x = across_x if bit_x != 0 else cell_x
                    crossed_y = across_y if bit_y != 0 else cell_y
                    crossed_z = across_z if bit_z != 0 else cell_z
                    q = int(
                        patch_map[
                            (
                                (crossed_x >> map_shift) * map_y
                                + (crossed_y >> map_shift)
                            )
                            * map_z
                            + (crossed_z >> map_shift)
                        ]
                    )
                    if q >= 0:
                        patch = int(q)
                        if bit_x != 0:
                            if floor(local_x + 0.5) <= cell_x:
                                local_x = 1.0 * across_x + 1.0
                            else:
                                local_x = 1.0 * across_x
                            cell_x = across_x
                        if bit_y != 0:
                            if floor(local_y + 0.5) <= cell_y:
                                local_y = 1.0 * across_y + 1.0
                            else:
                                local_y = 1.0 * across_y
                            cell_y = across_y
                        if bit_z != 0:
                            if floor(local_z + 0.5) <= cell_z:
                                local_z = 1.0 * across_z + 1.0
                            else:
                                local_z = 1.0 * across_z
                            cell_z = across_z
            if patch < 0:
                continue
        shift = patch_shift[patch]
        node_x = cell_x >> shift
        node_y = cell_y >> shift
        node_z = cell_z >> shift
        lower_x = node_x << shift
        lower_y = node_y << shift
        lower_z = node_z << shift
        sx = patch_strides[patch, 0]
        sy = patch_strides[patch, 1]
        sz = patch_strides[patch, 2]
        inverse = patch_inv_span[patch]
        fx = (local_x - lower_x) * inverse
        fy = (local_y - lower_y) * inverse
        fz = (local_z - lower_z) * inverse
        base = patch_base[patch] + node_x * sx + node_y * sy + node_z * sz
        gx = 1.0 - fx
        gy = 1.0 - fy
        gz = 1.0 - fz
        value = float(values[point])
        w00 = gx * gy * value
        w10 = fx * gy * value
        w01 = gx * fy * value
        w11 = fx * fy * value
        field[base] += w00 * gz
        field[base + sx] += w10 * gz
        field[base + sy] += w01 * gz
        field[base + sx + sy] += w11 * gz
        top = base + sz
        field[top] += w00 * fz
        field[top + sx] += w10 * fz
        field[top + sy] += w01 * fz
        field[top + sx + sy] += w11 * fz
