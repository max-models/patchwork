"""The charges of point particles on the nodes of a 1D composite mesh (cloud-in-cell).

The Pyccel version (CPU) of the ``deposit_nodes_1d`` kernel; ``deposit_nodes_1d_numpy.py``
next to this file is the NumPy version, with the same arguments. Loaded by
`patchwork.kernels.deposit_nodes_1d`, compiled with Pyccel on first use; called by
`CompositeNodes.deposit`.

The line version of ``deposit_nodes`` (see there): ``points`` is ``(1, n)``, ``leaf_map``
``(nx,)`` (-1 outside the domain), ``cell_corners`` ``(cells, 2)`` (lower, upper). A point
on a node (within the rounding of its position) whose cell is outside the domain takes the
cell across it. A periodic axis wraps;
beyond a non-periodic face, or NaN, a point deposits nothing. Its charge is split between
the two ends of its leaf cell with the linear weights of its position in the cell.
``found`` gets the patch of every point (see ``deposit_nodes``).
"""

from math import floor

import numpy as np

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
    """The cell across the lattice plane a position is on, -1 if it is on none.

    On a plane is within ``8 eps (cells + |origin| / spacing)`` of it, from either side.
    """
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


def deposit_nodes_1d(
    points: "float[:,:]",
    charges: "float[:]",
    origin: "float[:]",
    spacing: "float[:]",
    cells: "int[:]",
    periodic: "int[:]",
    leaf_map: "int[:]",
    cell_corners: "int[:,:]",
    cell_lower: "int[:,:]",
    cell_span: "int[:]",
    cell_patch: "int[:]",
    found: "int[:]",
    charge: "float[:]",
) -> None:
    """Add the charges of the points to ``charge`` and find their patches (see the module)."""
    num_x = cells[0]
    # the first charges.shape[0] columns: points may have room to spare
    for point in range(charges.shape[0]):
        found[point] = -1
        position_x = (points[0, point] - origin[0]) / spacing[0]
        # NaN (and infinite) positions deposit nothing (Pyccel folds x == x to True)
        if not (position_x > -1.0e300 and position_x < 1.0e300):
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
            cell_x = int(floor(position_x))
            if cell_x > num_x - 1:
                cell_x = num_x - 1
        leaf = leaf_map[cell_x]
        if leaf >= 0:
            found[point] = cell_patch[leaf]
        else:
            # in a gap: on its wall, the cell across it, and the wall as its end
            across_x = _across(
                local_x, cell_x, num_x, periodic[0], origin[0], spacing[0]
            )
            plane_x = 1.0 * across_x
            if floor(local_x + 0.5) <= cell_x:
                plane_x = across_x + 1.0
            if across_x >= 0:
                leaf = leaf_map[across_x]
                local_x = plane_x
            if leaf < 0:
                continue
        fraction_x = (local_x - cell_lower[leaf, 0]) / cell_span[leaf]
        value = charges[point]
        charge[cell_corners[leaf, 0]] += (1.0 - fraction_x) * value
        charge[cell_corners[leaf, 1]] += fraction_x * value
