"""The charges of point particles on the nodes of a 2D composite mesh (cloud-in-cell).

The Pyccel version (CPU) of the ``deposit_nodes`` kernel; ``deposit_nodes_numpy.py``
next to this file is the NumPy version, with the same arguments. Loaded by
`patchwork.kernels.deposit_nodes`, compiled with Pyccel on first use; called by
`CompositeNodes.deposit`.

``points`` is ``(2, m)``, of which the first ``n`` columns are deposited, ``n`` the
length of ``charges`` (a store with room for more points needs no copy). Each point is found in the leaf cell over its cell of the
finest lattice (``leaf_map``, ``(nx, ny)``, -1 outside the domain), as in
``CompositeNodes.cell_weights``: a point on a lattice line (within the rounding of
its position) whose cell is outside the domain takes the cell across the line (along x,
then y, then both). A periodic axis wraps; beyond a non-periodic face a point deposits nothing. Its charge is spread over
the four corners of the leaf cell (``cell_corners``, lower-left, lower-right,
upper-left, upper-right) with the bilinear weights of its position in the cell
(``cell_lower`` and ``cell_span``, on the finest lattice), and added to ``charge``.

``found`` gets the patch of every point, as `AMRHierarchy.locate` finds it: the patch
of the leaf cell over its lattice cell (``cell_patch``), before the rule for walls,
and -1 for a point outside the domain.

With OpenMP the points are split over the threads in contiguous chunks, each
depositing into its own row of a buffer, and the rows are summed into ``charge`` in
thread order: no atomic updates, and the result is reproducible for a given number of
threads. Few points (fewer than the nodes, or than ``MIN_PARALLEL_POINTS``) are
deposited serially.
"""

from math import floor

import numpy as np
from numpy import zeros
from pyccel.stdlib.internal.openmp import omp_get_max_threads

#: The spacing of float64 at 1.
EPSILON = 2.220446049250313e-16

#: Fewest points worth the per-thread buffers.
MIN_PARALLEL_POINTS = 20000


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


def _deposit_chunk(
    points: "float[:,:]",
    charges: "float[:]",
    origin: "float[:]",
    spacing: "float[:]",
    cells: "int[:]",
    periodic: "int[:]",
    leaf_map: "int[:,:]",
    cell_corners: "int[:,:]",
    cell_lower: "int[:,:]",
    cell_span: "int[:]",
    cell_patch: "int[:]",
    found: "int[:]",
    buffer: "float[:,:]",
    row: int,
    first: int,
    last: int,
) -> None:
    """Deposit the points ``first`` to ``last`` into row ``row`` of ``buffer``, find their patches."""
    num_x = cells[0]
    num_y = cells[1]
    inverse_x = 1.0 / spacing[0]
    inverse_y = 1.0 / spacing[1]
    for point in range(first, last):
        found[point] = -1
        position_x = (points[0, point] - origin[0]) * inverse_x
        position_y = (points[1, point] - origin[1]) * inverse_y
        # NaN (and infinite) positions deposit nothing (Pyccel folds x == x to True)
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
        value = charges[point]
        lower_y = (1.0 - fraction_y) * value
        upper_y = fraction_y * value
        buffer[row, cell_corners[leaf, 0]] += (1.0 - fraction_x) * lower_y
        buffer[row, cell_corners[leaf, 1]] += fraction_x * lower_y
        buffer[row, cell_corners[leaf, 2]] += (1.0 - fraction_x) * upper_y
        buffer[row, cell_corners[leaf, 3]] += fraction_x * upper_y


def deposit_nodes(
    points: "float[:,:]",
    charges: "float[:]",
    origin: "float[:]",
    spacing: "float[:]",
    cells: "int[:]",
    periodic: "int[:]",
    leaf_map: "int[:,:]",
    cell_corners: "int[:,:]",
    cell_lower: "int[:,:]",
    cell_span: "int[:]",
    cell_patch: "int[:]",
    found: "int[:]",
    charge: "float[:]",
) -> None:
    """Add the charges of the points to ``charge`` and find their patches (see the module)."""
    # the first charges.shape[0] columns: points may have room to spare
    num_points = charges.shape[0]
    num_nodes = charge.shape[0]
    num_threads = int(omp_get_max_threads())
    if num_points < MIN_PARALLEL_POINTS or num_points < num_nodes:
        num_threads = 1
    chunk = (num_points + num_threads - 1) // num_threads
    buffer = zeros((num_threads, num_nodes))
    # a loop over the shares: the team may be smaller than asked for
    # fmt: off
    #$ omp parallel for num_threads(num_threads) private(first, last) schedule(static)
    # fmt: on
    for thread in range(num_threads):
        first = min(thread * chunk, num_points)
        last = min(first + chunk, num_points)
        _deposit_chunk(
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
            buffer,
            thread,
            first,
            last,
        )
    # fmt: off
    #$ omp parallel for private(thread, total)
    # fmt: on
    for node in range(num_nodes):
        total = 0.0
        for thread in range(num_threads):
            total += buffer[thread, node]
        charge[node] += total
