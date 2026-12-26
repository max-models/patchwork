"""The charges of point particles on the nodes of a 3D composite mesh (cloud-in-cell).

The Pyccel version (CPU) of the ``deposit_nodes_3d`` kernel; ``deposit_nodes_3d_numpy.py``
next to this file is the NumPy version, with the same arguments. Loaded by
`patchwork.kernels.deposit_nodes_3d`, compiled with Pyccel on first use; called by
`CompositeNodes.deposit`.

The box version of ``deposit_nodes`` (see there): ``points`` is ``(3, n)``, ``leaf_map``
``(nx, ny, nz)`` (-1 outside the domain), ``cell_corners`` ``(cells, 8)`` with the x
offset varying fastest, then y, then z. A point on a lattice plane (within the rounding of
its position) whose cell is outside the domain takes a cell across it: along x, y, z,
then xy, xz, yz, then xyz. A
periodic axis wraps; beyond a non-periodic face, or NaN, a point deposits nothing. Its
charge is spread over the eight corners of its leaf cell with the trilinear weights.
``found`` gets the patch of every point, and OpenMP splits the points over per-thread
buffers, as in ``deposit_nodes``.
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


def _deposit_chunk_3d(
    points: "float[:,:]",
    charges: "float[:]",
    origin: "float[:]",
    spacing: "float[:]",
    cells: "int[:]",
    periodic: "int[:]",
    leaf_map: "int[:,:,:]",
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
    cell = zeros(3, dtype=int)
    local = zeros(3)
    across = zeros(3, dtype=int)
    crossed = zeros(3, dtype=int)
    for point in range(first, last):
        found[point] = -1
        skip = False
        for axis in range(3):
            position = (points[axis, point] - origin[axis]) / spacing[axis]
            # NaN (and infinite) positions deposit nothing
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
        if leaf >= 0:
            found[point] = cell_patch[leaf]
        else:
            # in a gap: on its wall, a cell across it, and the wall as its end
            for axis in range(3):
                across[axis] = _across(
                    local[axis],
                    cell[axis],
                    cells[axis],
                    periodic[axis],
                    origin[axis],
                    spacing[axis],
                )
            # the axes to cross, as bits: x, y, z, xy, xz, yz, xyz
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
                                    local[axis] = across[axis] + 1.0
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
        value = charges[point]
        buffer[row, cell_corners[leaf, 0]] += gx * gy * gz * value
        buffer[row, cell_corners[leaf, 1]] += fx * gy * gz * value
        buffer[row, cell_corners[leaf, 2]] += gx * fy * gz * value
        buffer[row, cell_corners[leaf, 3]] += fx * fy * gz * value
        buffer[row, cell_corners[leaf, 4]] += gx * gy * fz * value
        buffer[row, cell_corners[leaf, 5]] += fx * gy * fz * value
        buffer[row, cell_corners[leaf, 6]] += gx * fy * fz * value
        buffer[row, cell_corners[leaf, 7]] += fx * fy * fz * value


def deposit_nodes_3d(
    points: "float[:,:]",
    charges: "float[:]",
    origin: "float[:]",
    spacing: "float[:]",
    cells: "int[:]",
    periodic: "int[:]",
    leaf_map: "int[:,:,:]",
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
        _deposit_chunk_3d(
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
