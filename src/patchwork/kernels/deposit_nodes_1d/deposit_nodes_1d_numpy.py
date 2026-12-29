"""The NumPy version of the ``deposit_nodes_1d`` kernel (see ``deposit_nodes_1d_pyccel.py``).

Written for any number of axes; ``deposit_nodes_3d_numpy.py`` uses it too.
"""

import itertools

import numpy as np


def cells_across_walls(leaf, cell, local, leaf_map, origin, spacing, cells, periodic):
    """Give the points without a leaf cell the one across a lattice plane they are on.

    A point on the wall of a gap in the domain may have its lattice cell in the gap: the
    cell above the plane it is on, or the one below by rounding. It takes a leaf cell on
    the other side of the plane (along x, y, z, then two axes, then all), and its
    position in ``local`` becomes the plane's. A point is on a plane within
    ``8 eps (cells + |origin| / spacing)``, the rounding of its position. Changes ``leaf``
    ``(k,)`` and ``local`` (one array per axis) in place; ``cell`` the lattice cells.
    """
    lost = np.flatnonzero(leaf < 0)
    if not lost.size:
        return
    ndim = len(cell)
    across, plane, on_plane = [], [], []
    for axis in range(ndim):
        number = cells[axis]
        tolerance = (
            8.0 * np.finfo(float).eps * (number + abs(origin[axis]) / spacing[axis])
        )
        position = local[axis][lost]
        near = np.floor(position + 0.5)
        on = np.abs(position - near) <= tolerance
        near = np.where(on, near, 0.0).astype(np.int64)
        below = cell[axis][lost] >= near
        other = near - below
        if periodic[axis]:
            other = other % number
        else:
            on &= (other >= 0) & (other < number)
        across.append(np.where(on, other, 0))
        plane.append(other + below)  # an end of the cell across it
        on_plane.append(on)
    steps = sorted(
        (step for step in itertools.product((0, 1), repeat=ndim) if any(step)),
        key=lambda step: (sum(step), step[::-1]),
    )
    for step in steps:
        missing = leaf[lost] < 0
        for axis in range(ndim):
            if step[axis]:
                missing &= on_plane[axis]
        index = tuple(
            np.where(step[axis], across[axis], cell[axis][lost]) for axis in range(ndim)
        )
        found = np.flatnonzero(missing & (leaf_map[index] >= 0))
        leaf[lost[found]] = leaf_map[tuple(values[found] for values in index)]
        for axis in range(ndim):
            if step[axis]:
                local[axis][lost[found]] = plane[axis][found]


def _deposit(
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
    charge,
    inverse_span: bool = False,
) -> None:
    """Add the charges of the points to ``charge``, with ``found`` if it is given.

    The fast kernels take the inverse spans of the leaf cells in ``cell_span``.
    """
    ndim = points.shape[0]
    points = points[:, : charges.shape[0]]  # points may have room to spare
    position = (points - origin[:, None]) / spacing[:, None]
    valid = ((position > -1.0e300) & (position < 1.0e300)).all(axis=0)
    cell, local = [], []
    for axis in range(ndim):
        safe = np.where(valid, position[axis], 0.0)
        if periodic[axis]:
            wrapped = safe - cells[axis] * np.floor(safe / cells[axis])
            index = np.clip(np.floor(wrapped).astype(np.int64), 0, cells[axis] - 1)
        else:
            valid &= (safe >= 0.0) & (safe <= cells[axis])
            wrapped = safe
            index = np.clip(np.floor(safe).astype(np.int64), 0, cells[axis] - 1)
        cell.append(index)
        local.append(wrapped)
    leaf = leaf_map[tuple(cell)]
    if found is not None:
        found[:] = np.where(valid & (leaf >= 0), cell_patch[np.maximum(leaf, 0)], -1)
    # a point that is not valid takes no leaf cell: not finite, or beyond a face
    leaf[~valid] = 0
    cells_across_walls(leaf, cell, local, leaf_map, origin, spacing, cells, periodic)
    valid &= leaf >= 0
    leaf = leaf[valid]
    span = cell_span[leaf]
    if inverse_span:
        fraction = [(local[a][valid] - cell_lower[leaf, a]) * span for a in range(ndim)]
    else:
        fraction = [(local[a][valid] - cell_lower[leaf, a]) / span for a in range(ndim)]
    value = charges[valid]
    for corner in range(2**ndim):
        weight = value.copy()
        for axis in range(ndim):
            upper = (corner >> axis) & 1
            weight *= fraction[axis] if upper else 1.0 - fraction[axis]
        charge += np.bincount(
            cell_corners[leaf, corner], weights=weight, minlength=charge.size
        )


def deposit_nodes_any(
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
    charge,
) -> None:
    """Add the charges of the points to ``charge``, on a mesh of ``points.shape[0]`` axes.

    ``found`` gets the patch of every point (``cell_patch`` of the leaf cell over its
    lattice cell, before the rule for walls; -1 outside the domain).
    """
    _deposit(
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
        charge,
    )


def deposit_nodes_fast_any(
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
    charge,
) -> None:
    """Add the charges of the points to ``charge`` without the patches of the points.

    ``cell_span`` holds the inverse spans of the leaf cells, as the fast kernels take.
    """
    _deposit(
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
        None,
        None,
        charge,
        inverse_span=True,
    )


def deposit_nodes_1d(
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
    charge,
) -> None:
    """Add the charges of the points to ``charge`` and their patches to ``found``."""
    deposit_nodes_any(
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
        charge,
    )
