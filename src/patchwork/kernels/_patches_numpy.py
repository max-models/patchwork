"""NumPy helper shared by the fallbacks of the ``scatter_patches_*`` kernels.

Vectorized over the markers: the cell and weights of each marker, the rule for
a marker on the wall of a gap, the owner check and one ``bincount`` per corner.
The same arithmetic as the compiled versions.
"""

from __future__ import annotations

import itertools

import numpy as np


def _flat_index(cell: list[np.ndarray], cells: np.ndarray) -> np.ndarray:
    """The C-order index in a flattened finest lattice of the cells ``cell``."""
    index = np.asarray(cell[0], dtype=np.int64)
    for axis in range(1, len(cell)):
        index = index * int(cells[axis]) + np.asarray(cell[axis], dtype=np.int64)
    return index


def _map_cells(cells: np.ndarray, map_shift: int) -> np.ndarray:
    return np.asarray(cells, dtype=np.int64) >> map_shift


def _map_index(
    cell: list[np.ndarray], map_cells: np.ndarray, map_shift: int
) -> np.ndarray:
    shifted = [np.asarray(c, dtype=np.int64) >> map_shift for c in cell]
    return _flat_index(shifted, map_cells)


def place(
    points: np.ndarray,
    origin: np.ndarray,
    spacing: np.ndarray,
    cells: np.ndarray,
    periodic: np.ndarray,
    reach: float,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """The cell and the position in finest cells along each axis, and which are inside.

    ``origin`` holds the lower bounds and then the upper ones. The rule of the
    ``locate_points`` and ``owner_points`` kernels to the last bit, so that the cell a
    marker deposits into is the one its owner was chosen by. A marker outside the
    domain, ``reach`` cells away on a periodic axis or not finite is at 0.
    """
    ndim = len(points)
    valid = np.ones(points.shape[1], dtype=bool)
    cell, local = [], []
    for axis in range(ndim):
        values, low, high = points[axis], origin[axis], origin[ndim + axis]
        if periodic[axis]:
            out = ~((values >= low) & (values < high))
            if out.any():
                values = values.copy()
                with np.errstate(invalid="ignore", over="ignore"):
                    rest = np.remainder(values[out] - low, high - low)
                    far = ~(np.abs((values[out] - low) / spacing[axis]) < reach)
                    # NaN stays, and what is too far away becomes it
                    values[out] = np.where(far, np.nan, np.minimum(low + rest, high))
        inside = (values >= low) & (values <= high)
        valid &= inside
        position = (np.where(inside, values, low) - low) / spacing[axis]
        cell.append(np.minimum(position.astype(np.int64), cells[axis] - 1))
        local.append(position)
    return cell, local, valid


def cells_across_walls(
    leaf: np.ndarray,
    cell: list[np.ndarray],
    local: list[np.ndarray],
    patch_map: np.ndarray,
    origin: np.ndarray,
    spacing: np.ndarray,
    cells: np.ndarray,
    periodic: np.ndarray,
    map_shift: int,
) -> None:
    """Move points in the gap onto the wall of the local leaf cell across it, in place.

    A point on a lattice plane within 8 eps (cells + |origin|/spacing) of it, from
    either side, whose lattice cell is in a gap (``leaf == -1``) takes the local
    patch across the plane (``patch_map >= 0``) along x, y, z, then two axes,
    then all; its local position becomes the plane and its cell the cell across.
    The caller sets ``leaf`` of points that are invalid or on another rank to 0
    so they stay out of this search.
    """
    lost = np.flatnonzero(leaf < 0)
    if not lost.size:
        return
    ndim = len(cell)
    map_cells = _map_cells(cells, map_shift)
    across, plane, on_plane = [], [], []
    for axis in range(ndim):
        number = int(cells[axis])
        tolerance = (
            8.0
            * np.finfo(float).eps
            * (number + abs(float(origin[axis])) / float(spacing[axis]))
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
        plane.append(other + below)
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
        at = _map_index(list(index), map_cells, map_shift)
        found = np.flatnonzero(missing & (patch_map[at] >= 0))
        if not found.size:
            continue
        leaf[lost[found]] = patch_map[at][found]
        for axis in range(ndim):
            if step[axis]:
                local[axis][lost[found]] = plane[axis][found]
                cell[axis][lost[found]] = across[axis][found]


def scatter_patches(
    ndim: int,
    points: np.ndarray,
    values: np.ndarray,
    origin: np.ndarray,
    spacing: np.ndarray,
    cells: np.ndarray,
    periodic: np.ndarray,
    map_shift: int,
    patch_map: np.ndarray,
    patch_base: np.ndarray,
    patch_strides: np.ndarray,
    patch_shift: np.ndarray,
    patch_inv_span: np.ndarray,
    field: np.ndarray,
    status: np.ndarray,
) -> None:
    """Add the first ``values.size`` markers of ``points`` to the flat ``field``."""
    origin = np.asarray(origin, dtype=float)
    spacing = np.asarray(spacing, dtype=float)
    cells = np.asarray(cells, dtype=np.int64)
    periodic = np.asarray(periodic, dtype=np.int64)
    map_cells = _map_cells(cells, map_shift)
    patch_map = np.asarray(patch_map, dtype=np.int64).reshape(-1)
    patch_base = np.asarray(patch_base, dtype=np.int64)
    patch_strides = np.asarray(patch_strides, dtype=np.int64)
    patch_shift = np.asarray(patch_shift, dtype=np.int64)
    patch_inv_span = np.asarray(patch_inv_span, dtype=float)
    count = int(np.asarray(values).size)
    points = np.asarray(points, dtype=float)[:, :count]
    values = np.asarray(values, dtype=float)
    cell, local, valid = place(points, origin, spacing, cells, periodic, 1e300)
    leaf = patch_map[_map_index(cell, map_cells, map_shift)]
    wrong = valid & (leaf == -2)
    if wrong.any():
        status[0] = 1
        valid &= ~wrong
    leaf = np.where(valid, leaf, 0)
    cells_across_walls(
        leaf, cell, local, patch_map, origin, spacing, cells, periodic, map_shift
    )
    valid &= leaf >= 0
    if not valid.any():
        return
    patch = leaf[valid]
    shift = patch_shift[patch]
    node = [cell[axis][valid] >> shift for axis in range(ndim)]
    lower = [values_ << shift for values_ in node]
    inverse = patch_inv_span[patch]
    fraction = [(local[axis][valid] - lower[axis]) * inverse for axis in range(ndim)]
    strides = patch_strides[patch]
    base = patch_base[patch].copy()
    for axis in range(ndim):
        base = base + node[axis] * strides[:, axis]
    value = values[valid]
    for corner in range(2**ndim):
        where = base.copy()
        weight = value.copy()
        for axis in range(ndim):
            if (corner >> axis) & 1:
                where = where + strides[:, axis]
                weight = weight * fraction[axis]
            else:
                weight = weight * (1.0 - fraction[axis])
        field += np.bincount(where, weights=weight, minlength=field.size)


def gather_patches(
    ndim: int,
    points: np.ndarray,
    origin: np.ndarray,
    spacing: np.ndarray,
    cells: np.ndarray,
    periodic: np.ndarray,
    map_shift: int,
    patch_map: np.ndarray,
    patch_base: np.ndarray,
    patch_strides: np.ndarray,
    patch_shift: np.ndarray,
    patch_inv_span: np.ndarray,
    field: np.ndarray,
    result: np.ndarray,
    status: np.ndarray,
) -> None:
    """Gather the first ``result.size`` markers of ``points`` from the flat ``field``."""
    result[...] = 0.0
    count = int(np.asarray(result).size)
    if not count:
        return
    origin = np.asarray(origin, dtype=float)
    spacing = np.asarray(spacing, dtype=float)
    cells = np.asarray(cells, dtype=np.int64)
    periodic = np.asarray(periodic, dtype=np.int64)
    map_cells = _map_cells(cells, map_shift)
    patch_map = np.asarray(patch_map, dtype=np.int64).reshape(-1)
    patch_base = np.asarray(patch_base, dtype=np.int64)
    patch_strides = np.asarray(patch_strides, dtype=np.int64)
    patch_shift = np.asarray(patch_shift, dtype=np.int64)
    patch_inv_span = np.asarray(patch_inv_span, dtype=float)
    points = np.asarray(points, dtype=float)[:, :count]
    cell, local, valid = place(points, origin, spacing, cells, periodic, np.inf)
    leaf = patch_map[_map_index(cell, map_cells, map_shift)]
    wrong = valid & (leaf == -2)
    if wrong.any():
        status[0] = 1
        valid &= ~wrong
    leaf = np.where(valid, leaf, 0)
    cells_across_walls(
        leaf, cell, local, patch_map, origin, spacing, cells, periodic, map_shift
    )
    valid &= leaf >= 0
    if not valid.any():
        return
    patch = leaf[valid]
    shift = patch_shift[patch]
    node = [cell[axis][valid] >> shift for axis in range(ndim)]
    lower = [values_ << shift for values_ in node]
    inverse = patch_inv_span[patch]
    fraction = [(local[axis][valid] - lower[axis]) * inverse for axis in range(ndim)]
    strides = patch_strides[patch]
    base = patch_base[patch].copy()
    for axis in range(ndim):
        base = base + node[axis] * strides[:, axis]
    total = np.zeros(base.size)
    for corner in range(2**ndim):
        where = base.copy()
        weight = np.ones(base.size)
        for axis in range(ndim):
            if (corner >> axis) & 1:
                where = where + strides[:, axis]
                weight = weight * fraction[axis]
            else:
                weight = weight * (1.0 - fraction[axis])
        total += weight * field[where]
    result[valid] = total
