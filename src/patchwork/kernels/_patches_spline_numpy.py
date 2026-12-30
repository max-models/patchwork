"""NumPy helper shared by the fallbacks of the ``*_patches_spline_*`` kernels.

The spline (B-spline degree 2 or 3) counterpart of `_patches_numpy`: the same marker
placement on the finest lattice patch map, without crossing gap walls, then the
stencil of every marker on the block of its patch, folded at the block's edge nodes.
"""

from __future__ import annotations

import itertools

import numpy as np

from patchwork.kernels._patches_numpy import _map_cells, _map_index, place
from patchwork.kernels.spline_cell import spline_cell


def _spline_blocks(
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
    patch_first: np.ndarray,
    patch_count: np.ndarray,
    degree: int,
    reach: float,
    status: np.ndarray,
):
    """The valid markers' flat bases, stencil nodes and weights per axis."""
    map_cells = _map_cells(cells, map_shift)
    cell, local, valid = place(points, origin, spacing, cells, periodic, reach)
    leaf = patch_map[_map_index(cell, map_cells, map_shift)]
    wrong = valid & (leaf == -2)
    if wrong.any():
        status[0] = 1
        valid &= ~wrong
    valid &= leaf >= 0
    if not valid.any():
        return valid, None
    patch = leaf[valid]
    inverse = patch_inv_span[patch]
    strides = patch_strides[patch]
    base = patch_base[patch].copy()
    axes = []
    for axis in range(ndim):
        rel = local[axis][valid] * inverse - patch_first[patch, axis]
        nodes, weights = spline_cell(rel, patch_count[patch, axis], 0, degree)
        nodes = [node.astype(np.int64) * strides[:, axis] for node in nodes]
        axes.append((nodes, weights))
    return valid, (base, axes)


def scatter_patches_spline(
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
    patch_first: np.ndarray,
    patch_count: np.ndarray,
    degree: int,
    field: np.ndarray,
    status: np.ndarray,
) -> None:
    """Add the markers' values to the flat ``field`` with a spline stencil."""
    origin = np.asarray(origin, dtype=float)
    spacing = np.asarray(spacing, dtype=float)
    cells = np.asarray(cells, dtype=np.int64)
    periodic = np.asarray(periodic, dtype=np.int64)
    patch_map = np.asarray(patch_map, dtype=np.int64).reshape(-1)
    patch_base = np.asarray(patch_base, dtype=np.int64)
    patch_strides = np.asarray(patch_strides, dtype=np.int64)
    patch_shift = np.asarray(patch_shift, dtype=np.int64)
    patch_inv_span = np.asarray(patch_inv_span, dtype=float)
    patch_first = np.asarray(patch_first, dtype=np.int64)
    patch_count = np.asarray(patch_count, dtype=np.int64)
    count = int(np.asarray(values).size)
    points = np.asarray(points, dtype=float)[:, :count]
    values = np.asarray(values, dtype=float)
    valid, blocks = _spline_blocks(
        ndim,
        points,
        origin,
        spacing,
        cells,
        periodic,
        map_shift,
        patch_map,
        patch_base,
        patch_strides,
        patch_shift,
        patch_inv_span,
        patch_first,
        patch_count,
        degree,
        1e300,
        status,
    )
    if blocks is None:
        return
    base, axes = blocks
    value = values[valid]
    for choice in itertools.product(range(degree + 1), repeat=ndim):
        where = base.copy()
        weight = value.copy()
        for axis, choice_axis in enumerate(choice):
            nodes, weights = axes[axis]
            where = where + nodes[choice_axis]
            weight = weight * weights[choice_axis]
        field += np.bincount(where, weights=weight, minlength=field.size)


def gather_patches_spline(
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
    patch_first: np.ndarray,
    patch_count: np.ndarray,
    degree: int,
    field: np.ndarray,
    result: np.ndarray,
    status: np.ndarray,
) -> None:
    """Gather the flat ``field`` at the markers with a spline stencil."""
    result[...] = 0.0
    count = int(np.asarray(result).size)
    if not count:
        return
    origin = np.asarray(origin, dtype=float)
    spacing = np.asarray(spacing, dtype=float)
    cells = np.asarray(cells, dtype=np.int64)
    periodic = np.asarray(periodic, dtype=np.int64)
    patch_map = np.asarray(patch_map, dtype=np.int64).reshape(-1)
    patch_base = np.asarray(patch_base, dtype=np.int64)
    patch_strides = np.asarray(patch_strides, dtype=np.int64)
    patch_shift = np.asarray(patch_shift, dtype=np.int64)
    patch_inv_span = np.asarray(patch_inv_span, dtype=float)
    patch_first = np.asarray(patch_first, dtype=np.int64)
    patch_count = np.asarray(patch_count, dtype=np.int64)
    points = np.asarray(points, dtype=float)[:, :count]
    valid, blocks = _spline_blocks(
        ndim,
        points,
        origin,
        spacing,
        cells,
        periodic,
        map_shift,
        patch_map,
        patch_base,
        patch_strides,
        patch_shift,
        patch_inv_span,
        patch_first,
        patch_count,
        degree,
        np.inf,
        status,
    )
    if blocks is None:
        return
    base, axes = blocks
    total = np.zeros(base.size)
    for choice in itertools.product(range(degree + 1), repeat=ndim):
        where = base.copy()
        weight = np.ones(base.size)
        for axis, choice_axis in enumerate(choice):
            nodes, weights = axes[axis]
            where = where + nodes[choice_axis]
            weight = weight * weights[choice_axis]
        total += weight * field[where]
    result[valid] = total
