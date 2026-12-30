"""The NumPy version of the ``splice_cells`` kernel, run without a compiler."""

from __future__ import annotations

import numpy as np


def _merged(kept: np.ndarray, new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The places of two increasing key lists, without a common key, in their union."""
    at = np.searchsorted(kept, new) + np.arange(new.size)
    stays = np.ones(kept.size + new.size, dtype=bool)
    stays[at] = False
    return np.flatnonzero(stays), at


def splice_cells(
    old_lower: np.ndarray,
    old_span: np.ndarray,
    old_patch: np.ndarray,
    old_corners: np.ndarray,
    old_lattice: np.ndarray,
    region: np.ndarray,
    base_shape: np.ndarray,
    scale: np.ndarray,
    span_width: int,
    numbers: np.ndarray,
    new_lower: np.ndarray,
    new_span: np.ndarray,
    new_patch: np.ndarray,
    points: np.ndarray,
    new_corners: np.ndarray,
    lower: np.ndarray,
    span: np.ndarray,
    patch: np.ndarray,
    corners: np.ndarray,
    lattice: np.ndarray,
    to_new: np.ndarray,
    cells_old: np.ndarray,
    cells_new: np.ndarray,
    cells_came: np.ndarray,
    counts: np.ndarray,
) -> None:
    """Merge the old cells outside ``region`` with the new ones in it, and their nodes.

    ``region`` flags the base cells (C order) of ``scale`` finest cells along an axis,
    ``scale`` holding one number per axis. The spans are flat, ``span_width`` numbers
    per cell: one in an isotropic hierarchy, one per axis otherwise.
    ``numbers`` is the new number of every old patch; the new cells are in the order
    of their patches and positions. ``points`` are the distinct corners of the new
    cells on the finest lattice, in order, and ``new_corners`` each cell's among them.

    Writes the merged cells and nodes to the first rows of ``lower``, ``span``, ``patch``,
    ``corners`` and ``lattice``, the new number of every old node (-1 if it is gone) to
    ``to_new``, the old and new numbers of the cells that stay to ``cells_old`` and
    ``cells_new``, those of the new cells to ``cells_came``, and to ``counts`` how many
    cells there are, how many of them stay and how many nodes there are.
    """
    base = [old_lower[:, axis] // scale[axis] for axis in range(old_lower.shape[1])]
    inside = region[np.ravel_multi_index(base, tuple(base_shape))] != 0
    stays = np.flatnonzero(~inside)
    shape = tuple(int(n) * int(s) + 1 for n, s in zip(base_shape, scale, strict=True))
    size = int(np.prod(shape))

    # the nodes: those of the cells that stay, and the points that are not among them
    used = np.zeros(old_lattice.shape[0], dtype=bool)
    used[old_corners[stays]] = True
    kept = np.flatnonzero(used)
    old_keys = np.asarray(np.ravel_multi_index(tuple(old_lattice[kept].T), shape))
    keys = np.asarray(np.ravel_multi_index(tuple(points.T), shape))
    fresh = np.flatnonzero(~np.isin(keys, old_keys))
    old_at, new_at = _merged(old_keys, keys[fresh])
    nodes = kept.size + fresh.size
    to_new[:] = -1
    to_new[kept] = old_at
    lattice[old_at] = old_lattice[kept]
    lattice[new_at] = points[fresh]
    all_keys = np.empty(nodes, dtype=np.int64)
    all_keys[old_at], all_keys[new_at] = old_keys, keys[fresh]
    place = np.searchsorted(all_keys, keys)

    # the cells, by patch and position
    old_number = numbers[old_patch[stays]]
    old_at, new_at = _merged(
        old_number * size + np.ravel_multi_index(tuple(old_lower[stays].T), shape),
        new_patch.astype(np.int64) * size
        + np.ravel_multi_index(tuple(new_lower.T), shape),
    )
    for result, from_old, from_new in (
        (lower, old_lower[stays], new_lower),
        (patch, old_number, new_patch),
        (corners, to_new[old_corners[stays]], place[new_corners]),
    ):
        result[old_at] = from_old
        result[new_at] = from_new
    span_rows = span.reshape(-1, span_width)
    span_rows[old_at] = old_span.reshape(-1, span_width)[stays]
    span_rows[new_at] = new_span.reshape(-1, span_width)
    cells_old[: stays.size] = stays
    cells_new[: stays.size] = old_at
    cells_came[:] = new_at
    counts[:] = stays.size + new_at.size, stays.size, nodes
