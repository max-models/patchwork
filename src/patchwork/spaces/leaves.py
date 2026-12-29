"""The leaf cells of a hierarchy: the cells of a patch that no finer patch covers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import AMRHierarchy
    from patchwork.spaces.moves import PatchMove


def boxes_cells(lower: np.ndarray, shape: tuple[int, ...]) -> tuple[np.ndarray, ...]:
    """The cells of boxes of one ``shape`` with the ``lower`` corners, box by box, in C order."""
    steps = np.indices(shape).reshape(len(shape), -1)
    return tuple(
        (lower[:, axis, None] + steps[axis]).reshape(-1) for axis in range(len(shape))
    )


def span_along(span: np.ndarray, axis: int) -> np.ndarray:
    """The spans of cells along ``axis``: ``span`` holds one per cell, or one per axis too."""
    return span if span.ndim == 1 else span[:, axis]


def span_rows(span: np.ndarray) -> np.ndarray:
    """The spans of cells as rows, to broadcast against ``(m, ndim)``."""
    return span[:, None] if span.ndim == 1 else span


def cells_by_level(nodes: Any) -> list[tuple[int, tuple[int, ...], np.ndarray]]:
    """The level, the span per axis and the numbers of the leaf cells of each level.

    From the finest level to the base; the levels without leaf cells are left out.
    """
    hierarchy = nodes.hierarchy
    levels = np.array([patch.level for patch in hierarchy.patches])[nodes.cell_patch]
    return [
        (
            int(level),
            hierarchy.level_scale(hierarchy.max_level, int(level)),
            np.flatnonzero(levels == level),
        )
        for level in np.unique(levels)[::-1]
    ]


def leaf_cells(
    hierarchy: AMRHierarchy, move: PatchMove | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The finest-lattice corners, spans and patches of the leaf cells, patch by patch.

    In C order within a patch. With ``move`` only the cells in its region. The
    patches of one level and shape are taken together. A span is one number per
    cell, ``(m,)``; one per axis, ``(m, ndim)``, where a level is refined more along
    one axis than along another (`AMRHierarchy.isotropic`).
    """
    finest, ndim = hierarchy.max_level, hierarchy.ndim
    isotropic = hierarchy.isotropic
    patches = hierarchy.patches
    numbers = range(len(patches)) if move is None else move.patches_over_region()
    groups: dict[tuple, list[int]] = {}
    for number in numbers:
        patch = patches[number]
        groups.setdefault((patch.level, patch.shape), []).append(number)
    corners = {
        key: np.array([[lo for lo, _ in patches[k].box] for k in members])
        for key, members in groups.items()
    }
    # the cells of every level under a finer patch (one may lie over several patches)
    under = [
        np.zeros(hierarchy.level_shape(level), dtype=bool) for level in range(finest)
    ]
    for (level, shape), low in corners.items():
        if level:
            ratio = hierarchy.level_ratio(level)
            cells = boxes_cells(
                low // np.array(ratio),
                tuple(n // r for n, r in zip(shape, ratio, strict=True)),
            )
            under[level - 1][cells] = True
    # an empty start: a move that only changes the ranks has no region
    lowers: list[np.ndarray] = [np.zeros((0, ndim), dtype=np.int32)]
    spans = [np.zeros(0 if isotropic else (0, ndim), dtype=np.int32)]
    patch_of = [np.zeros(0, dtype=np.int32)]
    for (level, shape), members in groups.items():
        low = corners[level, shape]
        scale = hierarchy.level_scale(level)
        if len(members) == 1:
            # one patch, often most of the domain: only its open cells are listed
            box = tuple(slice(i, i + n) for i, n in zip(low[0], shape, strict=True))
            open_cells = np.ones(shape, dtype=bool)
            if level < finest:
                open_cells = ~under[level][box]
            if move is not None:
                steps = (
                    np.arange(i.start, i.stop) // s
                    for i, s in zip(box, scale, strict=True)
                )
                open_cells &= move.region[np.ix_(*steps)]
            cells = tuple(
                values + i
                for values, i in zip(np.nonzero(open_cells), low[0], strict=True)
            )
            number = np.full(cells[0].size, members[0], dtype=np.int32)
        else:
            cells = boxes_cells(low, shape)
            keep = np.ones(cells[0].size, dtype=bool)
            if level < finest:
                keep = ~under[level][cells]
            if move is not None:
                keep &= move.region[
                    tuple(c // s for c, s in zip(cells, scale, strict=True))
                ]
            number = np.repeat(np.array(members, dtype=np.int32), int(np.prod(shape)))
            if not keep.all():
                cells = tuple(values[keep] for values in cells)
                number = number[keep]
        span = hierarchy.level_scale(finest, level)
        # the finest-lattice numbers fit 32 bits (one cell corner is one node)
        lower = np.empty((number.size, ndim), dtype=np.int32)
        for axis, values in enumerate(cells):
            lower[:, axis] = values * span[axis]
        lowers.append(lower)
        size = number.size if isotropic else (number.size, ndim)
        spans.append(np.full(size, span[0] if isotropic else span, dtype=np.int32))
        patch_of.append(number)
    lower, span, patch = (np.concatenate(part) for part in (lowers, spans, patch_of))
    if (patch[1:] < patch[:-1]).any():  # patches of several shapes on a level
        order = np.argsort(patch, kind="stable")
        lower, span, patch = lower[order], span[order], patch[order]
    return lower, span, patch
