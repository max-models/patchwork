"""Moving the fields to a regridded hierarchy, as index arrays over all patches at once.

A point of a new patch takes the value of an old patch of its level that has it, else a
value from the new level below. `transfer` finds this in three steps, none of them a loop
over the patches:

1. the pairs of a new and an old patch (or a new and a coarser new one) that overlap,
   across periodic faces too (`_pairs`), from bins of boxes;
2. for every point of the new patches, the last of its old patches that has it
   (`_holders`), and for the points without one the coarse points around them;
3. one `mpiarray.IndexPlan` per level, coarsest first, between the flat arrays of the
   fields (`patchwork.mesh.schedules`), and a weighted sum of the coarse values.

A patch that is kept, on the same ranks, is copied as a whole. Steps 1 and 2 depend only
on the boxes, the centering and the kind of fill, so fields that agree in these share
them. A rank expands only the patches it takes part in: those it holds, and those that
read from a patch it holds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import mpiarray as mpa
import numpy as np
import scope_profiler as sp
from methodcard import method

from patchwork._profiling import PROFILE_TAGS
from patchwork.mesh.halos import _Points, _weighted_sum
from patchwork.mesh.hierarchy import (
    _grid_meta,
    each_component,
    host_copies,
    staggering,
    to_target,
)
from patchwork.mesh.schedules import Placement, component_rows, flat_field, ratio_table

if TYPE_CHECKING:
    from collections.abc import Sequence

    from patchwork.mesh.hierarchy import AMRHierarchy

Index = tuple[np.ndarray, ...]


# Boxes and their points ----------------------------------------------------------------- #


def _strides(extent: np.ndarray) -> np.ndarray:
    """The C-order strides of arrays of shape ``extent[m]``, one row per array."""
    strides = np.ones_like(extent)
    for axis in range(extent.shape[1] - 2, -1, -1):
        strides[:, axis] = strides[:, axis + 1] * extent[:, axis + 1]
    return strides


def _starts(sizes: np.ndarray) -> np.ndarray:
    """Where each of consecutive runs of ``sizes`` starts."""
    return np.cumsum(sizes, dtype=np.int64) - sizes


def _walk(
    extent: np.ndarray, *maps: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, ...]:
    """Every point of boxes of ``extent`` ``(m, ndim)``, box after box, in C order.

    Returns the box of each point, and for every map ``(start, strides)`` (one row per
    box, C-order strides) the point's index in the array those belong to.
    """
    box = np.arange(extent.shape[0], dtype=np.int64)
    found = [start for start, _ in maps]
    last = extent.shape[1] - 1
    for axis in range(last + 1):
        count = extent[box, axis].astype(
            np.intp
        )  # `np.repeat` takes no other on 32 bits
        within = np.arange(count.sum(), dtype=np.int64)
        within -= np.repeat(_starts(count), count)
        found = [
            np.repeat(index, count)
            + (
                within
                if axis == last  # stride 1
                else within * np.repeat(strides[box, axis], count)
            )
            for index, (_, strides) in zip(found, maps, strict=True)
        ]
        box = np.repeat(box, count)
    return box, *found


@dataclass
class _Pairs:
    """Overlapping boxes: ``part`` ``(m, ndim, 2)`` of ``target`` is in ``source`` moved by ``shift``."""

    target: np.ndarray
    source: np.ndarray
    shift: np.ndarray
    part: np.ndarray

    def __getitem__(self, chosen: np.ndarray) -> _Pairs:
        return _Pairs(
            self.target[chosen],
            self.source[chosen],
            self.shift[chosen],
            self.part[chosen],
        )


def _pairs(targets: np.ndarray, sources: np.ndarray, shifts: np.ndarray) -> _Pairs:
    """The pairs of boxes that overlap, with the source moved by one of ``shifts``.

    Boxes are rows ``(ndim, 2)``, ``shifts`` rows ``(ndim,)``. In the order of the
    targets, then the sources, then the shifts.
    """
    ndim = shifts.shape[1]
    if not len(targets) or not len(sources):
        none = np.zeros(0, dtype=np.int64)
        return _Pairs(none, none, np.zeros((0, ndim), int), np.zeros((0, ndim, 2), int))
    # the bins: about the mean extent of a source long, at most a few per source
    origin = sources[:, :, 0].min(axis=0)
    span = sources[:, :, 1].max(axis=0) - origin
    size = np.ceil((sources[:, :, 1] - sources[:, :, 0]).mean(axis=0)).astype(np.int64)
    while np.prod((span - 1) // size + 1) > 4 * len(sources) + 64:
        size = 2 * size
    bins = _strides(((span - 1) // size + 1)[None])
    # the sources of every bin they touch, sorted by bin
    first = (sources[:, :, 0] - origin) // size
    last = (sources[:, :, 1] - 1 - origin) // size
    source, bin_of = _walk(
        last - first + 1,
        ((first * bins).sum(axis=1), np.repeat(bins, len(sources), axis=0)),
    )
    order = np.argsort(bin_of, kind="stable")
    source, bin_of = source[order], bin_of[order]
    # every image of a target, in the sources' frame, and the bins it touches
    lower = (targets[:, None, :, 0] - shifts - origin).reshape(-1, ndim)
    upper = (targets[:, None, :, 1] - shifts - origin).reshape(-1, ndim)
    lower, upper = np.maximum(lower, 0), np.minimum(upper, span)
    image = np.flatnonzero((lower < upper).all(axis=1))
    lower, upper = lower[image] // size, (upper[image] - 1) // size
    query, wanted = _walk(
        upper - lower + 1,
        ((lower * bins).sum(axis=1), np.repeat(bins, len(image), axis=0)),
    )
    begin = np.searchsorted(bin_of, wanted, side="left")
    count = np.searchsorted(bin_of, wanted, side="right") - begin
    row, entry = _walk(count[:, None], (begin, np.ones((len(begin), 1), dtype=int)))
    query, wanted, source = query[row], wanted[row], source[entry]
    # a pair that shares several bins counts in the first of them
    keep = (np.maximum(lower[query], first[source]) * bins).sum(axis=1) == wanted
    image, source = image[query[keep]], source[keep]
    target, which = np.divmod(image, len(shifts))
    shift = shifts[which]
    part = np.stack(
        [
            np.maximum(targets[target, :, 0], sources[source, :, 0] + shift),
            np.minimum(targets[target, :, 1], sources[source, :, 1] + shift),
        ],
        axis=2,
    )
    keep = (part[:, :, 0] < part[:, :, 1]).all(axis=1)
    pairs = _Pairs(target, source, shift, part)[keep]
    return pairs[np.lexsort((which[keep], pairs.source, pairs.target))]


@dataclass
class _Numbered:
    """The points of some of the ``boxes``, numbered one box after the other in C order."""

    boxes: np.ndarray
    start: np.ndarray
    strides: np.ndarray
    size: int

    @classmethod
    def of(cls, boxes: np.ndarray, chosen: np.ndarray) -> _Numbered:
        """Number the points of the boxes where ``chosen``; the others have none."""
        extent = boxes[:, :, 1] - boxes[:, :, 0]
        sizes = np.where(chosen, np.prod(extent, axis=1), 0)
        return cls(boxes, _starts(sizes), _strides(extent), int(sizes.sum()))

    def points(self, numbers: np.ndarray) -> tuple[np.ndarray, np.ndarray, Index]:
        """The box of each number, the index in the box, and the level index per axis."""
        box = np.searchsorted(self.start, numbers, side="right") - 1
        index = rest = numbers - self.start[box]
        where = []
        for axis in range(self.strides.shape[1] - 1):
            stride = self.strides[box, axis]
            along = rest // stride
            rest = rest - along * stride
            where.append(along + self.boxes[box, axis, 0])
        where.append(rest + self.boxes[box, -1, 0])
        return box, index, tuple(where)

    def number(self, box: np.ndarray, where: Sequence[np.ndarray]) -> np.ndarray:
        """The number of the point with the level index ``where`` of each box."""
        number = self.start[box].copy()
        for axis, along in enumerate(where):
            number += (along - self.boxes[box, axis, 0]) * self.strides[box, axis]
        return number


def _holders(
    points: _Numbered, sources: np.ndarray, pairs: _Pairs
) -> tuple[np.ndarray, np.ndarray]:
    """The source that holds each point, -1 for none, and the point's index in it.

    Where several do, the last of them in the order of ``pairs``.
    """
    lower = pairs.part[:, :, 0]
    strides = _strides(sources[:, :, 1] - sources[:, :, 0])[pairs.source]
    pair, number, index = _walk(
        pairs.part[:, :, 1] - lower,
        (points.number(pairs.target, tuple(lower.T)), points.strides[pairs.target]),
        (
            ((lower - pairs.shift - sources[pairs.source, :, 0]) * strides).sum(axis=1),
            strides,
        ),
    )
    winner = np.full(points.size, -1, dtype=np.int64)
    # not ``winner[number] = ...``: NumPy does not say which of equal indices wins
    np.maximum.at(winner, number, np.arange(number.size))
    held = winner >= 0
    holder = np.full(points.size, -1, dtype=np.int64)
    holder[held] = pairs.source[pair[winner[held]]]
    place = np.zeros(points.size, dtype=np.int64)
    place[held] = index[winner[held]]
    return holder, place


# The values from the level below -------------------------------------------------------- #


def _minmod(*values: np.ndarray) -> np.ndarray:
    """The value of smallest magnitude where all have one sign, else zero."""
    module = xp.get_array_module(*values)
    stacked = module.stack(values)
    same = module.all(stacked > 0, axis=0) | module.all(stacked < 0, axis=0)
    smallest = module.min(module.abs(stacked), axis=0)
    return module.where(same, module.sign(stacked[0]) * smallest, 0.0)


@method(
    equations={
        "fill": r"u_f = u_c + \sum_a \sigma_a\, \xi_a, \qquad \xi = \frac{(i \bmod r) + \frac12}{r} - \frac12",
        "slope": r"\sigma = \mathrm{minmod}\Big(2\Delta_+,\ 2\Delta_-,\ \tfrac12(\Delta_+ + \Delta_-)\Big), \qquad \sigma = 0 \text{ without both neighbours}",
        "radial_shift": r"\xi_r \to \xi_r - \frac{\Delta r \sum_k \xi_k^2}{r\, r_c} \quad (r\text{–}z)",
        "mean": r"\frac{\sum_{f \subset c} V_f u_f}{\sum_{f \subset c} V_f} = u_c",
    },
    assumptions=(
        "cell-centered fields; the volume-weighted mean of the fine cells of a coarse cell is its value",
        "no new extrema (a positive density stays positive); a linear field is reproduced away from walls, also on a graded axis",
    ),
    references=(
        "[van Leer, J. Comput. Phys. 23, 276 (1977)](https://doi.org/10.1016/0021-9991(77)90095-X): the monotonized central limiter",
    ),
)
def conservative_from_below(values: Any, offsets: Any, distances: Any = None) -> Any:
    """Fine cells from the coarse cells they lie in and the limited slopes there.

    Each fine cell takes the value of its coarse cell plus a slope along each axis times
    its offset from that cell's centre. The slope is the monotonized central difference
    of the two coarse neighbours, and zero where one of them is missing (at a wall, or at
    the edge of the level below) and the coarse cell itself stands in for it: a one-sided
    slope can undershoot (go negative) on the side without a neighbour. So the fine cells of a coarse cell average to its value
    (weighted by their volumes in r–z and on a mapped hierarchy, whose offsets are
    measured from the coarse cell's volume-weighted centre), no new extrema appear, and a
    linear field is reproduced away from walls (also on a graded axis, where the slopes
    use the physical distances of the coarse centres).

    Args:
        values: Per fine cell, the coarse cell, then its neighbours below and above along
            each axis (the coarse cell again where there is none): ``(n, 1 + 2 ndim)``.
        offsets: The offsets along each axis, in coarse cells, ``(n, ndim)``.
        distances: Optional ``(below, above)``, each ``(n, ndim)``: the distances from the
            coarse cell's centre to those of its neighbours along each axis, in units of
            its own width along that axis. ``None`` (or 1) on a uniform axis.

    Returns:
        The values of the fine cells.
    """
    centre = values[:, 0]
    result = centre.copy()
    for axis in range(offsets.shape[1]):
        up = values[:, 2 + 2 * axis] - centre
        down = centre - values[:, 1 + 2 * axis]
        if distances is not None:
            below, above = distances
            up = up / np.where(above[:, axis] > 0.0, above[:, axis], 1.0)
            down = down / np.where(below[:, axis] > 0.0, below[:, axis], 1.0)
        slope = _minmod(2.0 * up, 2.0 * down, 0.5 * (up + down))
        result += slope * offsets[:, axis]
    return result


def _offsets(hierarchy: AMRHierarchy, level: int, index: Index) -> np.ndarray:
    """The offsets of fine cells of ``level`` from their coarse cells' volume-weighted centres."""
    ratio = hierarchy.level_ratio(level)
    offsets = np.stack(
        [
            ((values % r) + 0.5) / r - 0.5
            for values, r in zip(index, ratio, strict=True)
        ],
        axis=1,
    )
    parent = [values // r for values, r in zip(index, ratio, strict=True)]
    if hierarchy.cylindrical:
        spacing = hierarchy.cell_sizes(level - 1, 0, parent[0])
        radius = hierarchy._mid_radius(level - 1, parent[0])
        squares = np.sum((((np.arange(ratio[0]) + 0.5) / ratio[0]) - 0.5) ** 2)
        offsets[:, 0] -= spacing * squares / (ratio[0] * radius)
    elif hierarchy.mapped:
        local = np.stack(
            np.meshgrid(*(np.arange(r) for r in ratio), indexing="ij"), axis=-1
        ).reshape(-1, len(index))
        volumes = hierarchy.cell_volumes(
            level,
            *(
                values[:, None] * ratio[axis] + local[None, :, axis]
                for axis, values in enumerate(parent)
            ),
        )
        steps = (local + 0.5) / ratio - 0.5
        offsets -= (volumes @ steps) / volumes.sum(axis=1, keepdims=True)
    return offsets


def _slope_distances(
    hierarchy: AMRHierarchy, level: int, index: Index
) -> tuple[np.ndarray, np.ndarray] | None:
    """The distances of the coarse centres around the fine cells, in coarse widths.

    On a graded axis the coarse cells differ in size, so the difference of the two
    coarse neighbours over their two distances (not over one coarse cell) is the slope.
    ``None`` when no axis is graded; otherwise ``(below, above)``, each ``(n, ndim)``.
    """
    if not hierarchy.graded:
        return None
    shape = index[0].shape
    below = np.ones((shape[0], hierarchy.ndim))
    above = np.ones_like(below)
    for axis in range(hierarchy.ndim):
        if hierarchy.axis_nodes[axis] is None:
            continue
        ratio = hierarchy.level_ratio(level)[axis]
        parent = index[axis] // ratio
        widths = np.diff(
            np.asarray(hierarchy.node_positions(level - 1, axis), dtype=float)
        )
        count = widths.size
        here = np.clip(parent, 0, count - 1)
        low = np.clip(parent - 1, 0, count - 1)
        high = np.clip(parent + 1, 0, count - 1)
        own = widths[here]
        # the distance between two neighbouring cell centres is half the sum of their
        # widths on a graded axis (the nodes are shared)
        below[:, axis] = 0.5 * (own + widths[low]) / own
        above[:, axis] = 0.5 * (own + widths[high]) / own
    return below, above


def _stencil(
    points: _Points, below: int, index: Index, conservative: bool
) -> tuple[list[Index], list[np.ndarray]]:
    """The coarse points each fine point reads, and their linear weights.

    For a conservative field the coarse cell and its neighbours below and above along each
    axis (no weights), else the two coarse points per axis around the fine one.
    """
    if conservative:
        centre = tuple(
            values // r
            for values, r in zip(
                index, points.hierarchy.level_ratio(below + 1), strict=True
            )
        )
        stencil = [centre]
        for axis in range(len(index)):
            for step in (-1, 1):
                stencil.append(
                    tuple(at + step * (k == axis) for k, at in enumerate(centre))
                )
        return stencil, []
    around = [points.stencil(values, axis, below) for axis, values in enumerate(index)]
    stencil, weights = [], []
    for corner in np.ndindex((2,) * len(index)):
        weight = np.ones(index[0].shape)
        for (_, fraction), upper in zip(around, corner, strict=True):
            weight = weight * (fraction if upper else 1.0 - fraction)
        stencil.append(
            tuple(
                lower + upper for (lower, _), upper in zip(around, corner, strict=True)
            )
        )
        weights.append(weight)
    return stencil, weights


# The rows of a level -------------------------------------------------------------------- #


@dataclass
class _Fill:
    """The points of a level's new patches that take coarse values.

    ``patch`` and ``point`` say which. ``slots`` are the coarse values read: for which new
    patch, from which coarse patch and point of it; ``stencil`` holds the slots of every
    filled point, ``weights`` theirs (linear) or ``offsets`` the point's distance from the
    coarse centre (conservative).
    """

    patch: np.ndarray
    point: np.ndarray
    slots: Index
    stencil: np.ndarray
    weights: np.ndarray | None
    offsets: np.ndarray | None
    distances: tuple[np.ndarray, np.ndarray] | None = None


@dataclass
class _Rows:
    """Where the points of a level's new patches get their values from.

    Patches are numbered as `AMRHierarchy.patches`, a point of a patch by its index, in C
    order, in the box of the patch's own points. ``whole``: pairs ``(new patch, old
    patch)`` this rank copies first; ``copied``: new patch, point, old patch, point.
    """

    whole: list[tuple[int, int]]
    copied: Index
    fill: _Fill | None


class _Geometry:
    """The rows of every level for the fields of one centering and kind of fill."""

    def _boxes(self, patches: Sequence[Any]) -> np.ndarray:
        """The boxes of the patches' own points."""
        boxes = np.array([patch.box for patch in patches], dtype=np.int64)
        boxes = boxes.reshape(len(patches), self._new.ndim, 2)
        boxes[:, :, 1] += np.array(self._points.nodal, dtype=np.int64)
        return boxes

    def _coarse_boxes(self, level: int, boxes: np.ndarray) -> np.ndarray:
        """The coarse points that the points of ``boxes`` may read."""
        first, last = tuple(boxes[:, :, 0].T), tuple(boxes[:, :, 1].T - 1)
        ends = []
        for index in (first, last):
            stencil, _ = _stencil(self._points, level - 1, index, self._conservative)
            ends.append(np.stack([np.stack(at, axis=1) for at in stencil]))
        return np.stack([ends[0].min(axis=0), ends[1].max(axis=0) + 1], axis=2)

    @staticmethod
    def _unchanged(
        news: Sequence[Any],
        boxes: np.ndarray,
        olds: Sequence[Any],
        old_boxes: np.ndarray,
        pairs: _Pairs,
    ) -> np.ndarray:
        """The pairs of a new patch and an old one with its box and its ranks."""
        same = np.flatnonzero(
            (boxes[pairs.target] == old_boxes[pairs.source]).all(axis=(1, 2))
            & (pairs.shift == 0).all(axis=1)
        )
        numbers = zip(
            pairs.target[same].tolist(), pairs.source[same].tolist(), strict=True
        )
        ranks = [news[t].ranks == olds[s].ranks for t, s in numbers]
        return same[np.array(ranks, dtype=bool)]

    def _fill(
        self,
        level: int,
        missing: tuple[np.ndarray, np.ndarray, Index],
        new: tuple[int, np.ndarray],
        coarse: tuple[int, np.ndarray],
        pairs: _Pairs,
    ) -> _Fill:
        """The ``missing`` points of the new patches from the new level below.

        ``pairs`` are those of the coarse points each patch may read, the second of
        ``new``, and the coarse patches, the second of ``coarse``.
        """
        patch, index, where = missing
        new_first, reach = new
        below_first, below = coarse
        # the coarse points around them, numbered per new patch
        needed = np.zeros(len(reach), dtype=bool)
        needed[patch] = True
        buffer = _Numbered.of(reach, needed)
        holder, place = _holders(buffer, below, pairs[needed[pairs.target]])
        stencil, factors = _stencil(self._points, level - 1, where, self._conservative)
        columns = np.stack([buffer.number(patch, at) for at in stencil], axis=1)
        available = holder[columns] >= 0
        weights = offsets = distances = None
        if self._conservative:
            instead = columns[:, :1]
            offsets = _offsets(self._new, level, where)
            distances = _slope_distances(self._new, level, where)
        else:
            # without the missing coarse points, renormalised; the coarse cell under a
            # fine one is always there (`AMRHierarchy.add_patch`), so the sum is positive
            linear = np.where(available, np.stack(factors, axis=1), 0.0)
            weights = linear / np.sum(list(linear.T), axis=0)[:, None]
            largest = np.argmax(linear, axis=1)
            instead = np.take_along_axis(columns, largest[:, None], axis=1)
        # a missing point has no weight, or no slope: read one that is there
        columns = np.where(available, columns, instead)
        used = np.zeros(buffer.size, dtype=bool)
        used[columns.reshape(-1)] = True
        slot = np.cumsum(used) - 1
        slots = np.flatnonzero(used)
        return _Fill(
            new_first + patch,
            index,
            (
                new_first + buffer.points(slots)[0],
                below_first + holder[slots],
                place[slots],
            ),
            slot[columns],
            weights,
            offsets,
            distances,
        )

    def _rows(self, level: int, new: tuple, old: tuple, coarse: tuple) -> _Rows:
        news, boxes, local, new_first = new
        olds, old_boxes, old_first = old
        below, below_local, below_first = coarse
        shifts = np.array(self._points.shifts(level), dtype=np.int64)
        pairs = _pairs(boxes, old_boxes, shifts)
        # the patches this rank takes part in: it holds them, or something they read
        old_local = np.array([patch.is_local for patch in olds], dtype=bool)
        active = local.copy()
        active[pairs.target[old_local[pairs.source]]] = True
        # level 0 has none below
        reach = self._coarse_boxes(level, boxes) if level else boxes
        shifts = np.array(self._points.shifts(max(level - 1, 0)), dtype=np.int64)
        from_below = _pairs(reach, below, shifts)
        active[from_below.target[below_local[from_below.source]]] = True
        pairs = pairs[active[pairs.target]]
        # a patch that is kept, on the same ranks: whole, then what later patches overwrite
        same = self._unchanged(news, boxes, olds, old_boxes, pairs)
        since = np.full(len(news), -1, dtype=np.int64)
        since[pairs.target[same]] = same
        kept = since >= 0
        whole = [
            (new_first + t, old_first + s)
            for t, s in zip(
                pairs.target[same].tolist(), pairs.source[same].tolist(), strict=True
            )
            if local[t]
        ]
        pairs = pairs[np.arange(pairs.target.size) > since[pairs.target]]
        touched = np.zeros(len(news), dtype=bool)
        touched[pairs.target] = True
        points = _Numbered.of(boxes, active & (touched | ~kept))
        holder, place = _holders(points, old_boxes, pairs)
        found = np.flatnonzero(holder >= 0)
        patch, index, _ = points.points(found)
        copied = (
            new_first + patch,
            index,
            old_first + holder[found],
            place[found],
        )
        missing = np.zeros(0, dtype=np.int64)
        if level:
            missing = np.flatnonzero(holder < 0)
            missing = missing[~kept[points.points(missing)[0]]]
        if not missing.size:
            return _Rows(whole, copied, None)
        fill = self._fill(
            level,
            points.points(missing),
            (new_first, reach),
            (below_first, below),
            from_below,
        )
        return _Rows(whole, copied, fill)

    def __init__(
        self,
        old: AMRHierarchy,
        new: AMRHierarchy,
        centering: str,
        conservative: bool,
    ) -> None:
        self._new = new
        self._conservative = conservative
        self._points = _Points(new, staggering(centering, new.ndim))
        self._me = new.comm.Get_rank()
        self.levels = []
        old_first = new_first = coarse_first = 0
        coarse, coarse_local = np.zeros((0, new.ndim, 2), dtype=np.int64), []
        for level in range(new.max_level + 1):
            olds = old.patches_at_level(level) if level <= old.max_level else ()
            news = new.patches_at_level(level)
            boxes = self._boxes(news)
            local = [patch.is_local for patch in news]
            self.levels.append(
                self._rows(
                    level,
                    (news, boxes, np.array(local, dtype=bool), new_first),
                    (olds, self._boxes(olds), old_first),
                    (coarse, np.array(coarse_local, dtype=bool), coarse_first),
                )
            )
            coarse, coarse_local, coarse_first = boxes, local, new_first
            old_first += len(olds)
            new_first += len(news)


# The transfer --------------------------------------------------------------------------- #


class _Transfer:
    """The rows of a `_Geometry` for the fields of one halo and split, executed per field."""

    @staticmethod
    def _local_fill(
        targets: Placement, fill: _Fill, read: np.ndarray, me: int
    ) -> tuple | None:
        """What this rank computes: the places written, those read, weights and offsets."""
        row, rank, flat = targets.locate(
            fill.patch, targets.stored(fill.patch, fill.point), write=True
        )
        row, flat = row[rank == me], flat[rank == me]
        if not row.size:
            return None
        return (
            xp.asarray(flat.astype(np.intp)),
            xp.asarray(read[fill.stencil[row]].astype(np.intp)),
            None if fill.weights is None else xp.asarray(fill.weights[row]),
            None if fill.offsets is None else xp.asarray(fill.offsets[row]),
            None
            if fill.distances is None
            else tuple(xp.asarray(each[row]) for each in fill.distances),
        )

    def __init__(
        self, old: AMRHierarchy, new: AMRHierarchy, name: str, geometry: _Geometry
    ) -> None:
        """Find where the points are; collective, ``name`` is any field of the kind."""
        self._old, self._new = old, new
        components = int(new._field_specs[name].get("num_components") or 1)
        comm = new.comm
        me, serial = comm.Get_rank(), comm.Get_size() == 1
        sources, targets = Placement(old, name), Placement(new, name)
        ranks = [patch.ranks for patch in new.patches]
        count = np.array([len(some) for some in ranks], dtype=np.int64)
        ranks = np.array([rank for some in ranks for rank in some], dtype=np.int64)
        self._steps = []
        for rows in geometry.levels:
            patch, index, old_patch, old_index = rows.copied
            row, rank, flat = targets.locate(
                patch, targets.stored(patch, index), write=True
            )
            _, old_rank, old_flat = sources.locate(
                old_patch, sources.stored(old_patch, old_index), write=False
            )
            columns = [(old_rank[row], 0, old_flat[row], rank, 0, flat)]
            scratch = None if serial else 0
            fill = None
            if rows.fill is not None:
                # the coarse values, on every rank of the patch that reads them
                patch, below, index = rows.fill.slots
                _, slot_rank, read = targets.locate(
                    below, targets.stored(below, index), write=False
                )
                if not serial:  # else read from the finished level below, where it is
                    slot, number = _walk(
                        count[patch][:, None],
                        (_starts(count)[patch], np.ones((patch.size, 1), dtype=int)),
                    )
                    reader = ranks[number]
                    mine = reader == me
                    place = np.where(mine, np.cumsum(mine) - 1, 0)
                    columns.append((slot_rank[slot], 1, read[slot], reader, 1, place))
                    read = np.zeros(patch.size, dtype=np.int64)
                    read[slot[mine]] = place[mine]
                    scratch = int(np.count_nonzero(mine))
                fill = self._local_fill(targets, rows.fill, read, me)
            rows_of = [
                np.concatenate(
                    [np.broadcast_to(part[k], part[0].shape) for part in columns]
                )
                for k in range(6)
            ]
            # all components of a point in one message
            rows_of[2], rows_of[5], rows_of[0], rows_of[1], rows_of[3], rows_of[4] = (
                component_rows(
                    components,
                    (rows_of[2], rows_of[5]),
                    (rows_of[0], rows_of[1], rows_of[3], rows_of[4]),
                )
            )
            plan = mpa.IndexPlan(*rows_of, comm=comm)
            self._steps.append((rows.whole, plan, scratch, fill))

    def execute(self, name: str) -> None:
        """Move field ``name``; collective."""
        field = flat_field(self._new, name)
        source, target = flat_field(self._old, name).data, field.data
        field.stale_halos = True
        components = field.components
        old, new = self._old.patches, self._new.patches
        for whole, plan, scratch, fill in self._steps:
            for number, previous in whole:
                new[number].field(name).local[...] = old[previous].field(name).local
            coarse = target
            if scratch is None:  # one rank
                plan.execute([source], [target])
            else:
                coarse = xp.zeros(max(scratch, 1) * components, dtype=target.dtype)
                plan.execute([source, target], [target, coarse])
            if fill is None:
                continue
            places, stencil, weights, offsets, distances = fill
            # a point's components are next to each other
            into = target.reshape(-1, components)
            coarse = coarse.reshape(-1, components)
            for component in range(components):
                values = coarse[:, component][stencil]
                if offsets is None:
                    into[places, component] = _weighted_sum(values, weights)
                else:
                    into[places, component] = conservative_from_below(
                        values, offsets, distances
                    )


@sp.profile("patchwork.regrid_transfer", tags=PROFILE_TAGS)
def transfer(old: AMRHierarchy, new: AMRHierarchy, names: Sequence[str]) -> None:
    """Fill the fields ``names`` of ``new`` from ``old``, level by level (collective).

    A point of a new patch takes the value of an old patch of the same level
    that has it (the last one in the order of `AMRHierarchy.patches`), else the
    (bi/tri)linear interpolation of the new level below, per axis by its kind for a face
    or edge field (for a conservative field, `conservative_from_below`). Coarse points
    on no patch are left out and the weights renormalised. Only the patches' own points
    are written; the halos stay zero. Fields of one centering and kind of fill share
    their rows.
    """
    groups: dict[tuple, dict[tuple, list[str]]] = {}
    for name in names:
        spec = new._field_specs[name]
        kind = (spec["centering"], spec["conservative"])
        stored = tuple(
            hierarchy._field_specs[name].get(key)
            for hierarchy in (old, new)
            for key in ("halo", "split", "num_components")
        )
        groups.setdefault(kind, {}).setdefault(stored, []).append(name)
    for (centering, conservative), fields in groups.items():
        geometry = _Geometry(old, new, centering, conservative)
        for some in fields.values():
            moves = _Transfer(old, new, some[0], geometry)
            for name in some:
                moves.execute(name)


_TRANSFER_KERNEL: Any = None


def transfer_ratios(hierarchy: AMRHierarchy, top: int) -> np.ndarray:
    """The per-level, per-axis ratios of a 2D hierarchy up to ``top``, as a table."""
    return np.ascontiguousarray(ratio_table(hierarchy, top)[:, :2])


def transfer_cells_2d(
    old: AMRHierarchy, new: AMRHierarchy, names: Sequence[str]
) -> bool:
    """Move 2D cell-centered float64 fields on one rank with the C++ kernel.

    Returns False (without touching ``new``) when the configuration is not the
    single-rank, non-periodic, non-conservative cell-centered 2D case.
    """
    if (
        new.ndim != 2
        or new.comm.Get_size() != 1
        or any(old.periodic)
        or any(new.periodic)
    ):
        return False
    for name in names:
        spec = new._field_specs[name]
        if (
            spec["centering"] != "cell"
            or spec["conservative"]
            or np.dtype(spec["dtype"]) != np.dtype(np.float64)
            or np.dtype(old._field_specs[name]["dtype"]) != np.dtype(np.float64)
            or old._field_specs[name]["centering"] != "cell"
        ):
            return False
    if not names:
        return True
    try:
        global _TRANSFER_KERNEL
        raw = _TRANSFER_KERNEL
        if raw is None:
            from patchwork.kernels.transfer_cells_2d import kernel

            raw = kernel
            _TRANSFER_KERNEL = raw
        old_boxes, old_levels = _grid_meta(old)
        new_boxes, new_levels = _grid_meta(new)
        old_patches, new_patches = old.patches, new.patches
        base_x, base_y = int(new.base_shape[0]), int(new.base_shape[1])
        ratios = transfer_ratios(new, int(new_levels.max(initial=0)))
        for name in names:
            old_flat = flat_field(old, name)
            new_flat = flat_field(new, name)
            new_flat.stale_halos = True
            old_data, new_data = host_copies(old_flat.data, new_flat.data)
            old_halo = old_patches[0].field(name).layout.halo
            new_halo = new_patches[0].field(name).layout.halo
            tables = (
                old_boxes,
                old_levels,
                np.ascontiguousarray(old_flat.offsets, dtype=np.int64),
                int(old_halo[0]),
                int(old_halo[1]),
                new_boxes,
                new_levels,
                np.ascontiguousarray(new_flat.offsets, dtype=np.int64),
                int(new_halo[0]),
                int(new_halo[1]),
                base_x,
                base_y,
                ratios,
            )
            each_component(
                old_data,
                new_data,
                new_flat.components,
                lambda source, target, tables=tables: raw(source, target, *tables),
            )
            to_target(new_data, new_flat.data)
        return True
    except Exception:  # noqa: BLE001 -- the general Python transfer stands in
        return False
