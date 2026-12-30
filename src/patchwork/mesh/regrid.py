"""Regridding: patches where tagged cells say the mesh needs to be finer.

Three steps, each usable on its own:

1. **Tagging** marks the cells of each level that need the next finer level:
   `gradient_tags` where a field changes by more than a threshold across a
   cell, `function_tags` where a function of the position says so,
   `marker_tags` where a cell holds more than a number of markers, or any
   boolean array of a level's shape.
2. **Placing the patches**, in one of two ways:

   - clustering (`cluster`, the Berger-Rigoutsos algorithm) covers the
     tagged cells of a level with few boxes (intervals in 1D, rectangles in 2D),
     each at least ``efficiency`` full of tagged cells and at most ``max_size``
     cells long;
   - a quadtree (an octree in 3D, `quadtree_boxes`) cuts every level into
     aligned square blocks of ``block_size`` cells and refines each block that
     holds a tag: the blocks of level ``k + 1`` are the children of those of
     level ``k``, and every patch is one block.
3. `AMRHierarchy.regrid` builds the
   new hierarchy from the boxes, level by level from the coarsest, and moves the
   fields into it: copied where an old patch of the same level was, else
   interpolated from the new level below.

The new levels are properly nested: a patch keeps ``nesting`` cells of the
level below between itself and the edge of that level, except at the edge of
the domain, so that the halo of every patch can be interpolated from the level
below.
"""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np
import scope_profiler as sp
from maybempi import MPI
from methodcard import method

from patchwork._profiling import PROFILE_TAGS
from patchwork.mesh.halos import _Points
from patchwork.mesh.hierarchy import _coarsen_box, _grid_meta, _refine_box
from patchwork.mesh.ratios import Ratio, scale_of_level
from patchwork.mesh.schedules import flat_field, ratio_table

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from patchwork.mesh.hierarchy import AMRHierarchy, IndexBox

Box = tuple[tuple[int, int], ...]


_TAG_LAYOUTS: dict[tuple, tuple] = {}
_GRADIENT_KERNEL: Any = None
_BOXES_KERNEL: Any = None
_BOX_SCRATCH: dict[int, list] = {}
_FLOAT64 = np.dtype(np.float64)
#: Default quadtree block size, rounded up to a multiple of the refinement ratios.
_DEFAULT_BLOCK_SIZE = 16


def _unpack_words_into(
    buffer: np.ndarray,
    words: np.ndarray,
    word_offsets: np.ndarray,
    boxes: np.ndarray,
    levels: np.ndarray,
    offsets: np.ndarray,
    shapes: np.ndarray,
) -> None:
    """Unpack compact per-patch word bitsets into the packed level tag buffer."""
    words_u = np.asarray(words).view(np.uint64)
    shifts = np.arange(64, dtype=np.uint64)
    nlevels = len(offsets)
    for p in range(len(levels)):
        level = int(levels[p])
        if not 0 <= level < nlevels:
            continue
        x0, x1 = int(boxes[p, 0]), int(boxes[p, 1])
        y0, y1 = int(boxes[p, 2]), int(boxes[p, 3])
        nx, ny = x1 - x0, y1 - y0
        if nx <= 0 or ny <= 0:
            continue
        cw = (ny + 63) >> 6
        base = int(word_offsets[p])
        block = words_u[base : base + nx * cw].reshape(nx, cw, 1)
        unpacked = (
            ((block >> shifts) & np.uint64(1))
            .astype(np.bool_)
            .reshape(nx, cw * 64)[:, :ny]
        )
        sx, sy = int(shapes[level, 0]), int(shapes[level, 1])
        start = int(offsets[level])
        buffer[start : start + sx * sy].reshape(sx, sy)[x0:x1, y0:y1] = unpacked


class _PackedTags(dict):
    """Tag arrays that are views of one flat boolean buffer, level after level."""

    __slots__ = (
        "buffer",
        "offsets",
        "shapes",
        "key",
        "present",
        "top",
        "words",
        "word_offsets",
        "word_total",
        "lazy",
        "state",
        "boxes",
        "levels",
    )

    def __init__(
        self,
        mapping,
        buffer,
        offsets,
        shapes,
        key=None,
        present=None,
        top=None,
        words=None,
        word_offsets=None,
        word_total=None,
        state=None,
        boxes=None,
        levels=None,
    ) -> None:
        super().__init__()
        self.buffer = buffer
        self.offsets = offsets
        self.shapes = shapes
        self.key = key
        self.present = present
        self.top = top
        self.words = words
        self.word_offsets = word_offsets
        self.word_total = word_total
        self.lazy = mapping is None
        self.boxes = boxes
        self.levels = levels
        # 0: words untouched, no views handed out; 1: views into the buffer
        # may be edited (repack from the buffer); 2: the mapping diverged.
        self.state = [0 if mapping is None else 1] if state is None else state
        if mapping is not None:
            dict.update(self, mapping)

    def _materialize(self) -> None:
        if not self.lazy:
            return
        if self.state[0] == 0:
            self.state[0] = 1
        self.lazy = False
        offsets = self.offsets
        shapes = self.shapes
        buffer = self.buffer
        if buffer is None:
            total = sum(
                int(shapes[level, 0]) * int(shapes[level, 1])
                for level in range(len(offsets))
            )
            buffer = np.zeros(total, dtype=np.bool_)
            if (
                self.words is not None
                and self.boxes is not None
                and self.levels is not None
                and self.word_offsets is not None
            ):
                _unpack_words_into(
                    buffer,
                    self.words,
                    self.word_offsets,
                    self.boxes,
                    self.levels,
                    offsets,
                    shapes,
                )
            self.buffer = buffer
        for level in range(len(offsets)):
            start = int(offsets[level])
            nx, ny = int(shapes[level, 0]), int(shapes[level, 1])
            dict.__setitem__(
                self, level, buffer[start : start + nx * ny].reshape((nx, ny))
            )

    def get(self, key, default=None):
        self._materialize()
        return dict.get(self, key, default)

    def keys(self):
        self._materialize()
        return dict.keys(self)

    def values(self):
        self._materialize()
        return dict.values(self)

    def items(self):
        self._materialize()
        return dict.items(self)

    def copy(self):
        self._materialize()
        return dict.copy(self)

    def update(self, *args, **kwargs):
        self._materialize()
        self.state[0] = 2
        dict.update(self, *args, **kwargs)

    def clear(self):
        self._materialize()
        self.state[0] = 2
        dict.clear(self)

    def pop(self, *args):
        self._materialize()
        self.state[0] = 2
        return dict.pop(self, *args)

    def popitem(self):
        self._materialize()
        self.state[0] = 2
        return dict.popitem(self)

    def setdefault(self, key, default=None):
        self._materialize()
        if key not in self:
            self.state[0] = 2
        return dict.setdefault(self, key, default)

    def __getitem__(self, key):
        self._materialize()
        return dict.__getitem__(self, key)

    def __setitem__(self, key, value):
        self._materialize()
        self.state[0] = 2
        dict.__setitem__(self, key, value)

    def __delitem__(self, key):
        self._materialize()
        self.state[0] = 2
        dict.__delitem__(self, key)

    def __iter__(self):
        self._materialize()
        return dict.__iter__(self)

    def __contains__(self, key):
        self._materialize()
        return dict.__contains__(self, key)

    def __len__(self):
        self._materialize()
        return dict.__len__(self)

    def __ior__(self, other):
        self.update(other)
        return self

    def __eq__(self, other):
        self._materialize()
        return dict.__eq__(self, other)

    def __ne__(self, other):
        self._materialize()
        return dict.__ne__(self, other)

    def __repr__(self):
        self._materialize()
        return dict.__repr__(self)


class _WordTags:
    """Combined tags as row-bitset words, for the compiled 2D clustering."""

    __slots__ = (
        "words",
        "word_offsets",
        "word_total",
        "shapes",
        "offsets",
        "key",
        "top",
        "nlevels",
    )

    def __init__(
        self, words, word_offsets, word_total, shapes, offsets, top, key, nlevels
    ) -> None:
        self.words = words
        self.word_offsets = word_offsets
        self.word_total = word_total
        self.shapes = shapes
        self.offsets = offsets
        self.top = top
        self.key = key
        self.nlevels = nlevels

    def __len__(self) -> int:
        return self.nlevels


def _tag_layout(hierarchy: AMRHierarchy, key: tuple, nlevels: int) -> tuple:
    """The packed tag and word offsets of every level, kept by ``key``."""
    cached = _TAG_LAYOUTS.get(key)
    if cached is None:
        shapes = np.array(
            [hierarchy.level_shape(level) for level in range(nlevels)],
            dtype=np.int64,
        )
        tag_offsets = np.empty(nlevels, dtype=np.int64)
        word_offsets = np.empty(nlevels, dtype=np.int64)
        total = 0
        word_total = 0
        spans = []
        for level in range(nlevels):
            tag_offsets[level] = total
            word_offsets[level] = word_total
            nx, ny = int(shapes[level, 0]), int(shapes[level, 1])
            size = nx * ny
            spans.append((total, total + size, (nx, ny)))
            total += size
            word_total += nx * ((ny + 63) >> 6)
        cached = (shapes, tag_offsets, total, spans, word_offsets, word_total)
        _TAG_LAYOUTS[key] = cached
    return cached


def _prepare_tag_meta(hierarchy: AMRHierarchy, name: str) -> tuple | None:
    """The tag kernel inputs of a hierarchy field, for the cached fast path."""
    flat = flat_field(hierarchy, name)
    boxes, levels = _grid_meta(hierarchy)
    fast_halos = getattr(hierarchy, "_fast_halos", None)
    if fast_halos is not None and name in fast_halos:
        hx, hy = fast_halos[name]
    else:
        spec = hierarchy._field_specs[name]
        halo = spec["halo"]
        if isinstance(halo, int):
            hx = hy = halo
        else:
            hx, hy = int(halo[0]), int(halo[1])
    nlevels = hierarchy.max_level + 1
    key = (hierarchy.base_shape, hierarchy.refinement_ratio, nlevels)
    cached = _tag_layout(hierarchy, key, nlevels)
    patches = hierarchy.patches
    patch_word_offsets = np.empty(len(patches), dtype=np.int64)
    compact_total = 0
    for number, patch in enumerate(patches):
        nx, ny = patch.shape
        patch_word_offsets[number] = compact_total
        compact_total += nx * ((ny + 63) >> 6)
    return (
        flat,
        boxes,
        levels,
        hx,
        hy,
        key,
        cached,
        patch_word_offsets,
        compact_total,
    )


def _gradient_tags_2d(
    hierarchy: AMRHierarchy, name: str, spec: dict[str, Any], threshold: float
) -> dict[int, np.ndarray] | None:
    """The compiled single-rank 2D cell-centered ``gradient_tags``, or None to fall back."""
    if (
        hierarchy.ndim != 2
        or spec["centering"] != "cell"
        or np.dtype(spec["dtype"]) != _FLOAT64
    ):
        return None
    if hierarchy.comm.Get_size() > 1 and not getattr(
        hierarchy, "_fast_single_patches", False
    ):
        single = all(len(patch.ranks) == 1 for patch in hierarchy.patches)
        hierarchy._fast_single_patches = single
        if not single:
            return None
    try:
        global _GRADIENT_KERNEL
        raw = _GRADIENT_KERNEL
        if raw is None:
            from patchwork.kernels.gradient_tags_2d import kernel

            host: Any = kernel.host_kernel.kernel
            raw = host.get("cpp")
            _GRADIENT_KERNEL = raw
        tag_cache = getattr(hierarchy, "_fast_tag_cache", None)
        meta = None if tag_cache is None else tag_cache.get(name)
        if meta is None:
            meta = _prepare_tag_meta(hierarchy, name)
            if meta is None:
                return None
            if tag_cache is not None:
                tag_cache[name] = meta
        (
            flat,
            boxes,
            levels,
            hx,
            hy,
            key,
            cached,
            patch_word_offsets,
            compact_total,
        ) = meta
        # found on the host: a field on the device is copied as a whole
        data = xp.to_numpy(flat.data)
        shapes, tag_offsets, _total, _spans, _wo, _wt = cached
        words = np.zeros(max(compact_total, 1), dtype=np.int64)
        present = np.empty(1, dtype=np.int64)
        raw(
            data,
            boxes,
            levels,
            flat.offsets,
            hx,
            hy,
            float(threshold),
            words,
            patch_word_offsets,
            present,
        )
        top = int(present[0])
        return _PackedTags(
            None,
            None,
            tag_offsets,
            shapes,
            key,
            present,
            top,
            words,
            patch_word_offsets,
            compact_total,
            boxes=boxes,
            levels=levels,
        )
    except Exception:  # noqa: BLE001 -- no compiled kernel or unsupported layout
        return None


# Tagging -------------------------------------------------------------------------------- #


def _centres(hierarchy: AMRHierarchy, level: int) -> list[np.ndarray]:
    """The cell centres of a whole level, one array of the level's shape per axis."""
    axes = []
    for axis in range(hierarchy.ndim):
        nodes = hierarchy.node_positions(level, axis)
        axes.append(0.5 * (nodes[:-1] + nodes[1:]))
    return list(np.meshgrid(*axes, indexing="ij"))


def _domain_cells(hierarchy: AMRHierarchy, level: int) -> np.ndarray:
    """Which cells of a level are in the domain."""
    scale = hierarchy.level_scale(level)
    cells = np.zeros(hierarchy.level_shape(level), dtype=bool)
    for patch in hierarchy.patches_at_level(0):
        cells[tuple(slice(lo, hi) for lo, hi in _refine_box(patch.box, scale))] = True
    return cells


def function_tags(
    hierarchy: AMRHierarchy, function: Callable[..., Any], levels: int
) -> dict[int, np.ndarray]:
    """Tag the cells of levels ``0 .. levels - 1`` where ``function`` is true.

    ``function(x)`` in 1D, ``function(x, y)`` in 2D, gets the coordinates of
    the cell centres of a whole level and returns booleans; cells outside the
    domain are never tagged. The tags of level ``k`` ask for patches on level
    ``k + 1``, so ``levels`` is the number of refined levels wanted.
    """
    tags = {}
    for level in range(levels):
        shape = hierarchy.level_shape(level)
        values = np.asarray(function(*_centres(hierarchy, level)), dtype=bool)
        tags[level] = np.broadcast_to(values, shape) & _domain_cells(hierarchy, level)
    return tags


def _count_markers_uniform(
    hierarchy: AMRHierarchy, points: np.ndarray, level: int
) -> np.ndarray | None:
    """The fast histogram of the points in a uniform hierarchy, or None to fall back.

    In 2D and 3D this is the compiled ``marker_count_2d`` / ``marker_count_3d``
    kernel; in 1D it is ``np.bincount``. Graded and mapped hierarchies, where a
    cell has neither one width nor the same width on every level, return None
    for ``np.histogramdd``.
    """
    ndim = hierarchy.ndim
    if ndim not in (1, 2, 3) or hierarchy.graded or hierarchy.mapped:
        return None
    shape = tuple(int(n) for n in hierarchy.level_shape(level))
    spacing = tuple(float(s) for s in hierarchy.spacing(level))
    lower = tuple(float(bounds[0]) for bounds in hierarchy.bounds)
    upper = tuple(lo + n * dx for lo, n, dx in zip(lower, shape, spacing, strict=True))
    if ndim == 1:
        (nx,) = shape
        (dx,) = spacing
        (x0,) = lower
        (x1,) = upper
        flat = np.zeros(nx, dtype=np.float64)
        if points.shape[1]:
            x = points[0]
            inside = (x >= x0) & (x <= x1)
            if inside.any():
                ix = np.floor((x[inside] - x0) / dx).astype(np.int64)
                np.clip(ix, 0, nx - 1, out=ix)
                flat[:] = np.bincount(ix, minlength=nx)
        return flat
    flat = np.zeros(int(np.prod(shape)), dtype=np.float64)
    if points.shape[1]:
        try:
            if ndim == 2:
                from patchwork.kernels.marker_count_2d import kernel
            else:
                from patchwork.kernels.marker_count_3d import kernel
            bounds = tuple(
                v for lo, hi in zip(lower, upper, strict=True) for v in (lo, hi)
            )
            kernel(*points, *bounds, *spacing, *shape, flat)
        except Exception:  # noqa: BLE001 -- no compiler: use the general histogram
            return None
    return flat.reshape(shape)


def marker_counts(
    hierarchy: AMRHierarchy, *coordinates: Any, levels: int
) -> dict[int, np.ndarray]:
    """The number of markers in every cell of levels ``0 .. levels - 1``, over all ranks.

    ``marker_counts(x, ...)`` in 1D, ``marker_counts(x, y, ...)`` in 2D: the
    positions of this rank's markers (arrays of one shape). Every level is
    counted whole, whether a patch covers a cell or not, and the counts are
    added over the ranks (collective over ``comm``): every rank gets the same
    arrays, of the levels' shapes (`AMRHierarchy.level_shape`). Markers
    outside the domain (and in the notch of an L) are not counted. The counts
    make the tags of `marker_tags` and, scaled to the cost of a marker, the
    ``cost`` of `AMRHierarchy.regrid`.
    """
    if len(coordinates) != hierarchy.ndim:
        raise ValueError(
            f"marker counts take {hierarchy.ndim} coordinate arrays, "
            f"got {len(coordinates)}"
        )
    if levels < 0:
        raise ValueError("levels must not be negative")
    points = np.stack([np.ravel(np.asarray(c, dtype=float)) for c in coordinates])
    if any(hierarchy.periodic):
        points = points.copy()
        hierarchy.wrap(points)
    counts: dict[int, np.ndarray] = {}
    if not levels:
        return counts
    # one histogram on the finest level; a coarser cell is the sum of its fine cells
    top = levels - 1
    mine = _count_markers_uniform(hierarchy, points, top)
    if mine is None:
        edges = [hierarchy.node_positions(top, axis) for axis in range(points.shape[0])]
        found, _ = np.histogramdd(points.T, bins=edges)
        mine = np.ascontiguousarray(found)
    everyone = np.empty_like(mine)
    hierarchy.comm.Allreduce(mine, everyone, op=MPI.SUM)
    for level in range(top, -1, -1):
        if level < top:
            ratio = tuple(int(r) for r in hierarchy.level_ratio(level + 1))
            # sum the blocks of a coarser cell: a strided slice per offset is
            # much faster than a multi-axis reshape reduction in NumPy
            offsets = list(np.ndindex(ratio))
            first = tuple(
                slice(k, None, r) for k, r in zip(offsets[0], ratio, strict=True)
            )
            coarser = everyone[first].copy()
            for offset in offsets[1:]:
                pieces = tuple(
                    slice(k, None, r) for k, r in zip(offset, ratio, strict=True)
                )
                coarser += everyone[pieces]
            everyone = coarser
        counts[level] = np.where(_domain_cells(hierarchy, level), everyone, 0.0)
    return dict(sorted(counts.items()))


def marker_tags(
    hierarchy: AMRHierarchy, *coordinates: Any, per_cell: float, levels: int
) -> dict[int, np.ndarray]:
    """Tag the cells of levels ``0 .. levels - 1`` that hold more than ``per_cell`` markers.

    ``marker_tags(x, ...)`` in 1D, ``marker_tags(x, y, ...)`` in 2D, counted
    by `marker_counts` (collective over ``comm``, the same tags on every
    rank). Refinement driven by these tags stops where the cells of a level
    hold at most ``per_cell`` markers each, as a particle tree stops splitting
    at its leaf capacity.
    """
    counts = marker_counts(hierarchy, *coordinates, levels=levels)
    return {level: found > per_cell for level, found in counts.items()}


@sp.profile("patchwork.gradient_tags", tags=PROFILE_TAGS)
@method(
    equations={
        "cells": r"\text{tag } i \iff \max_{j \in N(i)} |u_i - u_j| > \tau \quad \text{(two neighbours in 1D, four in 2D)}",
        "nodes": r"\text{tag } K \iff \max_{p \in K} \phi_p - \min_{p \in K} \phi_p > \tau",
    },
    assumptions=(
        "the change per cell of each level: tagging stops once the cells resolve the field",
        "only points of one patch are compared; the tags are combined over the ranks by `regrid`",
    ),
)
def gradient_tags(
    hierarchy: AMRHierarchy, name: str, threshold: float
) -> dict[int, np.ndarray]:
    """Tag the cells across which field ``name`` changes by more than ``threshold``.

    Cell-centered: a cell is tagged where its value differs by more than
    ``threshold`` from one of its neighbours (two in 1D, four in 2D).
    Node-centered: where the values at its corners span more than
    ``threshold``. The change is per
    cell of each level, so a finer level, with smaller cells, sees a smaller
    change: tagging stops once the cells resolve the field.

    Every existing level is tagged, from the data each rank holds, comparing
    only points of the same patch: where a patch is split over ranks, the halos
    between its blocks are filled first (``update_halos``, collective over the
    patch's ranks). The tags are combined over the ranks by
    `AMRHierarchy.regrid`.
    """
    spec = hierarchy._field_specs.get(name)
    if spec is None:
        raise KeyError(f"hierarchy has no field {name!r}")
    if spec["centering"] not in ("cell", "node"):
        raise NotImplementedError(
            f"gradient_tags takes cell- or node-centered fields, not {spec['centering']}s"
        )
    hierarchy._needs_scalar(name, "gradient_tags")
    fast = _gradient_tags_2d(hierarchy, name, spec, threshold)
    if fast is not None:
        return fast
    nodal = spec["centering"] == "node"
    points = _Points(hierarchy, nodal)
    tags = {
        level: np.zeros(hierarchy.level_shape(level), dtype=bool)
        for level in range(hierarchy.max_level + 1)
    }
    for patch in hierarchy.local_patches:
        array = patch.field(name)
        layout = array.layout
        if layout.distributed and any(layout.halo):
            array.update_halos()  # the seams between this patch's ranks
        # the tags are found on the host: a copy of a field on the device
        storage = xp.to_numpy(array.local_with_halos)
        # level indices of the storage's points
        axes = [
            lo + np.arange(b0 - h, b1 + h)
            for (lo, _), (b0, b1), h in zip(
                patch.box, layout.index_bounds, layout.halo, strict=True
            )
        ]
        index = np.meshgrid(*axes, indexing="ij")
        # the patch's own points only (its halo beyond them is not filled)
        valid = np.ones(storage.shape, dtype=bool)
        for values, (lo, hi) in zip(index, points.own(patch), strict=True):
            valid &= (values >= lo) & (values < hi)
        if nodal:
            ndim = storage.ndim
            shifts = list(itertools.product((0, 1), repeat=ndim))

            def corner(array: np.ndarray, shift: tuple[int, ...]) -> np.ndarray:
                return array[
                    tuple(
                        slice(s, s + n - 1)
                        for s, n in zip(shift, array.shape, strict=True)
                    )
                ]

            corners = [corner(storage, shift) for shift in shifts]
            ok = np.ones(corners[0].shape, dtype=bool)
            for shift in shifts:
                ok &= corner(valid, shift)
            change = np.where(
                ok, np.max(corners, axis=0) - np.min(corners, axis=0), 0.0
            )
            cells = [corner(values, (0,) * ndim) for values in index]
        else:
            change = np.zeros(storage.shape)
            for axis in range(storage.ndim):
                for step in (1, -1):
                    neighbour = np.roll(storage, -step, axis=axis)
                    both = valid & np.roll(valid, -step, axis=axis)
                    # np.roll wraps around the storage: not a neighbour
                    edge = [slice(None)] * storage.ndim
                    edge[axis] = slice(-1, None) if step == 1 else slice(0, 1)
                    both[tuple(edge)] = False
                    change = np.maximum(
                        change, np.where(both, np.abs(storage - neighbour), 0.0)
                    )
            cells = index
        # the patch's own cells in this rank's block
        own = change > threshold
        for values, (x0, x1), (b0, b1) in zip(
            cells, patch.box, layout.index_bounds, strict=True
        ):
            own &= (values >= x0 + b0) & (values < x0 + b1) & (values < x1)
        tags[patch.level][tuple(values[own] for values in cells)] = True
    return tags


def _coarsen(mask: np.ndarray, ratio: Sequence[int]) -> np.ndarray:
    """Which coarse cells hold a true fine cell: ``mask`` over blocks of ``ratio`` (per axis)."""
    blocks = [
        part for n, r in zip(mask.shape, ratio, strict=True) for part in (n // r, r)
    ]
    return np.asarray(mask.reshape(blocks).any(axis=tuple(range(1, 2 * mask.ndim, 2))))


def _grow(
    mask: np.ndarray, width: int, periodic: tuple[bool, ...], outside: bool
) -> np.ndarray:
    """Dilate a mask by ``width`` cells (``outside``: the value beyond non-periodic edges)."""
    result = mask.copy()
    if width <= 0:
        return result
    for axis in range(mask.ndim):
        grown = result.copy()
        for step in range(1, width + 1):
            for sign in (1, -1):
                if periodic[axis]:
                    grown |= np.roll(result, sign * step, axis=axis)
                    continue
                shifted = np.full(result.shape, outside, dtype=bool)
                source = [slice(None)] * mask.ndim
                target = [slice(None)] * mask.ndim
                n = result.shape[axis]
                if step >= n:
                    grown |= shifted if outside else False
                    continue
                if sign == 1:
                    source[axis], target[axis] = slice(0, n - step), slice(step, n)
                else:
                    source[axis], target[axis] = slice(step, n), slice(0, n - step)
                shifted[tuple(target)] = result[tuple(source)]
                grown |= shifted
        result = grown
    return result


def _shrink(mask: np.ndarray, width: int, periodic: tuple[bool, ...]) -> np.ndarray:
    """Erode a mask by ``width`` cells; beyond non-periodic edges counts as inside."""
    return ~_grow(~mask, width, periodic, outside=False)


def _widen(
    boxes: list[IndexBox],
    shape: tuple[int, ...],
    allowed: np.ndarray | None,
    min_size: Sequence[int],
) -> list[IndexBox]:
    """Widen the boxes shorter than ``min_size`` (per axis) into free, allowed cells."""
    taken = np.zeros(shape, dtype=bool)
    for box in boxes:
        taken[tuple(slice(lo, hi) for lo, hi in box)] = True
    result = []
    for box in boxes:
        lows = [lo for lo, _ in box]
        highs = [hi for _, hi in box]
        for axis in range(len(shape)):
            while highs[axis] - lows[axis] < min_size[axis]:
                grew = False
                for side in (-1, 1):  # the lower side first, then the upper one
                    cell = lows[axis] - 1 if side < 0 else highs[axis]
                    if not 0 <= cell < shape[axis]:
                        continue
                    index: list[Any] = [
                        slice(lo, hi) for lo, hi in zip(lows, highs, strict=True)
                    ]
                    index[axis] = cell
                    strip = tuple(index)
                    if taken[strip].any() or (
                        allowed is not None and not allowed[strip].all()
                    ):
                        continue
                    taken[strip] = True
                    if side < 0:
                        lows[axis] -= 1
                    else:
                        highs[axis] += 1
                    grew = True
                    break
                if not grew:
                    break
        result.append(tuple(zip(lows, highs, strict=True)))
    return result


def _others(ndim: int, axis: int) -> tuple[int, ...]:
    return tuple(other for other in range(ndim) if other != axis)


def _shrink_to_tags(tags: np.ndarray, box: Box) -> Box | None:
    inside = tags[tuple(slice(lo, hi) for lo, hi in box)]
    result = []
    for axis, (lo, _) in enumerate(box):
        hit = np.flatnonzero(inside.any(axis=_others(inside.ndim, axis)))
        if not hit.size:
            return None
        result.append((lo + int(hit[0]), lo + int(hit[-1]) + 1))
    return tuple(result)


def _cut(inside: np.ndarray) -> tuple[int, int]:
    """Where to cut a box: ``(axis, offset)`` with ``0 < offset < extent``."""
    signatures = [
        inside.sum(axis=_others(inside.ndim, axis)) for axis in range(inside.ndim)
    ]
    # 1. a row or column without tags, nearest the middle
    best = None
    for axis, signature in enumerate(signatures):
        n = signature.size
        for k in np.flatnonzero(signature == 0):
            score = abs(2 * int(k) - n)
            if best is None or score < best[0]:
                best = (score, axis, int(k))
    if best is not None:
        return best[1], best[2]
    # 2. the strongest zero crossing of the second difference
    best = None
    for axis, signature in enumerate(signatures):
        n = signature.size
        if n < 4:
            continue
        laplacian = np.diff(signature.astype(np.int64), 2)
        for k in range(laplacian.size - 1):
            if laplacian[k] * laplacian[k + 1] < 0:
                strength = abs(int(laplacian[k + 1] - laplacian[k]))
                cut = k + 2
                score = (-strength, abs(2 * cut - n))
                if best is None or score < best[0]:
                    best = (score, axis, cut)
    if best is not None:
        return best[1], best[2]
    # 3. the middle of the longest side
    axis = int(np.argmax(inside.shape))
    return axis, inside.shape[axis] // 2


def _sides(size: int | Sequence[int], ndim: int) -> tuple[int, ...]:
    """A side length per axis, from one number for all or one per axis."""
    sides = tuple(size) if isinstance(size, (tuple, list)) else (size,) * ndim
    if len(sides) != ndim:
        raise ValueError(f"expected one side per axis, {ndim} of them, got {size}")
    return sides  # type: ignore[return-value]


def _chop(box: Box, max_size: Sequence[int] | None) -> list[Box]:
    """Cut a box into nearly equal parts of at most ``max_size`` cells (per axis)."""
    if max_size is None:
        return [box]
    ranges = []
    for (lo, hi), most in zip(box, max_size, strict=True):
        parts = -(-(hi - lo) // most)
        edges = [lo + (hi - lo) * k // parts for k in range(parts + 1)]
        ranges.append(list(zip(edges[:-1], edges[1:], strict=True)))
    return [tuple(parts) for parts in itertools.product(*ranges)]


# Clustering ----------------------------------------------------------------------------- #


@method(
    equations={
        "efficiency": r"\text{keep } B \iff \frac{\#\{\text{tagged cells in } B\}}{|B|} \ge \texttt{efficiency} \text{ and } B \subset \mathcal{A}, \quad \text{chopped into } \lceil n / \texttt{max\_size} \rceil \text{ parts per axis}",
        "signature": r"\Sigma_k = \#\{\text{tagged cells in row (or column) } k\}",
        "inflection": r"\Delta^2_k = \Sigma_{k+2} - 2\Sigma_{k+1} + \Sigma_k, \qquad \text{cut at } k + 2 \text{ where } |\Delta^2_{k+1} - \Delta^2_k| \text{ is largest among sign changes}",
    },
    assumptions=(
        "cut at an empty row or column nearest the middle, else at the strongest inflection (sides of at least 4 cells), else in the middle of the longest side",
        "every part shrinks to its tagged cells; boxes shorter than `min_size` are widened into free allowed cells",
        "the boxes are disjoint and cover every allowed tagged cell",
    ),
    references=(
        "[Berger and Rigoutsos, IEEE Trans. Syst. Man Cybern. 21(5) (1991)](https://ieeexplore.ieee.org/document/120081/)",
    ),
)
def cluster(
    tags: np.ndarray,
    efficiency: float = 0.7,
    max_size: int | Sequence[int] | None = None,
    allowed: np.ndarray | None = None,
    min_size: int | Sequence[int] = 1,
) -> list[IndexBox]:
    """Cover the tagged cells with boxes (the Berger-Rigoutsos algorithm).

    A box is kept when at least ``efficiency`` of its cells are tagged, it
    holds no cell that ``allowed`` forbids, and it is at most ``max_size`` cells
    long on each axis. Otherwise it is cut: at a gap in the tagged cells (a
    row, column or plane without tags; a cell in 1D), else where the number of tagged
    cells per row or column bends most (a zero crossing of its second
    difference), else in the middle of its longest side. Each part shrinks to
    the tagged cells in it. In 1D the boxes are intervals, in 3D boxes.

    Args:
        tags: Booleans, one per cell: a 1D, 2D or 3D array.
        efficiency: The smallest fraction of tagged cells in a box, in (0, 1].
        max_size: The longest side of a box, in cells, one number or one per
            axis; default: no limit.
        allowed: Booleans of the shape of ``tags``: where boxes may go.
            Tagged cells that are not allowed are dropped.
        min_size: The shortest side a box should have, in cells (one number or
            one per axis). A shorter box
            is widened, one row or column at a time, into cells that are
            allowed and that no other box has, as far as there is room: it
            stays shorter where there is none (the shape of ``tags`` or the
            allowed region is narrower).

    Returns:
        Half-open boxes ``((i0, i1),)``, ``((i0, i1), (j0, j1))`` or
        ``((i0, i1), (j0, j1), (k0, k1))`` that do not overlap and cover every
        allowed tagged cell.
    """
    tags = np.asarray(tags, dtype=bool)
    if tags.ndim not in (1, 2, 3):
        raise ValueError("tags must be a 1D, 2D or 3D array")
    if not 0.0 < efficiency <= 1.0:
        raise ValueError(f"efficiency must be in (0, 1], got {efficiency}")
    longest = None if max_size is None else _sides(max_size, tags.ndim)
    shortest = _sides(min_size, tags.ndim)
    if longest is not None and min(longest) < 1:
        raise ValueError(f"max_size must be at least 1, got {max_size}")
    if min(shortest) < 1:
        raise ValueError(f"min_size must be at least 1, got {min_size}")
    if longest is not None and any(
        low > high for low, high in zip(shortest, longest, strict=True)
    ):
        raise ValueError(f"min_size {min_size} exceeds max_size {max_size}")
    if allowed is not None:
        allowed = np.asarray(allowed, dtype=bool)
        if allowed.shape != tags.shape:
            raise ValueError("allowed must have the shape of tags")
        tags = tags & allowed
    boxes: list[IndexBox] = []
    pending: list[Box] = [tuple((0, n) for n in tags.shape)]
    while pending:
        box = _shrink_to_tags(tags, pending.pop())
        if box is None:
            continue
        where = tuple(slice(lo, hi) for lo, hi in box)
        inside = tags[where]
        fits = allowed is None or bool(allowed[where].all())
        if inside.mean() >= efficiency and fits:
            boxes.extend(_chop(box, longest))
            continue
        axis, cut = _cut(inside)
        lo, hi = box[axis]
        first, second = list(box), list(box)
        first[axis] = (lo, lo + cut)
        second[axis] = (lo + cut, hi)
        pending.extend([tuple(second), tuple(first)])  # type: ignore[arg-type]
    if max(shortest) > 1:
        boxes = _widen(boxes, tags.shape, allowed, shortest)
    return sorted(boxes)


# The new hierarchy ---------------------------------------------------------------------- #


_PACK_KERNEL: Any = None


def _pack_patch_tags(hierarchy: AMRHierarchy, tags: Any) -> None:
    """Refresh the compact words from the tag buffer."""
    global _PACK_KERNEL
    raw = _PACK_KERNEL
    if raw is None:
        from patchwork.kernels.pack_tags_2d import kernel

        host: Any = kernel.host_kernel.kernel
        raw = host.get("cpp")
        _PACK_KERNEL = raw
    boxes, levels = _grid_meta(hierarchy)
    raw(
        tags.buffer,
        tags.offsets,
        tags.shapes,
        boxes,
        levels,
        tags.word_offsets,
        tags.words,
        len(levels),
    )


def _ensure_packed_words(hierarchy: AMRHierarchy, tags: Any) -> bool:
    """Whether the compact words of ``tags`` are current, repacking them if needed."""
    if isinstance(tags, _WordTags):
        return tags.words is not None and tags.word_offsets is not None
    if (
        not isinstance(tags, _PackedTags)
        or tags.words is None
        or tags.word_offsets is None
    ):
        return False
    boxes, levels = _grid_meta(hierarchy)
    if tags.boxes is not boxes or tags.levels is not levels:
        return False
    mode = tags.state[0]
    if mode == 2:
        return False
    if mode == 1:
        try:
            _pack_patch_tags(hierarchy, tags)
        except Exception:  # noqa: BLE001 -- no compiled pack kernel
            return False
    return True


def _combine_packed_words(hierarchy: AMRHierarchy, tags: Any) -> _WordTags | None:
    """OR the compact patch tag words across ranks; None if not packed."""
    if not isinstance(tags, _PackedTags) or tags.words is None:
        return None
    nlevels = len(tags.offsets)
    key = (hierarchy.base_shape, hierarchy.refinement_ratio, nlevels)
    if tags.key != key or not _ensure_packed_words(hierarchy, tags):
        return None
    word_total = int(tags.word_total or 0)
    if word_total > 0:
        words = np.empty(word_total, dtype=np.int64)
        hierarchy.comm.Allreduce(tags.words[:word_total], words, op=MPI.BOR)
    else:
        words = np.zeros(1, dtype=np.int64)
    return _WordTags(
        words,
        tags.word_offsets,
        word_total,
        tags.shapes,
        tags.offsets,
        None,
        key,
        nlevels,
    )


def combine_tags(
    hierarchy: AMRHierarchy, tags: Mapping[int, Any]
) -> dict[int, np.ndarray]:
    """Check the tags of each level and combine them over the ranks (logical or)."""
    serial = hierarchy.comm.Get_size() == 1
    if isinstance(tags, _PackedTags):
        nlevels = len(tags.offsets)
        key = (hierarchy.base_shape, hierarchy.refinement_ratio, nlevels)
        if tags.key == key and tags.state[0] != 2:
            if serial:
                if not _ensure_packed_words(hierarchy, tags):
                    return combine_tags(
                        hierarchy, {level: tags[level] for level in range(nlevels)}
                    )
                return _PackedTags(
                    None,
                    tags.buffer,
                    tags.offsets,
                    tags.shapes,
                    key,
                    tags.present,
                    tags.top,
                    tags.words,
                    tags.word_offsets,
                    tags.word_total,
                    state=tags.state,
                    boxes=tags.boxes,
                    levels=tags.levels,
                )
            words = _combine_packed_words(hierarchy, tags)
            if words is not None:
                shapes = tags.shapes
                total = sum(
                    int(shapes[level, 0]) * int(shapes[level, 1])
                    for level in range(nlevels)
                )
                buffer = np.zeros(total, dtype=np.bool_)
                spans = []
                offset = 0
                mapping = {}
                for level in range(nlevels):
                    nx, ny = int(shapes[level, 0]), int(shapes[level, 1])
                    spans.append((offset, offset + nx * ny, (nx, ny)))
                    mapping[level] = buffer[offset : offset + nx * ny].reshape(nx, ny)
                    offset += nx * ny
                boxes, levels_arr = _grid_meta(hierarchy)
                assert tags.word_offsets is not None
                _unpack_words_into(
                    buffer,
                    words.words,
                    tags.word_offsets,
                    boxes,
                    levels_arr,
                    tags.offsets,
                    tags.shapes,
                )
                top = None
                if hasattr(tags, "top"):
                    top = tags.top
                present = tags.present
                result = _PackedTags(
                    mapping,
                    buffer,
                    tags.offsets,
                    tags.shapes,
                    key,
                    present,
                    top,
                    words.words,
                    tags.word_offsets,
                    words.word_total,
                )
                return result
    combined = {}
    for level, values in sorted(tags.items()):
        if int(level) != level or level < 0:
            raise ValueError(f"tags are given per level, not for {level!r}")
        shape = hierarchy.level_shape(int(level))
        array = np.ascontiguousarray(xp.to_numpy(values), dtype=bool)
        if array.shape != shape:
            raise ValueError(
                f"tags of level {level} have the shape {array.shape}, not {shape}"
            )
        if serial:
            combined[int(level)] = array
            continue
        mine = array.astype(np.uint8)
        everyone = np.empty_like(mine)
        hierarchy.comm.Allreduce(mine, everyone, op=MPI.MAX)
        combined[int(level)] = everyone.astype(bool)
    return combined


def _forbidden_cells(
    hierarchy: AMRHierarchy, forbid: Any, level: int
) -> np.ndarray | None:
    """The cells of ``level`` that no patch may cover: a mask, or ``None`` for none."""
    if forbid is None:
        return None
    shape = hierarchy.level_shape(level)
    if callable(forbid):
        values = np.asarray(
            xp.to_numpy(forbid(*_centres(hierarchy, level))), dtype=bool
        )
        return np.ascontiguousarray(np.broadcast_to(values, shape))
    if level not in forbid:
        return None
    values = np.asarray(xp.to_numpy(forbid[level]), dtype=bool)
    if values.shape != shape:
        raise ValueError(
            f"forbid of level {level} has the shape {values.shape}, not {shape}"
        )
    return values


class _RawBoxes:
    """Refined boxes still in the kernel's packed output arrays."""

    __slots__ = ("boxes_out", "counts", "top", "nlevels", "capacity")
    is_raw_boxes = True

    def __init__(self, boxes_out, counts, top, nlevels, capacity) -> None:
        self.boxes_out = boxes_out
        self.counts = counts
        self.top = top
        self.nlevels = nlevels
        self.capacity = capacity

    def to_mapping(self) -> dict[int, list[IndexBox]]:
        result: dict[int, list[IndexBox]] = {}
        for level in range(1, self.top + 1):
            count = int(self.counts[level])
            if count <= 0:
                continue
            result[level] = [
                ((row[0], row[1]), (row[2], row[3]))
                for row in self.boxes_out[level, :count].tolist()
            ]
        return result


def _new_boxes_2d_raw(
    hierarchy: AMRHierarchy,
    tags: Any,
    *,
    efficiency: float,
    buffer: int,
    nesting: int,
    max_patch_size: int | None,
) -> _RawBoxes | None:
    """Clustering of validated packed 2D tags, leaving the boxes in packed arrays."""
    if not _ensure_packed_words(hierarchy, tags):
        return None
    nlevels = len(tags.offsets)
    try:
        global _BOXES_KERNEL
        raw = _BOXES_KERNEL
        if raw is None:
            from patchwork.kernels.new_boxes_2d import kernel

            host: Any = kernel.host_kernel.kernel
            raw = host.get("cpp")
            _BOXES_KERNEL = raw
        ratios = np.ascontiguousarray(ratio_table(hierarchy, nlevels)[:, :2])
        max_size = -1 if max_patch_size is None else int(max_patch_size)
        boxes_in, levels_in = _grid_meta(hierarchy)
        scratch = _BOX_SCRATCH.get(nlevels)
        if scratch is None:
            capacity = 64
            boxes_out = np.empty((nlevels + 1, capacity, 4), dtype=np.int64)
            counts = np.empty(nlevels + 1, dtype=np.int64)
            scratch = [capacity, boxes_out, counts]
            _BOX_SCRATCH[nlevels] = scratch
        while True:
            capacity, boxes_out, counts = scratch
            raw(
                tags.words,
                tags.word_offsets,
                boxes_in,
                levels_in,
                tags.shapes,
                nlevels,
                ratios,
                float(efficiency),
                int(buffer),
                int(nesting),
                int(max_size),
                boxes_out,
                counts,
                capacity,
            )
            top = int(counts[0])
            found = [int(counts[level]) for level in range(1, top + 1)]
            needed = max(found, default=0)
            if needed <= capacity:
                return _RawBoxes(boxes_out, counts, top, nlevels, capacity)
            scratch[0] = capacity = max(needed, capacity * 2)
            scratch[1] = np.empty((nlevels + 1, capacity, 4), dtype=np.int64)
    except Exception:  # noqa: BLE001 -- no compiled kernel
        return None


_META_KERNEL: Any = None


def _rebuild_meta_2d(
    hierarchy: AMRHierarchy,
    base_boxes: np.ndarray,
    base_owners: np.ndarray,
    raw_boxes: _RawBoxes,
    halo_x: int,
    halo_y: int,
    boxes_patch: np.ndarray,
    levels_patch: np.ndarray,
    owners_patch: np.ndarray,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Place the raw refined boxes and fill the patch and storage metadata."""
    global _META_KERNEL
    raw = _META_KERNEL
    if raw is None:
        from patchwork.kernels.rebuild_meta_2d import kernel

        host: Any = kernel.host_kernel.kernel
        raw = host.get("cpp")
        _META_KERNEL = raw
    npatches = boxes_patch.shape[0]
    size_comm = hierarchy.comm.Get_size()
    storage = np.empty(7 * npatches + 3 * size_comm, dtype=np.int64)
    dist_boxes = storage[: 4 * npatches].reshape(npatches, 4)
    dist_levels = storage[4 * npatches : 5 * npatches]
    dist_offsets = storage[5 * npatches : 6 * npatches]
    flat_offsets = storage[6 * npatches : 7 * npatches]
    offset = 7 * npatches
    chunks = storage[offset : offset + size_comm]
    starts = storage[offset + size_comm : offset + 2 * size_comm]
    cell_counts = storage[offset + 2 * size_comm : offset + 3 * size_comm]
    raw(
        base_boxes,
        base_owners,
        raw_boxes.boxes_out,
        raw_boxes.counts,
        raw_boxes.nlevels,
        size_comm,
        hierarchy.comm.Get_rank(),
        int(halo_x),
        int(halo_y),
        boxes_patch,
        levels_patch,
        owners_patch,
        dist_boxes,
        dist_levels,
        dist_offsets,
        flat_offsets,
        chunks,
        starts,
        cell_counts,
        npatches,
    )
    return (
        dist_boxes,
        dist_levels,
        dist_offsets,
        flat_offsets,
        chunks,
        starts,
        cell_counts,
    )


def _new_boxes_2d_kernel(
    hierarchy: AMRHierarchy,
    tags: Any,
    *,
    efficiency: float,
    buffer: int,
    nesting: int,
    max_patch_size: int | None,
) -> dict[int, list[IndexBox]] | None:
    """The compiled clustering of validated packed 2D tags, as box tuples."""
    raw = _new_boxes_2d_raw(
        hierarchy,
        tags,
        efficiency=efficiency,
        buffer=buffer,
        nesting=nesting,
        max_patch_size=max_patch_size,
    )
    if raw is None:
        return None
    return raw.to_mapping()


def _new_boxes_2d(
    hierarchy: AMRHierarchy,
    tags: Mapping[int, np.ndarray],
    *,
    efficiency: float,
    buffer: int,
    nesting: int,
    max_patch_size: int | None,
    min_patch_size: int,
    forbid: Any,
) -> dict[int, list[IndexBox]] | None:
    """The compiled full-domain 2D non-periodic ``new_boxes`` for packed tags."""
    if (
        hierarchy.ndim != 2
        or min_patch_size != 1
        or forbid is not None
        or any(hierarchy.periodic)
        or not isinstance(tags, (_PackedTags, _WordTags))
    ):
        return None
    full = getattr(hierarchy, "_full_domain_2d", None)
    if full is None:
        base = hierarchy.patches_at_level(0)
        area = sum(
            (patch.box[0][1] - patch.box[0][0]) * (patch.box[1][1] - patch.box[1][0])
            for patch in base
        )
        full = area == hierarchy.base_shape[0] * hierarchy.base_shape[1]
        hierarchy._full_domain_2d = full  # type: ignore[attr-defined]
    if not full:
        return None
    nlevels = (
        len(tags.offsets) if isinstance(tags, (_PackedTags, _WordTags)) else len(tags)
    )
    if nlevels != len(tags.shapes):
        return None
    if tags.key != (hierarchy.base_shape, hierarchy.refinement_ratio, nlevels):
        if not isinstance(tags, _PackedTags):
            return None
        offset = 0
        for level in range(nlevels):
            values = tags.get(level)
            if (
                values is None
                or values.shape
                != (int(tags.shapes[level, 0]), int(tags.shapes[level, 1]))
                or int(tags.offsets[level]) != offset
                or values.dtype != np.bool_
                or not values.flags.c_contiguous
                or values.base is not tags.buffer
            ):
                return None
            offset += values.size
    if not _ensure_packed_words(hierarchy, tags):
        return None
    return _new_boxes_2d_kernel(
        hierarchy,
        tags,
        efficiency=efficiency,
        buffer=buffer,
        nesting=nesting,
        max_patch_size=max_patch_size,
    )


def new_boxes(
    hierarchy: AMRHierarchy,
    tags: Mapping[int, np.ndarray],
    *,
    efficiency: float,
    buffer: int,
    nesting: int,
    max_patch_size: int | None,
    min_patch_size: int = 1,
    forbid: Any = None,
) -> dict[int, list[IndexBox]]:
    """The boxes of every refined level, from the combined tags of each level.

    ``min_patch_size`` is in cells of the new level, ``forbid`` as for
    `AMRHierarchy.regrid`.
    """
    periodic = hierarchy.periodic
    levels = [level for level, values in tags.items() if values.any()]
    top = max(levels) + 1 if levels else 0
    ratios = [hierarchy.level_ratio(level + 1) for level in range(max(top, 1))]
    largest = max(map(max, ratios))
    if max_patch_size is not None and max_patch_size < largest:
        raise ValueError(
            f"max_patch_size must be at least the refinement ratio {largest}"
        )
    if buffer < 0 or nesting < 0:
        raise ValueError("buffer and nesting must not be negative")
    if min_patch_size < 1:
        raise ValueError("min_patch_size must be at least 1")
    if max_patch_size is not None and min_patch_size > max_patch_size:
        raise ValueError("min_patch_size must not exceed max_patch_size")
    if not 0.0 < efficiency <= 1.0:
        raise ValueError(f"efficiency must be in (0, 1], got {efficiency}")
    fast = _new_boxes_2d(
        hierarchy,
        tags,
        efficiency=efficiency,
        buffer=buffer,
        nesting=nesting,
        max_patch_size=max_patch_size,
        min_patch_size=min_patch_size,
        forbid=forbid,
    )
    if fast is not None:
        return fast
    # each level's tags, grown by the buffer, and the cells a finer level needs
    grown: dict[int, np.ndarray] = {}
    for level in range(top - 1, -1, -1):
        domain = _domain_cells(hierarchy, level)
        level_tags = tags.get(level, np.zeros(domain.shape, dtype=bool)).copy()
        if level + 1 in grown:
            # the next level's cells, with the margin of their own nesting
            finer = _grow(grown[level + 1], nesting, periodic, outside=False)
            level_tags |= _coarsen(finer, ratios[level])
        grown[level] = _grow(level_tags, buffer, periodic, outside=False) & domain
    boxes: dict[int, list[IndexBox]] = {}
    covered = _domain_cells(hierarchy, 0)
    for level in range(top):
        domain = _domain_cells(hierarchy, level)
        # inside the level, away from its coarse-fine edges (the domain's edges are fine)
        allowed = _shrink(covered | ~domain, nesting, periodic) & covered
        # a cell of this level may be refined only if none of its fine cells is forbidden
        forbidden = _forbidden_cells(hierarchy, forbid, level + 1)
        if forbidden is not None:
            allowed &= ~_coarsen(forbidden, ratios[level])
        # the sides of a box in cells of this level, per axis where the ratios differ
        max_size = (
            None
            if max_patch_size is None
            else tuple(max_patch_size // r for r in ratios[level])
        )
        min_size = tuple(-(-min_patch_size // r) for r in ratios[level])
        coarse = cluster(grown[level], efficiency, max_size, allowed, min_size)
        boxes[level + 1] = [_refine_box(box, ratios[level]) for box in coarse]
        covered = np.zeros(hierarchy.level_shape(level + 1), dtype=bool)
        for box in boxes[level + 1]:
            covered[tuple(slice(lo, hi) for lo, hi in box)] = True
        if not boxes[level + 1]:
            del boxes[level + 1]
            break
    return boxes


def _refine(mask: np.ndarray, ratio: Sequence[int]) -> np.ndarray:
    """The fine cells of every true coarse cell: ``mask`` repeated ``ratio`` times (per axis)."""
    for axis, times in enumerate(ratio):
        mask = np.repeat(mask, times, axis=axis)
    return mask


def _blocks(mask: np.ndarray, size: Sequence[int]) -> np.ndarray:
    """Which aligned blocks of ``size`` cells (per axis) hold a true cell (a partial last block counts)."""
    padded = np.zeros(
        [-(-n // s) * s for n, s in zip(mask.shape, size, strict=True)], dtype=bool
    )
    padded[tuple(slice(0, n) for n in mask.shape)] = mask
    return _coarsen(padded, size)


def _block_cells(
    blocks: np.ndarray, size: Sequence[int], shape: tuple[int, ...]
) -> np.ndarray:
    """The cells of the true blocks, cut to ``shape``."""
    cells = _refine(blocks, size)
    return cells[tuple(slice(0, n) for n in shape)]


@method(
    equations={
        "blocks": r"B^{k}_{\mathbf m} = \prod_{d} [\, m_d b,\ (m_d + 1) b \,) \text{ (cells of level } k\text{)}, \quad \text{refined} \iff B^{k}_{\mathbf m} \text{ holds a tag of level } k - 1",
        "children": r"B^{k+1}_{\mathbf m'} \subset B^{k}_{\mathbf m} \iff \lfloor \mathbf m' / \mathbf r \rfloor = \mathbf m \quad (\prod_d r_d \text{ children})",
    },
    assumptions=(
        "each patch is one block of `block_size` cells of its level, aligned to multiples of `block_size`; the last block of a level may be shorter, and a block that crosses the edge of the domain or a forbidden cell is cut into rectangles of its allowed cells",
        "`block_size` is a multiple of every refinement ratio of the hierarchy; by default it is 16 rounded up to such a multiple",
        "a level is refined, with a margin of `nesting` cells, wherever a finer block needs it, so the blocks are properly nested (a balanced tree)",
    ),
    references=(
        "[MacNeice et al., Comput. Phys. Commun. 126, 330 (2000)](https://doi.org/10.1016/S0010-4655(99)00501-9)",
        "[Burstedde, Wilcox and Ghattas, SIAM J. Sci. Comput. 33, 1103 (2011)](https://doi.org/10.1137/100791634)",
    ),
)
def quadtree_boxes(
    hierarchy: AMRHierarchy,
    tags: Mapping[int, np.ndarray],
    *,
    block_size: int | None = None,
    buffer: int,
    nesting: int,
    min_patch_size: int = 1,
    forbid: Any = None,
) -> dict[int, list[IndexBox]]:
    """The boxes of every refined level as the blocks of a quadtree (an octree in 3D).

    Every level is cut into aligned blocks of ``block_size`` cells per axis.
    A block of level ``k + 1`` is a patch when a tag of level ``k``, grown by
    ``buffer`` cells, lies under it, or when a finer block needs it: each block
    keeps ``nesting`` cells of the level below between itself and that level's
    edge (the edge of the domain excepted), so the level below is refined
    around it too. With a refinement ratio ``r`` per axis, the ``r**d`` blocks
    of level ``k + 1`` under a block of level ``k`` are its children (four or
    eight for ratio 2): the patches are the nodes of a tree, all of one size,
    and the tree is balanced.

    A block that crosses the edge of the domain (the notch of an L), a
    forbidden cell (``forbid`` as for `AMRHierarchy.regrid`) or the margin
    the level below needs is cut into rectangles of its allowed cells, which may
    then be narrower than ``block_size``; ``min_patch_size`` widens those
    pieces as `cluster` does. ``block_size`` is in cells of the new level and
    must be a multiple of every refinement ratio of the hierarchy; the default
    is 16 rounded up to such a multiple (16 for ratios 2, 4 and 8; 18 for
    ratio 3; 20 for ratio 5).
    """
    periodic = hierarchy.periodic
    levels = [level for level, values in tags.items() if values.any()]
    top = max(levels) + 1 if levels else 0
    stored = 1
    spec = hierarchy.refinement_ratio
    if isinstance(spec, tuple) and spec and isinstance(spec[0], tuple):
        stored = len(spec)
    count = max(top, hierarchy.max_level, stored, 1)
    ratios = [hierarchy.level_ratio(level) for level in range(1, count + 1)]
    factors = sorted({r for one in ratios for r in one})
    if block_size is None:
        multiple = 1
        for factor in factors:
            multiple = math.lcm(multiple, factor)
        block_size = -(-_DEFAULT_BLOCK_SIZE // multiple) * multiple
    for ratio in factors:
        if int(block_size) != block_size or block_size < ratio or block_size % ratio:
            raise ValueError(
                f"block_size must be a multiple of the refinement ratio {ratio}, "
                f"got {block_size}"
            )
    if buffer < 0 or nesting < 0:
        raise ValueError("buffer and nesting must not be negative")
    if min_patch_size < 1:
        raise ValueError("min_patch_size must be at least 1")
    # a block of level k + 1, in cells of level k, per axis
    sizes = [tuple(int(block_size) // r for r in ratio) for ratio in ratios]
    # top down: the blocks each level needs, for its own tags and the finer blocks
    refined: dict[int, np.ndarray] = {}  # level k + 1 -> its blocks, over level k
    margin: np.ndarray | None = None  # cells of level k the finer blocks need
    for level in range(top - 1, -1, -1):
        domain = _domain_cells(hierarchy, level)
        need = _grow(
            tags.get(level, np.zeros(domain.shape, dtype=bool)),
            buffer,
            periodic,
            outside=False,
        )
        if margin is not None:
            need |= _coarsen(margin, ratios[level])
        need &= domain
        refined[level + 1] = _blocks(need, sizes[level])
        cells = _block_cells(refined[level + 1], sizes[level], domain.shape) & domain
        margin = _grow(cells, nesting, periodic, outside=False)
    # bottom up: each needed block, cut to the cells where its level may go
    boxes: dict[int, list[IndexBox]] = {}
    covered = _domain_cells(hierarchy, 0)
    for level in range(top):
        min_size = tuple(-(-min_patch_size // r) for r in ratios[level])
        domain = _domain_cells(hierarchy, level)
        allowed = _shrink(covered | ~domain, nesting, periodic) & covered
        forbidden = _forbidden_cells(hierarchy, forbid, level + 1)
        if forbidden is not None:
            allowed &= ~_coarsen(forbidden, ratios[level])
        found: list[IndexBox] = []
        for index in zip(*np.nonzero(refined[level + 1]), strict=True):
            block = tuple(
                (int(m) * size, min((int(m) + 1) * size, n))
                for m, n, size in zip(index, domain.shape, sizes[level], strict=True)
            )
            inside = allowed[tuple(slice(lo, hi) for lo, hi in block)]
            if inside.all():
                parts = [block]
            elif inside.any():
                parts = [
                    tuple(
                        (lo + a, lo + b)
                        for (lo, _), (a, b) in zip(block, part, strict=True)
                    )
                    for part in cluster(inside, 1.0, None, inside, min_size)
                ]
            else:
                continue
            found.extend(parts)
        if not found:
            break
        boxes[level + 1] = [_refine_box(box, ratios[level]) for box in sorted(found)]
        covered = np.zeros(hierarchy.level_shape(level + 1), dtype=bool)
        for box in boxes[level + 1]:
            covered[tuple(slice(lo, hi) for lo, hi in box)] = True
    return boxes


def _curve_keys(items: list[tuple], ratio: Ratio, curve: str) -> list[int]:
    """The key of every ``(level, n, box)`` on a curve: its lower corner in finest cells."""
    top = max(level for level, _, _ in items)
    ndim = len(items[0][2])
    scales = [scale_of_level(ratio, ndim, top, level) for level in range(top + 1)]
    corners = np.array(
        [
            [lo * scale for (lo, _), scale in zip(box, scales[level], strict=True)]
            for level, _, box in items
        ],
        dtype=np.uint64,
    )
    if corners.shape[1] == 1:  # 1D: the curve is the axis
        return corners.reshape(-1).tolist()
    if curve == "morton":
        return xp.algorithms.morton_encode(*corners.T).tolist()
    levels = max(1, int(corners.max()).bit_length())
    return xp.algorithms.hilbert_encode(*corners.T, levels=levels).tolist()


def _costs(
    boxes: Mapping[int, Sequence[IndexBox]],
    items: list[tuple],
    weights: Mapping[int, Sequence[float]] | None,
) -> list[float]:
    """The cost of every item: its cells, or its weight."""
    if weights is None:
        return [float(np.prod([hi - lo for lo, hi in box])) for _, _, box in items]
    for level in boxes:
        if len(weights[level]) != len(boxes[level]):
            raise ValueError(f"weights of level {level} need one value per box")
    return [float(weights[level][n]) for level, n, _ in items]


@method(
    equations={
        "morton": r"k(B) = \sum_{b} \sum_{d=0}^{D-1} \mathrm{bit}_b\big(r^{L - \ell}\, i_d\big)\, 2^{bD + d} \quad \text{(the lower corner } \mathbf i \text{ of } B \text{ on level } \ell\text{, in cells of the finest level } L\text{)}",
        "hilbert": r"k(B) = H\big(r^{L - \ell}\, \mathbf i\big), \quad H \text{ the Hilbert index (Skilling's construction): consecutive keys are neighbouring cells}",
        "ranks": r"\text{along the curve, rank } q \text{ takes boxes while } w_q + c_B/2 \le T_q, \quad T_q = \frac{1}{R - q}\Big(\sum_p w_p^{0} + \sum_B c_B - \sum_{p < q} w_p\Big)",
    },
    assumptions=(
        "the patches of all refined levels on one curve, a coarse patch before the finer ones at the same corner, so that a patch and the patches over it tend to share a rank",
        "the cost $c_B$ of a box is its cells, or its weight (`box_costs`); the load a rank already has (the base level) counts",
        "a patch stays on one rank",
    ),
    references=(
        "[Morton, IBM technical report (1966)](https://dominoweb.draco.res.ibm.com/reports/Morton1966.pdf)",
        "[Skilling, AIP Conf. Proc. 707, 381 (2004)](https://doi.org/10.1063/1.1751381)",
        "[Burstedde, Wilcox and Ghattas, SIAM J. Sci. Comput. 33, 1103 (2011)](https://doi.org/10.1137/100791634)",
    ),
)
def curve_ranks(
    boxes: Mapping[int, Sequence[IndexBox]],
    size: int,
    *,
    curve: str = "morton",
    ratio: Ratio = 2,
    load: Sequence[float] | None = None,
    weights: Mapping[int, Sequence[float]] | None = None,
) -> dict[int, list[int]]:
    """The rank of each box: the boxes of all levels along a space-filling curve, cut into ``size`` runs.

    ``boxes`` maps a level to its boxes, ``ratio`` is `AMRHierarchy.refinement_ratio`.
    Every box gets the key of its lower corner, in cells of the finest level, on the
    ``curve``: ``"morton"`` (the
    Z-order curve) or ``"hilbert"`` (without the Z's jumps, so that the run of
    a rank is more compact). Boxes close in space are close on the curve
    whatever their level, and a box comes before the finer boxes at the same
    corner. Walking the curve, a rank takes boxes until its cost, with the
    ``load`` it already has (the cells of the base level, say), reaches an equal
    share of the costs that are left for it and the ranks after it; then the next
    rank goes on. The cost of a box is its
    cells, or ``weights`` (per level, one per box, in the units of ``load``;
    see `box_costs`). Returns, per level, the ranks in the order of
    ``boxes[level]``.
    """
    if size < 1:
        raise ValueError(f"size must be at least 1, got {size}")
    if curve not in ("morton", "hilbert"):
        raise ValueError(f"curve must be 'morton' or 'hilbert', got {curve!r}")
    loads = [0.0] * size if load is None else [float(w) for w in load]
    if len(loads) != size:
        raise ValueError(f"load needs {size} values, got {len(loads)}")
    items = [
        (level, n, box) for level in sorted(boxes) for n, box in enumerate(boxes[level])
    ]
    result: dict[int, list[int]] = {level: [0] * len(boxes[level]) for level in boxes}
    if not items:
        return result
    keys = _curve_keys(items, ratio, curve)
    costs = _costs(boxes, items, weights)
    left = sum(loads) + sum(costs)
    share = left / size
    rank = 0
    for k in sorted(range(len(items)), key=lambda k: (keys[k], items[k][0])):
        while rank < size - 1 and loads[rank] + costs[k] / 2 > share:
            # shared again: what every rank missed its share by would add up on the last one
            left -= loads[rank]
            rank += 1
            share = left / (size - rank)
        level, n, _ = items[k]
        result[level][n] = rank
        loads[rank] += costs[k]
    return result


@method(
    equations={
        "greedy": r"c_{B_1} \ge c_{B_2} \ge \dots, \qquad r(B_k) = \arg\min_q w_q \text{ (the lowest such rank)}, \quad w_{r(B_k)} \mathrel{+}= c_{B_k}",
    },
    assumptions=(
        "the greedy (longest processing time first) solution of the knapsack-like partition: the largest cost at most 4/3 of the best possible",
        "no locality: neighbouring patches may land on any ranks",
    ),
    references=(
        "[Graham, SIAM J. Appl. Math. 17, 416 (1969)](https://doi.org/10.1137/0117039)",
    ),
)
def knapsack_ranks(
    boxes: Mapping[int, Sequence[IndexBox]],
    size: int,
    *,
    load: Sequence[float] | None = None,
    weights: Mapping[int, Sequence[float]] | None = None,
) -> dict[int, list[int]]:
    """The rank of each box: the largest cost first, each to the rank with the least so far.

    The greedy solution of cutting the boxes into ``size`` sets of equal cost,
    what ``placement="balanced"`` does with cells, here with the ``weights`` of
    `box_costs` and the ``load`` the ranks already have. Balances better than a
    curve, but neighbouring boxes may land on different ranks. Returns, per
    level, the ranks in the order of ``boxes[level]``.
    """
    if size < 1:
        raise ValueError(f"size must be at least 1, got {size}")
    loads = [0.0] * size if load is None else [float(w) for w in load]
    if len(loads) != size:
        raise ValueError(f"load needs {size} values, got {len(loads)}")
    items = [
        (level, n, box) for level in sorted(boxes) for n, box in enumerate(boxes[level])
    ]
    result: dict[int, list[int]] = {level: [0] * len(boxes[level]) for level in boxes}
    costs = _costs(boxes, items, weights)
    for k in sorted(
        range(len(items)), key=lambda k: (-costs[k], items[k][0], items[k][2])
    ):
        rank = min(range(size), key=lambda q: (loads[q], q))
        level, n, _ = items[k]
        result[level][n] = rank
        loads[rank] += costs[k]
    return result


def box_costs(
    hierarchy: AMRHierarchy,
    boxes: Mapping[int, Sequence[IndexBox]],
    cost: Mapping[Any, Any],
) -> tuple[dict[int, list[float]], list[float]]:
    """The cost of each new box and of each rank's base patches.

    ``cost`` is one of two things:

    - a mapping from a level to a per-cell cost of that level's shape, in units
      of one cell (``0.5 * marker_counts(...)[level]`` if a marker costs half a
      cell; a missing level costs nothing beyond its cells): a box costs its
      cells plus the cost of its leaf cells, the cells no finer box covers,
      since that is where their markers deposit and gather;
    - a mapping from a patch, ``(level, box)``, to its cost, e.g. the seconds
      measured with ``deposit(..., times=...)`` and ``interpolate(...,
      times=...)``: a box costs its own value, and a box without one the mean
      cost per cell of those that have one.

    ``hierarchy`` holds the base level (the patches of level 0 with their
    ranks). Returns the weights of ``boxes`` per level and the load of every
    rank from the base level, for `curve_ranks` and `knapsack_ranks`.
    """
    if any(isinstance(key, tuple) for key in cost):
        measured = {
            (int(level), tuple(tuple(side) for side in box)): float(value)
            for (level, box), value in cost.items()
        }
        cells = sum(float(np.prod([hi - lo for lo, hi in box])) for _, box in measured)
        per_cell = sum(measured.values()) / cells if cells else 0.0

        def measured_weight(level: int, box: IndexBox) -> float:
            found = measured.get((level, box))
            if found is not None:
                return found
            return per_cell * float(np.prod([hi - lo for lo, hi in box]))

        weights = {
            level: [measured_weight(level, box) for box in boxes[level]]
            for level in boxes
        }
        load = [0.0] * hierarchy.comm.Get_size()
        for patch in hierarchy.patches_at_level(0):
            for rank in patch.ranks:
                load[rank] += measured_weight(0, patch.box) / len(patch.ranks)
        return weights, load
    top = max(boxes, default=0)
    leaf_cost = {}
    for level in range(top + 1):
        shape = hierarchy.level_shape(level)
        values = cost.get(level)
        if values is None:
            values = np.zeros(shape)
        values = np.asarray(xp.to_numpy(values), dtype=float)
        if values.shape != shape:
            raise ValueError(
                f"cost of level {level} has the shape {values.shape}, not {shape}"
            )
        leaf = np.ones(shape, dtype=bool)
        for box in boxes.get(level + 1, ()):
            under = _coarsen_box(box, hierarchy.level_ratio(level + 1))
            leaf[tuple(slice(lo, hi) for lo, hi in under)] = False
        leaf_cost[level] = np.where(leaf, values, 0.0)

    def weight(level: int, box: IndexBox) -> float:
        where = tuple(slice(lo, hi) for lo, hi in box)
        cells = float(np.prod([hi - lo for lo, hi in box]))
        return cells + float(leaf_cost[level][where].sum())

    weights = {level: [weight(level, box) for box in boxes[level]] for level in boxes}
    load = [0.0] * hierarchy.comm.Get_size()
    for patch in hierarchy.patches_at_level(0):
        for rank in patch.ranks:
            load[rank] += weight(0, patch.box) / len(patch.ranks)
    return weights, load
