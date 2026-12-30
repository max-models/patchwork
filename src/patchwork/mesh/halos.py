"""Halo exchange between patches, and restriction from fine patches to coarse ones.

Each patch field is an mpiarray array on the patch's own ranks, with a halo of
``halo`` cells (or nodes) around it. `HaloExchange` fills that halo from
the rest of the hierarchy:

1. from the patches of the same level that the halo overlaps, across periodic
   faces too (a patch along a whole periodic axis from itself, as many times around
   as the halo is wide);
2. where no patch of the same level is there, by linear (1D) or bilinear (2D)
   interpolation of the level below, or on request (bi)quadratic: three coarse
   points per axis, so that a second difference across the coarse-fine edge
   (a Laplacian, the current of a potential) stays consistent;
3. between the ranks inside each patch, with mpiarray's own ``update_halos``.

Halo points outside the domain are left as they are: they belong to the
boundary conditions. `Restriction` goes the other way and gives the
coarse points under a finer patch the fine values: the mean of the fine cells,
or the coinciding fine node.

Both are schedules, built once (collectively) for a field and executed as often
as needed. Their geometry comes from the compiled ``mesh_schedules`` kernel (C++)
as rows of points, and they run on the field's flat array on each rank
(`patchwork.mesh.schedules`): a few gathers and scatters over all patches at once.
Between ranks every execution is one sparse exchange over the hierarchy's
communicator. Whole-domain non-periodic hierarchies with one rank per patch
(`schedules.fast_capable`; cell, node, face and edge fields, the halo only for all
levels with bilinear interpolation) take the fast path: compiled rows
(`fast_schedules`), a rank-local `_FastIndexPlan` built without collectives, and on
one rank no plan but the flat-buffer kernels (`fast_halo_apply`/`fast_halo_grouped`/
`fast_local_halo`/`fast_restrict`). There the restriction keeps its pairs of patches
(`_restriction_plan`), and after `_PLAN_AFTER` fills a shorter form of the halo schedule
replaces it (`_halo_plan`, applied by `fast_halo_planned`). Every other case, and every case without the
compiled kernels, takes the general path: rows from ``mesh_schedules`` and
`mpiarray.IndexPlan`.

A field with components keeps them next to each other at every point
(`schedules.HierarchyStorage`). Its schedule is that of a scalar field with every index
multiplied by the number of components: a weighted sum runs once per component, on the
arrays from that component on, so each gets what a scalar field would get, to the bit.
Copies and messages take all components at once, so there are as many messages as for
one scalar field.
"""

from __future__ import annotations

import itertools
from math import prod
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import mpiarray as mpa
import numpy as np
import scope_profiler as sp
from methodcard import ConvergenceProblem, method

from patchwork._profiling import PROFILE_TAGS
from patchwork.kernels.fast_halo_apply import kernel as _fast_halo_apply_kernel
from patchwork.kernels.fast_halo_grouped import kernel as _fast_halo_grouped_kernel
from patchwork.kernels.fast_halo_plan import kernel as _fast_halo_plan_kernel
from patchwork.kernels.fast_halo_planned import kernel as _fast_halo_planned_kernel
from patchwork.kernels.fast_index_pair import kernel as _fast_index_pair_kernel
from patchwork.kernels.fast_index_transfer import kernel as _fast_index_transfer_kernel
from patchwork.kernels.fast_local_halo import kernel as _fast_local_halo_kernel
from patchwork.kernels.fast_restrict import kernel as _fast_restrict_kernel
from patchwork.kernels.fast_restrict_means import kernel as _fast_restrict_means_kernel
from patchwork.kernels.fast_restrict_plan import kernel as _fast_restrict_plan_kernel
from patchwork.kernels.flat_rows import kernel as _flat_rows_kernel
from patchwork.kernels.row_sum import kernel as _row_sum_kernel
from patchwork.kernels.uniform_row_sum import kernel as _uniform_row_sum_kernel
from patchwork.mesh.hierarchy import _refine_box, staggering
from patchwork.mesh.schedules import (
    _padded,
    _patch_meta,
    component_rows,
    fast_capable,
    fast_geometry,
    field_spec,
    flat_field,
    geometry,
    placement,
    ratio_table,
    sample_count,
)

# Load and warm the compiled row-sum kernel once, with the module, not in the first halo.
try:
    _row_sum_kernel.selected()
    _warm = np.zeros(1, dtype=np.float64)
    _row_sum_kernel(
        _warm,
        np.zeros((1, 1), dtype=np.int64),
        np.ones((1, 1), dtype=np.float64),
        _warm,
    )
except Exception:  # noqa: BLE001 -- no compiled kernel: the NumPy/Python fallback runs
    pass

# Load and warm the paired gather/scatter kernel once, with the module.
try:
    _fast_index_pair_kernel.selected()
    _warm = np.zeros(1, dtype=np.float64)
    _fast_index_pair_kernel(
        _warm,
        np.zeros(1, dtype=np.int32),
        _warm,
        np.zeros(1, dtype=np.int32),
    )
except Exception:  # noqa: BLE001 -- no compiled kernel: NumPy indexing fallback
    pass

# Load and warm the structured local-halo plan and apply kernel once, with the module.
try:
    _fast_local_halo_kernel.selected()
    _fast_local_halo_kernel(
        0,
        1,
        np.zeros(1, dtype=np.float64),
        np.zeros(1, dtype=np.int64),
        np.array([0, 1, 0, 1, 0, 1], dtype=np.int64),
        1,
        np.array([-1], dtype=np.int64),
        np.zeros(1, dtype=np.int64),
        np.zeros(1, dtype=np.int64),
        np.zeros(7, dtype=np.int64),
        np.zeros(1, dtype=np.int64),
    )
except Exception:  # noqa: BLE001 -- no compiled kernel: the flat apply path runs
    pass

# Load and warm the structured mean kernel once, with the module.
try:
    _fast_restrict_means_kernel.selected()
    _fast_restrict_means_kernel(
        3,
        np.array([0], dtype=np.int64),
        np.array([0, 1, 0, 1, 0, 1], dtype=np.int64),
        np.array([[1, 1, 1], [2, 2, 2]], dtype=np.int64),
        1,
        1,
        np.array([-1], dtype=np.int64),
        np.zeros(1, dtype=np.float64),
        np.zeros(1, dtype=np.float64),
        1,
    )
except Exception:  # noqa: BLE001 -- no compiled kernel: the uniform row path runs
    pass

# Load and warm the flat-index transfer and uniform mean kernels once, with the module.
try:
    _fast_index_transfer_kernel.selected()
    _fast_index_transfer_kernel(
        0,
        np.zeros(1, dtype=np.float64),
        np.array([0], dtype=np.int32),
        np.zeros(1, dtype=np.float64),
    )
except Exception:  # noqa: BLE001 -- no compiled kernel: the NumPy path runs
    pass
try:
    _uniform_row_sum_kernel.selected()
    _uniform_row_sum_kernel(
        np.zeros(2, dtype=np.float64),
        np.array([[0]], dtype=np.int32),
        np.zeros(1, dtype=np.float64),
    )
except Exception:  # noqa: BLE001 -- no compiled kernel: the NumPy path runs
    pass

# Load and warm the compact interpolation applier once, with the module.
try:
    _fast_halo_apply_kernel.selected()
    _tiny_source = np.zeros(8, dtype=np.float64)
    _tiny_result = np.zeros(8, dtype=np.float64)
    _fast_halo_apply_kernel(
        1,
        _tiny_source,
        np.array([1], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([0.5], dtype=np.float64),
        np.array([1], dtype=np.int64),
        np.zeros(1, dtype=np.int64),
        np.ones(1, dtype=np.float64),
        1,
        np.zeros(1, dtype=np.int64),
        np.zeros(1, dtype=np.int64),
        0,
        1,
        np.zeros(1, dtype=np.float64),
        _tiny_result,
    )
except Exception:  # noqa: BLE001 -- no compiled kernel: fall back
    pass

if TYPE_CHECKING:
    from collections.abc import Sequence

    from patchwork.mesh.hierarchy import AMRHierarchy, Patch
    from patchwork.mesh.schedules import FieldLike

# Load and warm the grouped interpolation kernel once, with the module.
try:
    _fast_halo_grouped_kernel.selected()
    _fast_halo_grouped_kernel(
        3,
        np.zeros(1, dtype=np.float64),
        np.zeros(8, dtype=np.int32),
        np.array([0, 0], dtype=np.int32),
        np.zeros(1, dtype=np.int32),
        np.zeros(1, dtype=np.int32),
        np.zeros(1, dtype=np.float64),
    )
except Exception:  # noqa: BLE001 -- no compiled kernel: the row apply path runs
    pass


#: Fewest copies and rows of a halo schedule that are worth a plan (`_halo_plan`).
_PLAN_LEAST = 2048
#: Fills of a mesh before its plan is made. Making it takes as long as 5 to 15 fills, which a
#: mesh that soon changes would not get back.
_PLAN_AFTER = 20
#: Most points of a field whose places fit in the 4-byte indices of a plan.
_PLAN_POINTS = 2**31 - 1
#: Most different rows of weights in a plan.
_PLAN_WEIGHTS = 256


def _halo_plan(
    points: int,
    copy_to: np.ndarray,
    copy_from: np.ndarray,
    target: np.ndarray,
    slots: np.ndarray,
    weights: np.ndarray,
    columns: int,
) -> tuple | None:
    """The arguments of ``fast_halo_planned`` before the fields, or None without a plan.

    ``points`` is the size of the larger field. There is no plan for more than
    `_PLAN_POINTS`, for more than `_PLAN_WEIGHTS` different rows of weights, or where a
    copy reads a point that another one writes.
    """
    if points > _PLAN_POINTS:
        return None
    copies, rows = copy_to.size, target.size
    rectangles, stencils, offsets, targets, kinds = (
        np.empty(size, dtype=np.int32)
        for size in (7 * copies, rows * columns, rows + 1, rows, rows)
    )
    table = np.empty(_PLAN_WEIGHTS * columns, dtype=np.float64)
    counts = np.zeros(3, dtype=np.int64)
    _fast_halo_plan_kernel(
        points,
        copy_to,
        copy_from,
        target,
        slots,
        weights,
        columns,
        rectangles,
        stencils,
        offsets,
        targets,
        kinds,
        table,
        counts,
    )
    found, groups, known = (int(count) for count in counts)
    if found < 0 or groups < 0:
        return None
    # copies of the parts in use: the plan is kept as long as the mesh
    return (
        rectangles[: 7 * found].copy(),
        stencils[: groups * columns].copy(),
        offsets[: groups + 1].copy(),
        targets,
        kinds,
        table[: known * columns].copy(),
        columns,
    )


# Load and warm the kernels of the halo plan once, with the module.
try:
    _fast_halo_plan_kernel.selected()
    _fast_halo_planned_kernel.selected()
    _halo_arguments = _halo_plan(
        4,
        np.array([1], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([3], dtype=np.int64),
        np.array([0, 2], dtype=np.int64),
        np.array([0.5, 0.5], dtype=np.float64),
        2,
    )
    if _halo_arguments is not None:
        _fast_halo_planned_kernel(*_halo_arguments, np.zeros(4), np.zeros(4))
except Exception:  # noqa: BLE001 -- no compiled kernel: the schedule is applied as it is
    pass


def _restriction_plan(
    ndim: int,
    levels: np.ndarray,
    boxes: np.ndarray,
    ratios: np.ndarray,
    base_shape: np.ndarray,
    nodal: np.ndarray,
    width: int,
    offsets: np.ndarray,
) -> tuple:
    """The arguments of ``fast_restrict`` before the field: the patch pairs of the mesh."""
    counts = np.zeros(3, dtype=np.int64)
    top = int(levels.max(initial=0))
    scale = int(np.prod(ratios[1 : top + 1, 0])) if top > 0 else 1
    # mostly enough: every fine patch over one coarse patch per corner
    size = (levels.size << ndim, top, top * (int(base_shape[0]) * scale + 2))
    while True:
        pairs, groups, slabs = (
            np.empty(max(entries * count, 1), dtype=np.int64)
            for entries, count in zip((10, 6, 1), size, strict=True)
        )
        _fast_restrict_plan_kernel(
            ndim,
            levels,
            boxes,
            ratios,
            base_shape,
            nodal,
            width,
            offsets,
            pairs,
            groups,
            slabs,
            counts,
        )
        found = tuple(int(count) for count in counts)
        if all(a <= b for a, b in zip(found, size, strict=True)):
            break
        size = found
    # copies of the parts in use: the plan is kept as long as the mesh
    return (
        ndim,
        ratios,
        nodal,
        pairs[: max(10 * found[0], 1)].copy(),
        groups[: 6 * found[1]].copy(),
        slabs[: max(found[2], 1)].copy(),
    )


# Load and warm the direct restriction kernels once, with the module.
try:
    _fast_restrict_kernel.selected()
    _fast_restrict_plan_kernel.selected()
    _fast_restrict_kernel(
        *_restriction_plan(
            1,
            np.array([0, 1], dtype=np.int64),
            np.array([0, 2, 0, 1, 0, 1, 0, 4, 0, 1, 0, 1], dtype=np.int64),
            np.array([[1, 1, 1], [2, 2, 2]], dtype=np.int64),
            np.array([2, 1, 1], dtype=np.int64),
            np.zeros(3, dtype=np.int64),
            1,
            np.array([0, 8], dtype=np.int64),
        ),
        np.zeros(16, dtype=np.float64),
        0,
        1,
    )
except Exception:  # noqa: BLE001 -- no compiled kernel: fall back
    pass

# A pre-faulted workspace for uniform restriction weights, so building the
# first restriction schedule does not fault pages of its weight array.
_WEIGHT_POOL: np.ndarray | None = None
try:
    _WEIGHT_POOL = np.empty(200_000, dtype=np.float64)
    _WEIGHT_POOL.fill(1.0)
    _WEIGHT_POOL.fill(0.0)
except Exception:  # noqa: BLE001
    _WEIGHT_POOL = None


def _uniform_weights(shape: tuple[int, ...], value: float) -> np.ndarray:
    global _WEIGHT_POOL
    count = prod(shape)
    if _WEIGHT_POOL is not None and count <= _WEIGHT_POOL.size:
        result = _WEIGHT_POOL[:count].reshape(shape)
        _WEIGHT_POOL = None
        result.fill(value)
        return result
    return np.full(shape, value)


#: Largest per-partner element count sent in one collective call; larger
#: plans are split into several ``Alltoallv`` chunks.
_MESSAGE_CHUNK_ELEMENTS = 1 << 22

_NO_INDEX = np.zeros(1, dtype=np.int64)
_NO_FLOAT = np.zeros(1, dtype=np.float64)
_NO_SCRATCH = np.zeros(1, dtype=np.float64)
_HALO_SCRATCH_POOL: np.ndarray | None = None
try:
    _HALO_SCRATCH_POOL = np.empty(300_000, dtype=np.float64)
    _HALO_SCRATCH_POOL.fill(1.0)
    _HALO_SCRATCH_POOL.fill(0.0)
except Exception:  # noqa: BLE001
    _HALO_SCRATCH_POOL = None
_HALO_SCRATCH_POS = 0


def _halo_scratch(count: int) -> np.ndarray:
    global _HALO_SCRATCH_POS
    if (
        _HALO_SCRATCH_POOL is not None
        and _HALO_SCRATCH_POS + count <= _HALO_SCRATCH_POOL.size
    ):
        result = _HALO_SCRATCH_POOL[_HALO_SCRATCH_POS : _HALO_SCRATCH_POS + count]
        _HALO_SCRATCH_POS += count
        return result
    return np.empty(count, dtype=np.float64)


Box = tuple[tuple[int, int], ...]


def _overlap(a: Box, b: Box) -> Box | None:
    box = tuple(
        (max(a0, b0), min(a1, b1)) for (a0, a1), (b0, b1) in zip(a, b, strict=True)
    )
    return box if all(start < end for start, end in box) else None


def _shift(box: Box, by: tuple[int, ...]) -> Box:
    return tuple((start + d, end + d) for (start, end), d in zip(box, by, strict=True))


def _frame(own: Box, width: int) -> list[Box]:
    """The halo around ``own``: two boxes per axis, two in 1D and four in 2D.

    The two boxes of an axis span the halo along the axes before it and only
    ``own`` along the axes after it, so the corners are in those of the last.
    """
    boxes = []
    for axis, (lo, hi) in enumerate(own):
        for part in ((lo - width, lo), (hi, hi + width)):
            boxes.append(
                tuple(
                    part
                    if other == axis
                    else (o0 - width, o1 + width)
                    if other < axis
                    else (o0, o1)
                    for other, (o0, o1) in enumerate(own)
                )
            )
    return boxes


def _quadratic_problem() -> ConvergenceProblem:
    """A smooth node field interpolated quadratically into the halo of a level-1 patch."""
    from patchwork.mesh.hierarchy import AMRHierarchy

    def function(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.sin(np.pi * x) * np.cos(1.3 * y)

    def error(spacing: float) -> float:
        n = round(1.0 / spacing)
        mesh = AMRHierarchy(base_shape=(n, n))
        fine = mesh.add_patch(level=1, box=((n // 2, 3 * n // 2),) * 2)
        mesh.allocate_field("u", halo=1, centering="node")
        exact = {}
        for patch in mesh.patches:
            (i0, i1), (j0, j1) = patch.box
            dx, dy = mesh.spacing(patch.level)
            i, j = np.meshgrid(
                np.arange(i0 - 1, i1 + 2), np.arange(j0 - 1, j1 + 2), indexing="ij"
            )
            exact[patch.level] = function(i * dx, j * dy)
            storage = patch.field("u").local_with_halos
            storage[...] = 0.0
            storage[1:-1, 1:-1] = exact[patch.level][1:-1, 1:-1]
        mesh.exchange_halos("u", interpolation="quadratic")
        halo = np.ones(exact[1].shape, dtype=bool)
        halo[1:-1, 1:-1] = False
        values = np.asarray(fine.field("u").local_with_halos)
        return float(np.abs(values - exact[1])[halo].max())

    return ConvergenceProblem(error, steps=[1 / 16, 1 / 32, 1 / 64])


@method(
    equations={
        "weights": r"w_0 = \tfrac12 (t - 1)(t - 2), \quad w_1 = -t\,(t - 2), \quad w_2 = \tfrac12 t\,(t - 1), \qquad t = X - X_0",
        "stencil": r"X_0 = \mathrm{round}(X) - 1 \ \text{(half way: } \lfloor X \rfloor - 1\text{)}, \quad 0 \le X_0 \le n - 3 \text{ at a wall}",
        "tensor": r"u_f = \sum_{k \in \{0,1,2\}^d} \Big(\prod_a w_{k_a}(t_a)\Big)\, u_{X_0 + k}",
    },
    order=3,
    assumptions=(
        "a fine point that coincides with a coarse one along an axis takes it unchanged along that axis",
        "where a coarse point of the stencil is on no patch, the point falls back to the (renormalised) bilinear weights",
        "the order is that of the interpolated halo values of a smooth field, maximum norm; a second difference across the halo is first order",
    ),
    problem=_quadratic_problem,
)
def _lagrange(t: np.ndarray) -> np.ndarray:
    """The quadratic Lagrange weights of points 0, 1, 2 at ``t``, one row per point."""
    return np.stack(
        [0.5 * (t - 1.0) * (t - 2.0), -t * (t - 2.0), 0.5 * t * (t - 1.0)], axis=-1
    )


class _Points:
    """The points a field of one centering has on a hierarchy, level by level.

    ``nodal`` says, per axis, whether the points are nodes along it (else cell
    centres): `patchwork.mesh.hierarchy.staggering`; a bool for all axes.
    """

    def __init__(self, hierarchy: AMRHierarchy, nodal: bool | Sequence[bool]) -> None:
        self.hierarchy = hierarchy
        if isinstance(nodal, bool):
            nodal = (nodal,) * hierarchy.ndim
        self.nodal = tuple(bool(on) for on in nodal)
        self.periodic = hierarchy.periodic
        self._domains: dict[int, np.ndarray] = {}
        self._wholes: dict[int, bool] = {}

    def own(self, patch: Patch) -> Box:
        """The patch's points as a half-open box of level indices."""
        return tuple(
            (lo, hi + on) for (lo, hi), on in zip(patch.box, self.nodal, strict=True)
        )

    def shifts(self, level: int) -> list[tuple[int, ...]]:
        """The periodic images to look in: shifts by a period on periodic axes."""
        cells = self.hierarchy.level_shape(level)
        options = [
            (-n, 0, n) if periodic else (0,)
            for n, periodic in zip(cells, self.periodic, strict=True)
        ]
        return list(itertools.product(*options))

    def _domain(self, level: int) -> np.ndarray:
        """Which cells of a level are in the domain."""
        if level not in self._domains:
            scale = self.hierarchy.level_scale(level)
            cells = np.zeros(self.hierarchy.level_shape(level), dtype=bool)
            for patch in self.hierarchy.patches_at_level(0):
                box = _refine_box(patch.box, scale)
                cells[tuple(slice(lo, hi) for lo, hi in box)] = True
            self._domains[level] = cells
        return self._domains[level]

    def _whole(self, level: int) -> bool:
        """Whether the domain fills the box of the level (no notch)."""
        if level not in self._wholes:
            self._wholes[level] = bool(self._domain(level).all())
        return self._wholes[level]

    def in_domain(self, level: int, *index: np.ndarray) -> np.ndarray:
        """Whether points (level indices, possibly beyond the domain) are in it.

        ``index`` holds one array per axis. A cell is if it is a cell of the
        domain; a node if one of the cells around it is (along each axis on
        which the points are nodes).
        """
        cells = self._domain(level)
        shape = cells.shape
        if self._whole(level):  # the domain fills its box: a bounds check
            inside = np.ones(index[0].shape, dtype=bool)
            for axis, values in enumerate(index):
                if not self.periodic[axis]:
                    top = shape[axis] + self.nodal[axis]
                    inside &= (values >= 0) & (values < top)
            return inside
        offsets = itertools.product(*(((0, -1) if on else (0,)) for on in self.nodal))
        inside = np.zeros(index[0].shape, dtype=bool)
        for offset in offsets:
            where, valid = [], np.ones(index[0].shape, dtype=bool)
            for axis, values in enumerate(index):
                values = values + offset[axis]
                if self.periodic[axis]:
                    values = values % shape[axis]
                else:
                    valid &= (values >= 0) & (values < shape[axis])
                    values = np.clip(values, 0, shape[axis] - 1)
                where.append(values)
            inside |= valid & cells[tuple(where)]
        return inside

    def stencil(
        self, fine: np.ndarray, axis: int, level: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """The two coarse points around fine points along one axis, and their weights.

        ``level`` is the coarse level. Returns the lower coarse index and the
        weight of the upper one. Next to a wall of a non-periodic axis, where
        one of the two would lie beyond it, the two points inside are taken and
        the value is extrapolated linearly (a weight outside [0, 1]).
        """
        ratio = self.hierarchy.level_ratio(level + 1)[axis]
        if self.nodal[axis]:
            position = fine / ratio
        else:
            position = (fine + 0.5) / ratio - 0.5
        lower = np.floor(position).astype(np.int64)
        count = self.hierarchy.level_shape(level)[axis] + self.nodal[axis]
        if not self.periodic[axis] and count >= 2:
            lower = np.clip(lower, 0, count - 2)
        return lower, position - lower


def _weighted_sum(values: Any, weights: Any) -> Any:
    """The sum along the last axis of ``values * weights``, fast for a few columns.

    In NumPy a matrix product with a vector of ones beats
    ``(values * weights).sum(axis=1)`` by 3-5x for the four (2D) to eight (3D) stencil
    columns. In CuPy the sum is the fast one: one reduction, against a product that takes
    4-6x its time from 3e4 rows on.
    """
    if xp.is_gpu(values):
        return (values * weights).sum(axis=1)
    return (values * weights) @ np.ones(values.shape[1], dtype=weights.dtype)


def _weighted_rows(source: Any, samples: Any, weights: Any) -> Any:
    """The weighted sum of ``source[samples]``, one row per target.

    On the host the C++/Pyccel ``row_sum`` kernel reads the sampled values directly,
    without the intermediate ``source[samples]`` copy; on the device, or when it is
    unavailable, the gathered matmul stands in.
    """
    if (
        source.dtype == np.float64
        and weights.dtype == np.float64
        and not xp.is_gpu(source)
        and not xp.is_gpu(samples)
        and not xp.is_gpu(weights)
    ):
        try:
            result = np.empty(samples.shape[0], dtype=np.float64)
            if samples.shape[0]:
                _row_sum_kernel(source, samples, weights, result)
            return result
        except Exception:  # noqa: BLE001 -- no compiled kernel: fall back
            pass
    return _weighted_sum(source[samples], weights)


def _expanded_rows(
    base: np.ndarray, fractions: np.ndarray, strides: Any
) -> tuple[np.ndarray, np.ndarray]:
    """The stencil and weights of (bi-, tri-)linear rows given by a corner and fractions.

    The corners are in C order: the last axis runs fastest.
    """
    ndim = int(fractions.shape[1])
    stencil = np.repeat(np.asarray(base, dtype=np.intp)[:, None], 1 << ndim, axis=1)
    weights = np.ones((fractions.shape[0], 1 << ndim), dtype=np.float64)
    for corner in range(1 << ndim):
        for axis in range(ndim):
            if (corner >> (ndim - 1 - axis)) & 1:
                stencil[:, corner] += int(strides[axis])
                weights[:, corner] *= fractions[:, axis]
            else:
                weights[:, corner] *= 1.0 - fractions[:, axis]
    return stencil, weights


def _uniform_rows(source: Any, samples: Any, weights: Any) -> Any:
    """The mean of each row of ``source[samples]``; ``weights`` holds the equal weights."""
    if source.dtype == np.float64 and not xp.is_gpu(source) and not xp.is_gpu(samples):
        try:
            result = np.empty(samples.shape[0], dtype=np.float64)
            if samples.shape[0]:
                if samples.dtype != np.int32:
                    samples = samples.astype(np.int32)
                _uniform_row_sum_kernel(source, samples, result)
            return result
        except Exception:  # noqa: BLE001 -- no compiled kernel: fall back
            pass
    if not xp.is_gpu(samples):
        samples = samples.astype(np.intp)  # the ``row_sum`` kernel's type
    return _weighted_rows(source, samples, weights)


def _uniform_rows_into(target: Any, source: Any, samples: Any) -> bool:
    """Write the uniform row means directly into ``target``; False if not possible."""
    if (
        isinstance(target, np.ndarray)
        and target.dtype == np.float64
        and target.flags.c_contiguous
        and source.dtype == np.float64
        and samples.dtype == np.int32
        and samples.flags.c_contiguous
        and target.shape == (samples.shape[0],)
        and not xp.is_gpu(source)
        and not xp.is_gpu(samples)
    ):
        try:
            if samples.shape[0]:
                _uniform_row_sum_kernel(source, samples, target)
            return True
        except Exception:  # noqa: BLE001 -- no compiled kernel: fall back
            pass
    return False


def _last_writes(*targets: np.ndarray) -> list[Any]:
    """Which entries of ``targets`` write a point last, one selection per array.

    The arrays are written one after the other, each in its order. Several patches
    copy into a node they share: on the host the last copy counts, and on the device,
    where the order is open, it must be the only one.
    """
    every = np.concatenate(targets)
    number = np.arange(every.size)
    writer = np.empty(int(every.max(initial=-1)) + 1, dtype=np.int64)
    writer[every] = number  # NumPy keeps the last value of a repeated index
    keep = writer[every] == number
    if keep.all():
        return [slice(None)] * len(targets)
    return np.split(keep, np.cumsum([target.size for target in targets])[:-1])


class _DeviceRows:
    """Copies and weighted rows of a flat field on the device, in one kernel launch.

    The launch is bound to the field's flat array once and again when that array is
    another one (after `AMRHierarchy.add_patch`, a regrid, swapped time levels). One
    launch is kept per pair of field and source: the fields of one geometry share a
    schedule. An unregistered field (`schedules.HierarchyStorage`) is bound at every launch.
    `make` gives None where the kernel does not apply.
    """

    def __init__(self, tables: tuple[np.ndarray, ...], components: int) -> None:
        self._tables = tuple(xp.asarray(table) for table in tables)
        self._components = components
        self._points = int(tables[1].size + tables[2].size)
        self._launches: dict[tuple[str, str], tuple[Any, Any, Any]] = {}

    @classmethod
    def make(
        cls,
        copy_from: np.ndarray,
        copy_to: np.ndarray,
        target: np.ndarray,
        samples: np.ndarray,
        weights: np.ndarray,
        *dtypes: Any,
        components: int = 1,
    ) -> _DeviceRows | None:
        """The rows on the device; None on the host and where the kernel cannot run.

        ``dtypes`` are those of the fields: the kernel takes float64 only, and point
        numbers below 2^31. ``weights`` has one row per target or one for all. The indices
        are those of points, each of ``components`` values.
        """
        if xp.get_backend() == "numpy" or any(
            np.dtype(dtype) != np.float64 for dtype in dtypes
        ):
            return None
        copied, summed = _last_writes(copy_to, target)
        copy_from, copy_to = copy_from[copied], copy_to[copied]
        target, samples = target[summed], samples[summed]
        if weights.shape[0] != 1:
            weights = weights[summed]
        written = np.concatenate([copy_to, target])
        read = np.concatenate([copy_from, samples.reshape(-1)])
        largest = max(int(written.max(initial=0)), int(read.max(initial=0)))
        if largest > np.iinfo(np.int32).max:
            return None
        marked = np.zeros(largest + 1, dtype=bool)
        marked[written] = True
        if marked[read].any():
            return None  # the threads would race
        indices = (copy_from, copy_to, target, samples)
        return cls(
            (
                *(np.ascontiguousarray(index, dtype=np.int32) for index in indices),
                np.ascontiguousarray(weights, dtype=np.float64),
            ),
            components,
        )

    def _bind(self, data: Any, source: Any) -> Any:
        kernel: Any = _flat_rows_kernel.cuda_kernel
        return kernel.bind(
            data,
            source,
            *self._tables,
            self._components,
            n_threads=self._points * self._components,
        )

    def launch(
        self, data: Any, source: Any, names: tuple[str | None, str | None]
    ) -> None:
        """Write into ``data``, reading ``source``: the flat arrays of the fields ``names``."""
        if not self._points:
            return
        name, below = names
        if name is None or below is None:  # kept by nobody, so not here either
            self._bind(data, source).launch()
            return
        bound = self._launches.get((name, below))
        if bound is None or bound[0] is not data or bound[1] is not source:
            bound = (data, source, self._bind(data, source))
            self._launches[name, below] = bound
        bound[2].launch()


_NO_COPIES = np.zeros(0, dtype=np.int64)

INTERPOLATIONS = ("bilinear", "quadratic")


def _halo_problem() -> ConvergenceProblem:
    """A smooth cell field interpolated into the halo of a level-1 patch, maximum norm."""
    from patchwork.mesh.hierarchy import AMRHierarchy

    def function(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.sin(np.pi * x) * np.cos(1.3 * y)

    def error(spacing: float) -> float:
        n = round(1.0 / spacing)
        mesh = AMRHierarchy(base_shape=(n, n))
        fine = mesh.add_patch(level=1, box=((n // 2, 3 * n // 2),) * 2)
        mesh.allocate_field("u", halo=1)
        exact = {}
        for patch in mesh.patches:
            (i0, i1), (j0, j1) = patch.box
            dx, dy = mesh.spacing(patch.level)
            i, j = np.meshgrid(
                np.arange(i0 - 1, i1 + 1), np.arange(j0 - 1, j1 + 1), indexing="ij"
            )
            exact[patch.level] = function((i + 0.5) * dx, (j + 0.5) * dy)
            storage = patch.field("u").local_with_halos
            storage[...] = 0.0
            storage[1:-1, 1:-1] = exact[patch.level][1:-1, 1:-1]
        mesh.exchange_halos("u")
        halo = np.ones(exact[1].shape, dtype=bool)
        halo[1:-1, 1:-1] = False
        values = np.asarray(fine.field("u").local_with_halos)
        return float(np.abs(values - exact[1])[halo].max())

    return ConvergenceProblem(error, steps=[1 / 16, 1 / 32, 1 / 64])


def _index_plan(
    source_rank: Any,
    source_array: Any,
    source_index: Any,
    target_rank: Any,
    target_array: Any,
    target_index: Any,
    *,
    comm: Any,
    components: int,
) -> mpa.IndexPlan:
    """The `mpiarray.IndexPlan` of rows of points with ``components`` values each."""
    source_index, target_index, *others = component_rows(
        components,
        (source_index, target_index),
        (source_rank, source_array, target_rank, target_array),
    )
    source_rank, source_array, target_rank, target_array = others
    return mpa.IndexPlan(
        source_rank,
        source_array,
        source_index,
        target_rank,
        target_array,
        target_index,
        comm=comm,
    )


@method(
    equations={
        "same_level": r"u_\mathrm{halo} = u \text{ of a patch of the same level (periodic images included)}",
        "position": r"X = \frac{i_f + \frac12}{r_a} - \frac12 \ \text{(cells)}, \qquad X = \frac{i_f}{r_a} \ \text{(nodes)}, \quad r_a \text{ the ratio along axis } a",
        "bilinear": r"u_f = \sum_{c \in \{0,1\}^d} \frac{w_c\, u_c}{\sum_{c\ \text{available}} w_c}, \qquad w_c = \prod_a \big(c_a \lambda_a + (1 - c_a)(1 - \lambda_a)\big), \quad \lambda = X - \lfloor X \rfloor",
    },
    order=2,
    assumptions=(
        "coarse points on no patch are dropped and the weights renormalised; next to a non-periodic wall the stencil is clipped to the two inside points (linear extrapolation)",
        "halo points outside the domain are left to the boundary conditions",
        "then mpiarray's `update_halos` within a patch; one `Alltoallv` per execution",
        "the order is that of the interpolated halo values of a smooth field, maximum norm",
    ),
    problem=_halo_problem,
)
class _FastIndexPlan:
    """A rank-local index transport plan built without MPI collectives.

    The fast schedule rows are identical on every rank and in the same order,
    so the send and receive sides already agree and no consistency collective
    is needed at build time. Execution is one ``Alltoallv``, like
    ``mpiarray.IndexPlan``, but the plan is only the rows this rank reads or
    writes. The rows are those of points: with ``components`` each stands for that
    many values, which travel in the same message.
    """

    @staticmethod
    def _parts(
        order: np.ndarray, arrays: np.ndarray, indices: np.ndarray
    ) -> list[tuple[int, int, int, Any]]:
        """The contiguous runs of one source or target array in partner order."""
        if order.size == 0:
            return []
        sorted_arrays = arrays[order]
        sorted_indices = indices[order].astype(np.int64)
        if sorted_indices.size and (
            int(sorted_indices.min()) < 0 or int(sorted_indices.max()) > 2**31 - 1
        ):
            kept = sorted_indices
        else:
            kept = sorted_indices.astype(np.int32)
        changes = np.flatnonzero(sorted_arrays[1:] != sorted_arrays[:-1]) + 1
        starts = np.concatenate(([0], changes))
        ends = np.concatenate((changes, [order.size]))
        return [
            (
                int(sorted_arrays[start]),
                int(start),
                int(end),
                xp.asarray(kept[start:end]),
            )
            for start, end in zip(starts, ends, strict=True)
        ]

    @classmethod
    def _side(
        cls,
        partner: np.ndarray,
        arrays: np.ndarray,
        indices: np.ndarray,
        size: int,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, Any]]]:
        counts = np.bincount(partner, minlength=size).astype(np.int64)
        offsets = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
        if partner.size == 0:
            return counts, offsets, []
        order = np.argsort(partner, kind="stable")
        return counts, offsets, cls._parts(order, arrays, indices)

    @classmethod
    def _pairs(
        cls,
        source_array: np.ndarray,
        source_index: np.ndarray,
        target_array: np.ndarray,
        target_index: np.ndarray,
    ) -> list[tuple[int, int, Any, Any]]:
        if source_array.size == 0:
            return []
        width = int(target_array.max()) + 1
        key = source_array * width + target_array
        order = np.argsort(key, kind="stable")
        _, starts = np.unique(key[order], return_index=True)
        pairs = []
        for chosen in np.split(order, starts[1:]):
            pairs.append(
                (
                    int(source_array[chosen[0]]),
                    int(target_array[chosen[0]]),
                    xp.asarray(source_index[chosen].astype(np.intp)),
                    xp.asarray(target_index[chosen].astype(np.intp)),
                )
            )
        return pairs

    def __init__(
        self,
        source_rank: Any,
        source_array: Any,
        source_index: Any,
        target_rank: Any,
        target_array: Any,
        target_index: Any,
        *,
        comm: Any,
        gather_root: int | None = None,
        message_bound: int = 0,
        components: int = 1,
    ) -> None:
        self._comm = comm
        self._components = components
        self._size = comm.Get_size()
        self._me = comm.Get_rank()
        self._message_bound = max(0, int(message_bound)) * components
        self._gather_root: int | None = None
        self._gather_counts: Any = None
        self._gather_offsets: Any = None
        me = self._me
        sr, sa, si, tr, ta, ti = (
            np.asarray(column).astype(np.int64, copy=False).reshape(-1)
            for column in (
                source_rank,
                source_array,
                source_index,
                target_rank,
                target_array,
                target_index,
            )
        )
        si, ti, sr, sa, tr, ta = component_rows(components, (si, ti), (sr, sa, tr, ta))
        local = (sr == me) & (tr == me)
        self._local = self._pairs(sa[local], si[local], ta[local], ti[local])
        send = (sr == me) & (tr != me)
        self._send_counts, self._send_offsets, self._send_parts = self._side(
            tr[send], sa[send], si[send], self._size
        )
        self._send_size = int(self._send_counts.sum())
        receive = (tr == me) & (sr != me)
        self._receive_counts, self._receive_offsets, self._receive_parts = self._side(
            sr[receive], ta[receive], ti[receive], self._size
        )
        self._receive_size = int(self._receive_counts.sum())
        if (
            gather_root is not None
            and self._size > 1
            and max(self._receive_size, self._send_size) <= 2**31 - 1
        ):
            self._gather_root = int(gather_root)
            self._gather_counts = self._receive_counts.astype(np.int32)
            self._gather_offsets = self._receive_offsets.astype(np.int32)
        self._send_buffer: Any = None
        self._receive_buffer: Any = None
        self._transfer_kernel: Any = None
        self._send_mpi = (self._send_counts, self._send_offsets)
        self._receive_mpi = (self._receive_counts, self._receive_offsets)
        self._traffic = {
            "calls": 0,
            "collectives": 0,
            "sent_bytes": 0,
            "received_bytes": 0,
            "sent_messages": 0,
            "received_messages": 0,
        }
        self._cache_key: Any = None
        self._cache_value: Any = None
        self._parts_int32 = all(
            getattr(index, "dtype", None) == np.int32
            for _, _, _, index in (*self._send_parts, *self._receive_parts)
        )
        self._send_direct: tuple[int, int, int] | None = None
        self._send_run_parts: list[tuple[int, int, int, Any, int]] | None = None
        self._receive_run_parts: list[tuple[int, int, int, Any, int]] | None = None
        self._runs_failed = False
        if len(self._send_parts) == 1:
            number, start, end, index = self._send_parts[0]
            if (
                isinstance(index, np.ndarray)  # sent without packing on the host only
                and start == 0
                and end == self._send_size
                and index.dtype == np.int32
                and index.size == self._send_size
                and np.array_equal(index, np.arange(self._send_size, dtype=index.dtype))
            ):
                self._send_direct = (int(number), int(start), int(end))

    @staticmethod
    def _runs(indices: Any) -> Any:
        """Compress consecutive index runs into int32 ``(start, length)`` pairs."""
        index = np.asarray(indices, dtype=np.int32).reshape(-1)
        if index.size == 0:
            return index
        if index.size == 1:
            return np.array([index[0], 1], dtype=np.int32)
        changes = np.flatnonzero(index[1:] != index[:-1] + 1) + 1
        starts = np.concatenate((np.zeros(1, dtype=np.intp), changes))
        lengths = np.diff(np.concatenate((starts, [index.size]))).astype(np.int32)
        runs = np.empty(starts.size * 2, dtype=np.int32)
        runs[0::2] = index[starts]
        runs[1::2] = lengths
        return runs

    @classmethod
    def _run_or_index(cls, index: Any, mode: int, flat_mode: int) -> tuple[Any, int]:
        """The run descriptor when it is smaller than the flat index list."""
        runs = cls._runs(index)
        if runs.size < index.size:
            return runs, mode
        flat = np.ascontiguousarray(index, dtype=np.int32).reshape(-1)
        return flat, flat_mode

    def _build_run_parts(self) -> bool:
        """Precompute compact transfer descriptors once per plan."""
        try:
            self._send_run_parts = [
                (number, start, end, *self._run_or_index(index, 2, 0))
                for number, start, end, index in self._send_parts
            ]
            self._receive_run_parts = [
                (number, start, end, *self._run_or_index(index, 3, 1))
                for number, start, end, index in self._receive_parts
            ]
        except Exception:  # noqa: BLE001 -- keep the element-wise transfer
            self._send_run_parts = None
            self._receive_run_parts = None
            self._runs_failed = True
            return False
        return True

    @staticmethod
    def _flat(array: Any, kind: str, number: int) -> Any:
        if not array.flags.c_contiguous:
            raise ValueError(f"{kind} array {number} is not C-contiguous")
        return array.reshape(-1)

    def _chunks(self) -> int:
        """How many collectives the largest partner count is split into."""
        largest = self._message_bound
        if largest <= 0:
            if self._send_counts.size:
                largest = max(largest, int(np.max(self._send_counts)))
            if self._receive_counts.size:
                largest = max(largest, int(np.max(self._receive_counts)))
        step = max(1, int(_MESSAGE_CHUNK_ELEMENTS)) * self._components
        return max(1, (largest + step - 1) // step)

    def _chunked_alltoallv(
        self,
        send: np.ndarray,
        receive: np.ndarray,
        chunks: int,
        overlap: Any,
    ) -> tuple[int, int, int]:
        """Run ``Alltoallv`` in chunks of at most ``_MESSAGE_CHUNK_ELEMENTS`` per partner."""
        step = max(1, int(_MESSAGE_CHUNK_ELEMENTS)) * self._components
        calls = 0
        sent_messages = 0
        received_messages = 0
        for index in range(chunks):
            start = index * step
            send_counts = np.clip(self._send_counts - start, 0, step)
            receive_counts = np.clip(self._receive_counts - start, 0, step)
            send_offsets = np.where(
                self._send_counts > start, self._send_offsets + start, 0
            )
            receive_offsets = np.where(
                self._receive_counts > start, self._receive_offsets + start, 0
            )
            send_spec = (send, (send_counts, send_offsets))
            receive_spec = (receive, (receive_counts, receive_offsets))
            sent_messages += int(np.count_nonzero(send_counts))
            received_messages += int(np.count_nonzero(receive_counts))
            if index == 0 and overlap is not None:
                request = self._comm.Ialltoallv(send_spec, receive_spec)
                overlap()
                request.Wait()
            else:
                self._comm.Alltoallv(send_spec, receive_spec)
            calls += 1
        return calls, sent_messages, received_messages

    def forget(self) -> None:
        """Drop the arrays kept from the last `execute`."""
        self._cache_key = self._cache_value = None

    def execute(
        self,
        sources: Sequence[Any],
        targets: Sequence[Any],
        *,
        overlap: Any = None,
    ) -> None:
        """Move the elements from ``sources`` into ``targets``.

        ``overlap``, if given, runs after a nonblocking ``Alltoallv`` starts
        and before it is waited on.
        """
        key = tuple(map(id, (*sources, *targets)))
        cached = self._cache_value
        if self._cache_key == key and cached is not None:
            flat_sources, flat_targets, transfer = cached
        else:
            flat_sources = [
                self._flat(array, "source", number)
                for number, array in enumerate(sources)
            ]
            flat_targets = [
                self._flat(array, "target", number)
                for number, array in enumerate(targets)
            ]
            if self._size > 1 and self._transfer_kernel is None:
                self._transfer_kernel = False
                try:
                    if _fast_index_transfer_kernel.selected() == "cpp":
                        self._transfer_kernel = _fast_index_transfer_kernel.resolve()
                except Exception:  # noqa: BLE001 -- NumPy indexing fallback
                    self._transfer_kernel = False
            transfer: Any = False
            if (
                self._size > 1
                and self._transfer_kernel
                and self._parts_int32
                and all(
                    isinstance(array, np.ndarray) and array.dtype == np.float64
                    for array in (*flat_sources, *flat_targets)
                )
            ):
                transfer = self._transfer_kernel
            self._cache_key = key
            self._cache_value = (flat_sources, flat_targets, transfer)
            if self._size > 1 and self._send_buffer is None:
                dtype = (flat_sources or flat_targets)[0].dtype
                self._send_buffer = xp.empty(max(self._send_size, 1), dtype=dtype)
                self._receive_buffer = xp.empty(max(self._receive_size, 1), dtype=dtype)
        if self._local:
            local = [
                (
                    target,
                    target_index,
                    flat_sources[source][source_index],
                )
                for source, target, source_index, target_index in self._local
            ]
            for target, target_index, values in local:
                flat_targets[target][target_index] = values
        receive = None
        if self._size > 1:
            send = self._send_buffer
            receive = self._receive_buffer
            chunks = self._chunks()
            direct_send = None
            if (
                chunks == 1
                and self._gather_root is not None
                and self._me != self._gather_root
                and self._send_direct is not None
            ):
                number, start, end = self._send_direct
                source_array = flat_sources[number]
                if (
                    isinstance(source_array, np.ndarray)
                    and source_array.dtype == np.float64
                ):
                    direct_send = source_array[start:end]
            if direct_send is None:
                if transfer:
                    if self._send_run_parts is None and not self._runs_failed:
                        self._build_run_parts()
                    if self._send_run_parts is not None:
                        for number, start, end, index, mode in self._send_run_parts:
                            transfer(mode, flat_sources[number], index, send[start:end])
                    else:
                        for number, start, end, index in self._send_parts:
                            transfer(0, flat_sources[number], index, send[start:end])
                else:
                    for number, start, end, index in self._send_parts:
                        send[start:end] = flat_sources[number][index]
            itemsize = int(send.dtype.itemsize)
            sent_bytes = int(self._send_size) * itemsize
            received_bytes = int(self._receive_size) * itemsize
            sent_messages = int(np.count_nonzero(self._send_counts))
            received_messages = int(np.count_nonzero(self._receive_counts))
            calls = 0
            collectives = 0
            with sp.region(
                "patchwork.mpi_transport",
                tags=PROFILE_TAGS,
                work=sent_bytes + received_bytes,
                work_unit="byte",
            ):
                if isinstance(send, np.ndarray) and chunks > 1:
                    collectives, sent_messages, received_messages = (
                        self._chunked_alltoallv(send, receive, chunks, overlap)
                    )
                elif isinstance(send, np.ndarray) and self._gather_root is not None:
                    root = self._gather_root
                    if self._me == root:
                        self._comm.Gatherv(
                            send[:0],
                            [receive, (self._gather_counts, self._gather_offsets)],
                            root=root,
                        )
                    else:
                        self._comm.Gatherv(
                            direct_send
                            if direct_send is not None
                            else send[: self._send_size],
                            None,
                            root=root,
                        )
                    collectives = 1
                elif isinstance(send, np.ndarray) and overlap is not None:
                    request = self._comm.Ialltoallv(
                        [send, self._send_mpi],
                        [receive, self._receive_mpi],
                    )
                    overlap()
                    request.Wait()
                    collectives = 1
                elif isinstance(send, np.ndarray):
                    self._comm.Alltoallv(
                        [send, self._send_mpi],
                        [receive, self._receive_mpi],
                    )
                    collectives = 1
                else:
                    if xp.mpi.get_mpi_cuda_aware() is None:
                        xp.mpi.set_mpi_cuda_aware(False)
                    receiving = xp.mpi.mpi_buffer(receive, send=False, recv=True)
                    with xp.mpi.mpi_buffer(send) as sendbuf, receiving as recvbuf:
                        self._comm.Alltoallv(
                            [sendbuf, self._send_mpi],
                            [recvbuf, self._receive_mpi],
                        )
                    collectives = 1
            calls = 1
            traffic = self._traffic
            traffic["calls"] += calls
            traffic["collectives"] += collectives
            traffic["sent_bytes"] += sent_bytes
            traffic["received_bytes"] += received_bytes
            traffic["sent_messages"] += sent_messages
            traffic["received_messages"] += received_messages
        if receive is not None:
            if transfer:
                if self._receive_run_parts is None and not self._runs_failed:
                    self._build_run_parts()
                if self._receive_run_parts is not None:
                    for number, start, end, index, mode in self._receive_run_parts:
                        transfer(mode, flat_targets[number], index, receive[start:end])
                else:
                    for number, start, end, index in self._receive_parts:
                        transfer(1, flat_targets[number], index, receive[start:end])
            else:
                for number, start, end, index in self._receive_parts:
                    flat_targets[number][index] = receive[start:end]


class HaloExchange:
    """Fill the halo of every patch of field ``name``; see the module docstring.

    The geometry comes from the compiled ``mesh_schedules`` kernel as rows of
    points (`patchwork.mesh.schedules`); the exchange works on the flat array of
    the field on each rank (`patchwork.mesh.schedules.flat_field`): the copies
    within a level are one gather and one scatter, the values of the level below
    one more gather, the interpolation one weighted sum. Between ranks the values
    travel in one sparse exchange: `_FastIndexPlan` on the fast path,
    `mpiarray.IndexPlan` on the general one (see the module docstring). Collective
    over the hierarchy's communicator, as is `execute`.
    """

    def _on_device(self, rows: tuple[np.ndarray, ...], *dtypes: Any) -> bool:
        """Whether one kernel launch does the whole exchange of one rank (`_DeviceRows`)."""
        self._device_rows = _DeviceRows.make(
            *rows, *dtypes, components=self._components
        )
        return self._device_rows is not None

    def _build(
        self,
        hierarchy: AMRHierarchy,
        name: FieldLike,
        below_name: FieldLike,
        level: int | None,
        interpolation: str,
    ) -> None:
        """The rows of the points, as for a scalar field; the MPI plan takes components."""
        spec = field_spec(hierarchy, name)
        source_spec = field_spec(hierarchy, below_name)
        # the same for every field of this geometry
        self._offsets = flat_field(hierarchy, name).offsets
        comm = hierarchy.comm
        me = comm.Get_rank()
        rows = None
        if fast_capable(hierarchy) and level is None and interpolation == "bilinear":
            try:
                rows = fast_geometry(hierarchy, name, below_name)
            except Exception:  # noqa: BLE001 -- no compiled fast kernel: general path
                rows = None
        if rows is not None:
            self._fast_geometry = True
            same = rows.get("same")
            stencil = rows["interp_slots"]
            weights = rows["interp_weights"]
            if rows["single"]:
                host = xp.get_backend() == "numpy"
                same_source = rows["same_source"]
                same_target = rows["same_target"]
                target = rows["interp_target"]
                if not host:
                    if rows.get("compact"):
                        # the device gathers whole rows, so they are made once
                        stencil, weights = _expanded_rows(
                            stencil, weights, rows["interp_strides"]
                        )
                    if self._on_device(
                        (same_source, same_target, target, stencil, weights),
                        spec["dtype"],
                        source_spec["dtype"],
                    ):
                        return
                    last, _ = _last_writes(same_target, target)
                    same_source, same_target = same_source[last], same_target[last]
                self._serial_copy = (
                    (same_source, same_target)
                    if host
                    else (xp.asarray(same_source), xp.asarray(same_target))
                )
                self._copy_count = int(same_target.size)
                self._local_copy_count = self._copy_count
                if rows.get("compact") and host:
                    self._compact = (target, stencil, weights, rows["interp_strides"])
                    self._fill_mode = "compact"
                else:
                    self._interpolated = (
                        (target, stencil, weights)
                        if host
                        else (
                            xp.asarray(target),
                            xp.asarray(stencil),
                            xp.asarray(weights),
                        )
                    )
                    self._fill_mode = "rows"
                self._host_execution = host
                return
            assert same is not None
            self._fast_mpi = True
            self._compact_fractions = bool(hierarchy.max_level == 1)
            target = rows["interp_target"]
            flat = target[:, 1]
            slots = rows["slots"]
            slot_flat = slots[:, 1]
            rank = target[:, 0]
            mine = rank == me
            slot_rank = slots[:, 0]
            slot_target = slots[:, 2]
            needed_slot = np.argsort(slot_target, kind="stable")
            needed_rank = slot_target[needed_slot]
            first = np.searchsorted(needed_rank, needed_rank, side="left")
            place = np.arange(needed_rank.size) - first
            target_ours = needed_rank == me
            own_slots = needed_slot[target_ours]
            values = place[target_ours][
                np.searchsorted(own_slots, stencil[mine].reshape(-1))
            ].reshape(stencil[mine].shape)
            self._scratch = xp.zeros(max(int(own_slots.size), 1), dtype=spec["dtype"])
            if comm.Get_size() != 1:
                # Local copies are direct index writes; only cross-rank rows go
                # through the MPI plan, which keeps the plan build small.
                same_source_rank = same[:, 2]
                same_target_rank = same[:, 0]
                source_mine = same_source_rank == me
                target_mine = same_target_rank == me
                same_local = source_mine & target_mine
                if same_local.any():
                    self._local_same = (
                        same[same_local, 1].copy(),
                        same[same_local, 3].copy(),
                    )
                same_rows = source_mine != target_mine
                slot_rank_needed = slot_rank[needed_slot]
                slot_source_mine = slot_rank_needed == me
                slot_local = slot_source_mine & target_ours
                slot_flat_needed = slot_flat[needed_slot]
                if slot_local.any():
                    local_to = place[slot_local].copy()
                    local_from = slot_flat_needed[slot_local].copy()
                    self._local_slots = (local_to, local_from)
                    self._local_slots_full = bool(
                        self._scratch.size == local_to.size
                        and np.array_equal(
                            local_to, np.arange(local_to.size, dtype=local_to.dtype)
                        )
                    )
                    if local_from.size and int(local_from.max()) <= 2**31 - 1:
                        self._local_slots_from32 = local_from.astype(np.int32)
                    if local_to.size and int(local_to.max()) <= 2**31 - 1:
                        self._local_slots_to32 = local_to.astype(np.int32)
                slot_rows = slot_source_mine != target_ours
                nsame = int(np.count_nonzero(same_rows))
                nslot = int(np.count_nonzero(slot_rows))
                count = nsame + nslot
                source_rank = np.empty(count, dtype=np.int64)
                source_array = np.empty(count, dtype=np.int64)
                source_index = np.empty(count, dtype=np.int64)
                target_rank = np.empty(count, dtype=np.int64)
                target_array = np.empty(count, dtype=np.int64)
                target_index = np.empty(count, dtype=np.int64)
                cut = nsame
                source_rank[:cut] = same_source_rank[same_rows]
                source_array[:cut] = 0
                source_index[:cut] = same[same_rows, 3]
                target_rank[:cut] = same_target_rank[same_rows]
                target_array[:cut] = 0
                target_index[:cut] = same[same_rows, 1]
                source_rank[cut:] = slot_rank_needed[slot_rows]
                source_array[cut:] = 1
                source_index[cut:] = slot_flat_needed[slot_rows]
                target_rank[cut:] = needed_rank[slot_rows]
                target_array[cut:] = 1
                target_index[cut:] = place[slot_rows]
                pair_size = comm.Get_size()
                pair_parts = []
                valid_same = same_source_rank != same_target_rank
                if valid_same.any():
                    pair_parts.append(
                        same_source_rank[valid_same] * pair_size
                        + same_target_rank[valid_same]
                    )
                valid_slot = slot_rank_needed != needed_rank
                if valid_slot.any():
                    pair_parts.append(
                        slot_rank_needed[valid_slot] * pair_size
                        + needed_rank[valid_slot]
                    )
                message_bound = 0
                if pair_parts:
                    pair_counts = np.bincount(
                        np.concatenate(pair_parts)
                        if len(pair_parts) > 1
                        else pair_parts[0],
                        minlength=pair_size * pair_size,
                    )
                    message_bound = int(pair_counts.max(initial=0))
                self._plan = _FastIndexPlan(
                    source_rank,
                    source_array,
                    source_index,
                    target_rank,
                    target_array,
                    target_index,
                    comm=comm,
                    message_bound=message_bound,
                    components=self._components,
                )
            self._local_copy_count = (
                0 if self._local_same is None else int(self._local_same[0].size)
            )
            if mine.any():
                self._interpolated = (
                    xp.asarray(flat[mine].astype(np.intp)),
                    xp.asarray(values.astype(np.intp)),
                    xp.asarray(weights[mine]),
                )
            return
        rows = geometry(
            hierarchy,
            spec["centering"],
            self._width,
            source_width=int(source_spec["halo"]),
            halos=True,
            quadratic=interpolation == "quadratic",
            level=level,
        )
        places = placement(hierarchy, name)
        sources = places if below_name == name else placement(hierarchy, below_name)
        # the copies within a level: from the block that has the point to every writer
        same = rows["same"]
        row, target_rank, target_flat = places.locate(
            same[:, 0], same[:, 1], write=True
        )
        _, source_rank, source_flat = places.locate(
            same[row, 2], same[row, 3], write=False
        )
        reads = [(source_rank, np.zeros_like(row), source_flat)]
        writes = [(target_rank, np.zeros_like(row), target_flat)]
        target = rows["interp_target"]
        row, rank, flat = places.locate(target[:, 0], target[:, 1], write=True)
        stencil = rows["interp_slots"][row]
        weights = rows["interp_weights"][row]
        mine = rank == me
        slots = rows["slots"]
        _, slot_rank, slot_flat = sources.locate(slots[:, 1], slots[:, 2], write=False)
        if comm.Get_size() == 1:
            values = slot_flat[stencil[mine]]
            host = xp.get_backend() == "numpy"
            if not host:
                if self._on_device(
                    (source_flat, target_flat, flat[mine], values, weights[mine]),
                    spec["dtype"],
                    source_spec["dtype"],
                ):
                    return
                last, _ = _last_writes(target_flat, flat[mine])
                source_flat, target_flat = source_flat[last], target_flat[last]
            self._serial_copy = (
                xp.asarray(source_flat.astype(np.intp)),
                xp.asarray(target_flat.astype(np.intp)),
            )
            self._copy_count = int(source_flat.size)
            self._host_execution = host
        else:
            count = max(slots.shape[0], 1)
            needed = np.unique(
                np.repeat(rank, stencil.shape[1]) * count + stencil.reshape(-1)
            )
            needed_rank, needed_slot = np.divmod(needed, count)
            first = np.searchsorted(needed_rank, needed_rank, side="left")
            place = np.arange(needed_rank.size) - first
            reads.append(
                (
                    slot_rank[needed_slot],
                    np.ones_like(needed_slot),
                    slot_flat[needed_slot],
                )
            )
            writes.append((needed_rank, np.ones_like(needed_slot), place))
            ours = needed_rank == me
            values = place[ours][
                np.searchsorted(needed_slot[ours], stencil[mine].reshape(-1))
            ].reshape(stencil[mine].shape)
            self._scratch = xp.zeros(max(int(ours.sum()), 1), dtype=spec["dtype"])
        if comm.Get_size() != 1:
            self._plan = _index_plan(
                *(np.concatenate(column) for column in zip(*reads, strict=True)),
                *(np.concatenate(column) for column in zip(*writes, strict=True)),
                comm=comm,
                components=self._components,
            )
        if mine.any():
            self._interpolated = (
                xp.asarray(flat[mine].astype(np.intp)),
                xp.asarray(values.astype(np.intp)),
                xp.asarray(weights[mine]),
            )
            if self._serial_copy is not None:
                self._fill_mode = "rows"
        self._shared = [
            patch
            for patch in hierarchy.local_patches
            if len(patch.ranks) > 1 and (level is None or patch.level == level)
        ]

    def _scale(self, components: int) -> None:
        """Turn the rows of points into those of the values of ``components``.

        The copies are all values at once; the rows of the interpolation are those of
        the first component, for arrays that start at the one wanted.
        """

        def copies(pair: Any) -> Any:
            return None if pair is None else component_rows(components, pair)

        if self._serial_copy is not None:
            host = tuple(xp.to_numpy(index) for index in self._serial_copy)
            self._serial_copy = tuple(xp.asarray(index) for index in copies(host))
        self._local_same = copies(self._local_same)
        self._local_slots = copies(self._local_slots)
        self._copy_count *= components
        self._local_copy_count *= components
        if self._local_slots_from32 is not None and self._local_slots_to32 is not None:
            self._local_slots_to32, self._local_slots_from32 = (
                index.astype(np.int32)
                if int(index.max(initial=0)) <= 2**31 - 1
                else None
                for index in self._local_slots or ()
            )
        if self._interpolated is not None:
            target, stencil, weights = self._interpolated
            self._interpolated = (target * components, stencil * components, weights)
        if self._compact is not None:
            target, base, fractions, strides = self._compact
            self._compact = (
                target * components,
                base * components,
                fractions,
                strides * components,
            )
        if self._scratch is not None:
            self._scratch = xp.zeros(
                self._scratch.size * components, dtype=self._scratch.dtype
            )

    def __init__(
        self,
        hierarchy: AMRHierarchy,
        name: FieldLike,
        *,
        level: int | None = None,
        below: FieldLike | None = None,
        interpolation: str = "bilinear",
    ) -> None:
        """Find where every halo point comes from.

        A field is given by name or by storage (`schedules.HierarchyStorage`).

        With ``level``, only for the patches of that level; with ``below``,
        interpolating field ``below`` of the level below instead of ``name``.
        ``interpolation`` is ``"bilinear"`` (two coarse points per axis) or
        ``"quadratic"`` (three, `_lagrange`): the halo points no patch of the
        same level covers take it from the level below. The patch's own
        points, those it shares with the level below included, are not
        touched.
        """
        if interpolation not in INTERPOLATIONS:
            raise ValueError(
                f"interpolation must be one of {INTERPOLATIONS}, got {interpolation!r}"
            )
        spec = field_spec(hierarchy, name)
        below_name = name if below is None else below
        source_spec = field_spec(hierarchy, below_name)
        if spec.get("num_components") != source_spec.get("num_components"):
            raise ValueError(
                f"the fields have different numbers of components: "
                f"{spec.get('num_components')} and {source_spec.get('num_components')}"
            )
        self._hierarchy = hierarchy
        # an unregistered field is not kept: `execute` needs one then
        self._name = name if isinstance(name, str) else name.name
        self._below = below_name if isinstance(below_name, str) else below_name.name
        self._components = int(spec.get("num_components") or 1)
        self._level = level
        self._width = int(spec["halo"])
        self._plan: Any = None
        self._serial_copy: tuple | None = None
        self._copy_count = 0
        self._interpolated: tuple | None = None
        self._compact: tuple | None = None
        self._expanded: tuple[np.ndarray, np.ndarray] | None = None
        self._fill_mode: str | None = None
        self._host_execution = False
        self._copy_scratch: np.ndarray | None = None
        self._plannable = True
        self._fills = 0
        self._planned_kernel: Any = None
        self._fill_plans: dict[
            bool, tuple[tuple, bool]
        ] = {}  # with and without the copies
        self._apply_kernel: Any = None
        self._fill_target: Any = None
        self._fill_base: Any = None
        self._fill_fractions: Any = None
        self._fill_strides: Any = None
        self._fill_slots: Any = None
        self._fill_weights: Any = None
        self._fill_columns = 0
        self._fill_ndim = 0
        self._restrict_apply: Any = None
        self._scratch: Any = None
        self._local_same: tuple[np.ndarray, np.ndarray] | None = None
        self._local_slots: tuple[np.ndarray, np.ndarray] | None = None
        self._fast_mpi = False
        self._fast_geometry = False
        self._compact_fractions = False
        self._cell_centered = spec["centering"] == "cell"
        self._local_copy_count = 0
        self._local_slots_full = False
        self._local_slots_from32: np.ndarray | None = None
        self._local_slots_to32: np.ndarray | None = None
        self._local_pair_kernel: Any = None
        self._local_pair_checked = False
        self._local_transfer: Any = None
        self._local_kernel: Any = None
        self._local_kernel_checked = False
        self._local_boxes: Any = None
        self._local_plan: tuple | None = None
        self._grouped_fill: Any = None
        self._mpi_fill: Any = None
        self._device_rows: _DeviceRows | None = None
        self._shared: list[Any] = []
        if self._width:
            self._build(hierarchy, name, below_name, level, interpolation)
            if self._components > 1:
                self._scale(self._components)

    def _copy_components(self, data: Any) -> None:
        """The copies of `_apply_local_halo` for several components: their flat indices."""
        if self._local_plan is None:
            if self._serial_copy is not None:
                source, target = self._serial_copy
            else:
                assert self._local_same is not None
                target, source = self._local_same
            self._local_plan = (source, target)
        source, target = self._local_plan
        data[target] = data[source]

    def _apply_local_halo(self, data: Any) -> bool:
        """Copy the same-level local halos from the cached flat copy plan."""
        if (
            not self._fast_geometry
            or not self._cell_centered
            or not self._local_copy_count
            or xp.get_backend() != "numpy"
            or not isinstance(data, np.ndarray)
            or data.dtype != np.float64
        ):
            return False
        if not self._local_kernel_checked:
            self._local_kernel_checked = True
            try:
                if _fast_local_halo_kernel.selected() == "cpp":
                    self._local_kernel = _fast_local_halo_kernel.resolve()
            except Exception:  # noqa: BLE001 -- Python/flat apply fallback
                self._local_kernel = None
        if self._local_kernel is None:
            return False
        if self._local_boxes is None:
            patches, boxes, levels, _, _, _ = _patch_meta(self._hierarchy)
            if len(patches) > 512:
                self._local_kernel = None
                return False
            self._local_boxes = (
                int(self._hierarchy.ndim),
                np.ascontiguousarray(levels, dtype=np.int64),
                np.ascontiguousarray(boxes.reshape(-1), dtype=np.int64),
                int(self._width),
                np.ascontiguousarray(self._offsets, dtype=np.int64),
            )
        if self._components > 1:
            self._copy_components(data)
            return True
        ndim, levels, boxes_flat, width, offsets = self._local_boxes
        plan = self._local_plan
        if plan is None:
            capacity = max(self._local_copy_count, 1)
            dst = np.empty(capacity, dtype=np.int64)
            src = np.empty(capacity, dtype=np.int64)
            geom = np.empty(capacity * 7, dtype=np.int64)
            counts = np.zeros(1, dtype=np.int64)
            try:
                self._local_kernel(
                    0,
                    ndim,
                    data,
                    levels,
                    boxes_flat,
                    width,
                    offsets,
                    dst,
                    src,
                    geom,
                    counts,
                )
                needed = int(counts[0])
                if needed > capacity:
                    capacity = max(needed, 1)
                    dst = np.empty(capacity, dtype=np.int64)
                    src = np.empty(capacity, dtype=np.int64)
                    geom = np.empty(capacity * 7, dtype=np.int64)
                    self._local_kernel(
                        0,
                        ndim,
                        data,
                        levels,
                        boxes_flat,
                        width,
                        offsets,
                        dst,
                        src,
                        geom,
                        counts,
                    )
            except Exception:  # noqa: BLE001 -- flat apply fallback
                self._local_kernel = None
                return False
            plan = (dst, src, geom, counts)
            self._local_plan = plan
        dst, src, geom, counts = plan
        try:
            self._local_kernel(
                1,
                ndim,
                data,
                levels,
                boxes_flat,
                width,
                offsets,
                dst,
                src,
                geom,
                counts,
            )
        except Exception:  # noqa: BLE001 -- flat apply fallback
            self._local_kernel = None
            return False
        return True

    def _prepare_fill(self) -> None:
        """Resolve the compile halo kernel and flatten its schedule arrays once."""
        self._apply_kernel = _fast_halo_apply_kernel.resolve()
        if self._copy_count:
            self._copy_scratch = _halo_scratch(self._copy_count)
        if self._fill_mode == "compact":
            assert self._compact is not None
            target, base, fractions, strides = self._compact
            self._fill_target = target
            self._fill_base = base
            self._fill_fractions = fractions.reshape(-1)
            self._fill_strides = strides
            self._fill_ndim = int(fractions.shape[1])
        else:
            assert self._interpolated is not None
            target, stencil, weights = self._interpolated
            self._fill_target = target
            self._fill_slots = stencil.reshape(-1)
            self._fill_weights = weights.reshape(-1)
            self._fill_columns = int(stencil.shape[1])

    def _fill_plan(
        self, copy_to: np.ndarray, copy_from: np.ndarray, data: Any, source: Any
    ) -> tuple | None:
        """The plan and whether it has the rows, or None without one.

        It is made after `_PLAN_AFTER` fills and then kept. It has the copies alone where
        the rows are compact already or have too many different weights.
        """
        self._fills += 1
        components = self._components
        rows = (
            0 if self._fill_mode == "compact" else self._fill_target.size * components
        )
        if (
            copy_to.size + rows < _PLAN_LEAST
            or _fast_halo_plan_kernel.selected() != "cpp"
            or _fast_halo_planned_kernel.selected() != "cpp"
        ):
            self._plannable = False
            return None
        if self._fills <= _PLAN_AFTER:
            return None
        points = max(data.size, source.size)
        found = None
        if rows:
            columns = self._fill_columns
            target, slots = self._fill_target, self._fill_slots
            weights = self._fill_weights
            if components > 1:  # the rows of every component
                each = np.arange(components)
                target = (target[:, None] + each).reshape(-1)
                slots = slots.reshape(-1, 1, columns) + each[:, None]
                weights = np.repeat(weights.reshape(-1, columns), components, axis=0)
            found = _halo_plan(
                points,
                copy_to,
                copy_from,
                target,
                slots.reshape(-1),
                weights.reshape(-1),
                columns,
            )
        with_rows = found is not None
        if found is None and copy_to.size:
            none = _NO_INDEX[:0]
            found = _halo_plan(points, copy_to, copy_from, none, none, _NO_FLOAT[:0], 1)
        if found is None:
            self._plannable = False
            return None
        self._planned_kernel = _fast_halo_planned_kernel.resolve()
        plan = self._fill_plans[copy_to.size > 0] = (found, with_rows)
        return plan

    def _prepare_mpi_fill(self) -> None:
        """Flatten the local copies and interpolation rows for the compiled kernel."""
        self._apply_kernel = _fast_halo_apply_kernel.resolve()
        self._grouped_fill = None
        if self._local_same is not None and self._local_same[0].size:
            copy_to = np.ascontiguousarray(self._local_same[0], dtype=np.int64)
            copy_from = np.ascontiguousarray(self._local_same[1], dtype=np.int64)
            copy_count = int(copy_to.size)
            copy_scratch = _halo_scratch(copy_count)
        else:
            copy_to = np.empty(0, dtype=np.int64)
            copy_from = np.empty(0, dtype=np.int64)
            copy_count = 0
            copy_scratch = _NO_SCRATCH
        ndim = self._hierarchy.ndim
        compact_fraction = False
        if self._interpolated is not None:
            target, slots, weights = self._interpolated
            target = np.ascontiguousarray(target, dtype=np.int64)
            slots = np.ascontiguousarray(slots, dtype=np.int64)
            columns = int(slots.shape[1])
            weights = np.ascontiguousarray(weights, dtype=np.float64)
            if self._compact_fractions and columns == 1 << ndim and weights.ndim == 2:
                # The bilinear weights sum along each face to the axis fraction.
                if ndim == 1:
                    fractions = weights[:, 1:2]
                elif ndim == 2:
                    fractions = np.stack(
                        [weights[:, 2:4].sum(axis=1), weights[:, 1::2].sum(axis=1)],
                        axis=1,
                    )
                else:
                    fractions = np.stack(
                        [
                            weights[:, 4:8].sum(axis=1),
                            weights[:, 2:4].sum(axis=1) + weights[:, 6:8].sum(axis=1),
                            weights[:, 1::2].sum(axis=1),
                        ],
                        axis=1,
                    )
                weights = np.ascontiguousarray(fractions, dtype=np.float64)
                compact_fraction = True
            slots_flat = slots.reshape(-1)
            weights_flat = weights.reshape(-1)
            if (
                compact_fraction
                and self._cell_centered
                and ndim in (2, 3)
                and target.size
                and columns == 1 << ndim
                and int(slots.min()) >= 0
                and int(slots.max()) <= 2**31 - 1
                and int(target.min()) >= 0
                and int(target.max()) <= 2**31 - 1
                and np.all(((weights == 0.25) | (weights == 0.75)).reshape(-1))
            ):
                try:
                    if _fast_halo_grouped_kernel.selected() == "cpp":
                        masks = np.zeros(target.size, dtype=np.int32)
                        for axis in range(ndim):
                            masks |= (weights[:, axis] == 0.75).astype(np.int32) << (
                                ndim - 1 - axis
                            )
                        keys = tuple(slots[:, k] for k in range(columns - 1, -1, -1))
                        order = np.lexsort(keys)
                        sorted_slots = slots[order]
                        sorted_target = target[order]
                        sorted_mask = masks[order]
                        new = np.empty(target.size, dtype=bool)
                        new[0] = True
                        new[1:] = np.any(sorted_slots[1:] != sorted_slots[:-1], axis=1)
                        starts = np.flatnonzero(new)
                        sizes = np.diff(np.r_[starts, target.size])
                        offsets = np.r_[0, np.cumsum(sizes)].astype(np.int32)
                        group_slots = np.ascontiguousarray(
                            sorted_slots[starts].reshape(-1), dtype=np.int32
                        )
                        member_target = np.ascontiguousarray(
                            sorted_target, dtype=np.int32
                        )
                        member_mask = np.ascontiguousarray(sorted_mask, dtype=np.int32)
                        self._grouped_fill = (
                            _fast_halo_grouped_kernel.resolve(),
                            ndim,
                            group_slots,
                            offsets,
                            member_target,
                            member_mask,
                        )
                except Exception:  # noqa: BLE001 -- row apply fallback
                    self._grouped_fill = None
        else:
            target = np.empty(0, dtype=np.int64)
            slots_flat = np.empty(0, dtype=np.int64)
            weights_flat = np.empty(0, dtype=np.float64)
            weights = np.empty(0, dtype=np.float64)
            columns = 0
        self._mpi_fill = (
            copy_to,
            copy_from,
            copy_count,
            target,
            slots_flat,
            weights_flat,
            columns,
            copy_scratch,
            (2 if compact_fraction else 0) | (4 if self._cell_centered else 0),
            ndim if compact_fraction else 0,
        )

    def _parts(self, data: Any, source: Any) -> list[tuple[Any, Any]]:
        """The arrays of the field and its source from each component on."""
        if self._components == 1:
            return [(data, source)]
        return [(data[c:], source[c:]) for c in range(self._components)]

    def execute(
        self, name: FieldLike | None = None, below: FieldLike | None = None
    ) -> None:
        """Fill the halos. Collective over the hierarchy's communicator.

        After the exchange of an unregistered field call `forget`.
        """
        if name is None:
            name = self._name
        if below is None:
            below = self._below
        if name is None or below is None:
            raise ValueError(
                "the schedule was built for an unregistered field: pass the field to fill"
            )
        hierarchy = self._hierarchy
        field = hierarchy._flats.get(name)
        if field is None:
            field = flat_field(hierarchy, name)
        data = field.data
        if below == name:
            origin, source = field, data
        else:
            origin = flat_field(hierarchy, below)
            source = origin.data
        if self._device_rows is not None:
            self._device_rows.launch(data, source, (field.name, origin.name))
            return
        applied_fill = False
        if (
            self._fill_mode is not None
            and self._host_execution
            and data.dtype == np.float64
            and source.dtype == np.float64
        ):
            if self._apply_kernel is None:
                self._prepare_fill()
            assert self._apply_kernel is not None
            local_done = self._local_copy_count > 0 and self._apply_local_halo(data)
            copy_to = copy_from = _NO_INDEX
            copy_count = 0
            if self._serial_copy is not None and not local_done:
                from_index, to_index = self._serial_copy
                copy_from, copy_to = from_index, to_index
                copy_count = self._copy_count
            scratch = (
                self._copy_scratch if self._copy_scratch is not None else _NO_SCRATCH
            )
            plan = None
            if self._plannable:
                plan = self._fill_plans.get(copy_count > 0)
                if plan is None:
                    plan = self._fill_plan(
                        copy_to[:copy_count], copy_from, data, source
                    )
            rows_done = False
            if plan is not None:
                arguments, rows_done = plan
                self._planned_kernel(*arguments, source, data)
                copy_count = 0
            try:
                if rows_done:
                    pass
                else:
                    compact = self._fill_mode == "compact"
                    for part, origin in self._parts(data, source):
                        self._apply_kernel(
                            self._fill_ndim,
                            origin,
                            self._fill_target,
                            self._fill_base if compact else _NO_INDEX,
                            self._fill_fractions if compact else _NO_FLOAT,
                            self._fill_strides if compact else _NO_INDEX,
                            _NO_INDEX if compact else self._fill_slots,
                            _NO_FLOAT if compact else self._fill_weights,
                            self._fill_columns,
                            copy_to,
                            copy_from,
                            copy_count,
                            int(compact) | (4 if self._cell_centered else 0),
                            scratch,
                            part,
                        )
                        copy_count = 0  # every component, with the first
                applied_fill = True
            except Exception:  # noqa: BLE001 -- no compiled kernel: fallback
                applied_fill = False
        if applied_fill:
            if self._shared:
                for patch in self._shared:
                    field.array(patch).update_halos()
            return
        if self._serial_copy is not None:
            from_index, to_index = self._serial_copy
            if from_index.size:
                data[to_index] = data[from_index]
        elif self._plan is not None:
            mpi_kernel = False
            if (
                self._fast_mpi
                and xp.get_backend() == "numpy"
                and isinstance(data, np.ndarray)
                and isinstance(self._scratch, np.ndarray)
                and data.dtype == np.float64
                and self._scratch.dtype == np.float64
            ):
                if self._mpi_fill is None:
                    try:
                        self._prepare_mpi_fill()
                    except Exception:  # noqa: BLE001 -- Python fallback path
                        self._mpi_fill = False
                mpi_kernel = self._mpi_fill
            if mpi_kernel is False:
                if self._local_same is not None:
                    to_index, from_index = self._local_same
                    data[to_index] = data[from_index]
            if self._local_slots is not None:
                to_index, from_index = self._local_slots
                copied = False
                if (
                    xp.get_backend() == "numpy"
                    and isinstance(source, np.ndarray)
                    and isinstance(self._scratch, np.ndarray)
                    and source.dtype == np.float64
                    and self._scratch.dtype == np.float64
                ):
                    if not self._local_pair_checked:
                        self._local_pair_checked = True
                        try:
                            if _fast_index_pair_kernel.selected() == "cpp":
                                self._local_pair_kernel = (
                                    _fast_index_pair_kernel.resolve()
                                )
                        except Exception:  # noqa: BLE001 -- NumPy fallback
                            self._local_pair_kernel = None
                    if (
                        self._local_pair_kernel is not None
                        and self._local_slots_from32 is not None
                        and self._local_slots_to32 is not None
                    ):
                        try:
                            self._local_pair_kernel(
                                source,
                                self._local_slots_from32,
                                self._scratch,
                                self._local_slots_to32,
                            )
                            copied = True
                        except Exception:  # noqa: BLE001 -- NumPy fallback
                            self._local_pair_kernel = None
                if not copied:
                    self._scratch[to_index] = source[from_index]
            local_done = self._local_copy_count == 0
            if (
                mpi_kernel
                and not local_done
                and xp.get_backend() == "numpy"
                and isinstance(data, np.ndarray)
                and data.dtype == np.float64
            ):
                local_done = self._apply_local_halo(data)
            target_buffers = [data] if self._scratch is None else [data, self._scratch]
            self._plan.execute([data, source], target_buffers)
            if self._scratch is not None:
                source = self._scratch
            if mpi_kernel:
                (
                    copy_to,
                    copy_from,
                    copy_count,
                    target,
                    slots,
                    weights,
                    columns,
                    temp,
                    mode,
                    fill_ndim,
                ) = mpi_kernel
                if local_done:
                    copy_to = copy_from = _NO_INDEX
                    copy_count = 0
                if (
                    self._grouped_fill is not None
                    and local_done
                    and xp.get_backend() == "numpy"
                    and isinstance(self._scratch, np.ndarray)
                    and self._scratch.dtype == np.float64
                ):
                    (
                        grouped_kernel,
                        grouped_ndim,
                        group_slots,
                        group_offsets,
                        member_target,
                        member_mask,
                    ) = self._grouped_fill
                    try:
                        for part, origin in self._parts(data, self._scratch):
                            grouped_kernel(
                                grouped_ndim,
                                origin,
                                group_slots,
                                group_offsets,
                                member_target,
                                member_mask,
                                part,
                            )
                        applied_fill = True
                    except Exception:  # noqa: BLE001 -- row apply fallback
                        self._grouped_fill = None
                if not applied_fill:
                    for part, origin in self._parts(data, self._scratch):
                        self._apply_kernel(
                            fill_ndim,
                            origin,
                            target,
                            _NO_INDEX,
                            _NO_FLOAT,
                            _NO_INDEX,
                            slots,
                            weights,
                            columns,
                            copy_to,
                            copy_from,
                            copy_count,
                            mode,
                            temp,
                            part,
                        )
                        copy_count = 0  # every component, with the first
                    applied_fill = True
        elif self._compact is None and self._interpolated is None:
            return
        if not applied_fill and self._interpolated is not None:
            target, stencil, weights = self._interpolated
            for part, origin in self._parts(data, source):
                part[target] = _weighted_rows(origin, stencil, weights)
        if not applied_fill and self._compact is not None:
            # no compiled kernel for this field: the rows, expanded at the first call
            target, base, fractions, strides = self._compact
            if self._expanded is None:
                self._expanded = _expanded_rows(base, fractions, strides)
            if target.size:
                for part, origin in self._parts(data, source):
                    part[target] = _weighted_rows(origin, *self._expanded)
        for patch in self._shared:
            field.array(patch).update_halos()

    def forget(self) -> None:
        """Drop the views of the arrays of the last exchange, which a plan keeps."""
        if isinstance(self._plan, _FastIndexPlan):
            self._plan.forget()


def _numbered(ranks: np.ndarray) -> np.ndarray:
    """The place of every entry among the entries of its rank, in their order."""
    order = np.argsort(ranks, kind="stable")
    place = np.empty(ranks.size, dtype=np.int64)
    first = np.searchsorted(ranks[order], ranks[order], side="left")
    place[order] = np.arange(ranks.size) - first
    return place


def _gathered(
    target: np.ndarray,
    samples: np.ndarray,
    weights: np.ndarray,
    *,
    narrow: bool = False,
) -> list[Any] | None:
    """The targets, sample indices and weights of a weighted gather, on the device; None if empty."""
    if not target.size:
        return None
    target = target if target.dtype == np.intp else target.astype(np.intp)
    samples = (
        samples.astype(np.int32)
        if narrow
        else (samples if samples.dtype == np.intp else samples.astype(np.intp))
    )
    if xp.get_backend() == "numpy":
        return [target, samples, weights, None]
    return [xp.asarray(target), xp.asarray(samples), xp.asarray(weights), False]


@method(
    equations={
        "cells": r"u_c = \frac{\sum_{f \subset c} V_f\, u_f}{\sum_{f \subset c} V_f}",
        "nodes": r"u_c = u_f \quad \text{at the coinciding fine node}",
        "faces_and_edges": r"u_c = \frac{1}{n} \sum_{f} u_f \quad \text{over the } n = \prod_a r_a \text{ fine points that tile it along its cell axes } a",
    },
    assumptions=(
        "finest level first, or one level; volume-weighted in $(r, z)$, a plain mean in the plane",
        "only the points of each rank's block are written",
    ),
)
class Restriction:
    """Give the coarse points under finer patches the fine values of field ``name``.

    Cell-centered: the mean of the fine cells of each coarse cell, weighted by
    their volumes in r–z (where they grow with the radius) and on a mapped
    hierarchy (where they follow the Jacobian).
    Node-centered: the fine node at each coarse node. On faces and edges: the
    coinciding fine points along the node axes, their mean over the cell axes
    (the mean value over a coarse face, or along a coarse edge). Only the points of each
    rank's block are written; the halos follow with `HaloExchange`.
    The geometry comes from the ``mesh_schedules`` kernel; each fine level is one
    weighted gather over the field's flat array. Under MPI a coarse point whose fine
    values are on one rank is averaged there and the mean sent to the point's rank;
    the fine values of the others travel to it (one plan for both: `_FastIndexPlan`
    on the fast path, else `mpiarray.IndexPlan`).
    Collective over the hierarchy's communicator, as is `execute`.
    """

    def _gathered_step(
        self, target: np.ndarray, samples: np.ndarray, weights: np.ndarray
    ) -> list[Any] | None:
        """The rows of one level as arrays for a weighted gather of the first component."""
        if self._components > 1:
            target, samples = target * self._components, samples * self._components
        return _gathered(target, samples, weights, narrow=self._uniform)

    def _one_rank_step(
        self, target: np.ndarray, samples: np.ndarray, weights: np.ndarray
    ) -> _DeviceRows | list[Any] | None:
        """The rows of one level that only this rank reads and writes."""
        rows = _DeviceRows.make(
            _NO_COPIES,
            _NO_COPIES,
            target,
            samples,
            weights[:1] if self._uniform else weights,
            self._spec["dtype"],
            components=self._components,
        )
        return (
            rows if rows is not None else self._gathered_step(target, samples, weights)
        )

    def __init__(self, hierarchy: AMRHierarchy, name: FieldLike) -> None:
        """Find the fine points of every coarse point under a finer patch.

        The field is given by name or by storage (`schedules.HierarchyStorage`).
        """
        spec = self._spec = field_spec(hierarchy, name)
        self._hierarchy = hierarchy
        # an unregistered field is not kept: `execute` needs one then
        self._name = name if isinstance(name, str) else name.name
        self._components = int(spec.get("num_components") or 1)
        # the same for every field of this geometry
        self._offsets = flat_field(hierarchy, name).offsets
        self._steps: list[tuple] = []
        self._direct: tuple | None = None
        self._restrict_apply: Any = None
        max_level = hierarchy.max_level
        nodal = staggering(spec["centering"], hierarchy.ndim)
        used: list[int] = [1] + [
            sample_count(hierarchy, nodal, level) for level in range(1, max_level + 1)
        ]
        self._uniform = not (hierarchy.cylindrical or hierarchy.mapped)
        self._structured_ok = bool(self._uniform and spec["centering"] == "cell")
        self._structured_kernel: Any = None
        self._structured_checked = False
        self._structured_boxes: Any = None
        self._structured_count: dict[int, tuple[int, bool]] = {}
        if max_level == 0:
            return  # no finer patch to restrict from
        comm = hierarchy.comm
        fast = fast_capable(hierarchy)
        if (
            fast
            and comm.Get_size() == 1
            and np.dtype(spec["dtype"]) == np.float64
            and xp.get_backend() == "numpy"
            and not xp.is_gpu(flat_field(hierarchy, name).data)
            and _fast_restrict_kernel.selected() == "cpp"
            and _fast_restrict_plan_kernel.selected() == "cpp"
        ):
            self._direct = ()
            return
        me = comm.Get_rank()
        _, _, levels, first_ranks, _, _ = _patch_meta(hierarchy)
        patches = hierarchy.patches
        rows = None
        if fast:
            try:
                rows = fast_geometry(hierarchy, name)
            except Exception:  # noqa: BLE001 -- no compiled fast kernel: general path
                rows = None
        if rows is not None and rows["single"]:
            targets = rows["restrict_target"]
            sample_flat = rows["restrict_sample_flat"]
            width = sample_flat.shape[1]
            level_column = targets[:, 1]
            if level_column.size and np.all(level_column == level_column[0]):
                level_list = [int(level_column[0])]
            else:
                level_list = sorted(np.unique(level_column).tolist(), reverse=True)
            if all(used[level] == width for level in level_list):
                weights = _uniform_weights(sample_flat.shape, 1.0 / max(width, 1))
            else:
                weights = np.zeros(sample_flat.shape)
                for level in level_list:
                    at = used[level]
                    weights[level_column == level, :at] = 1.0 / at
            for level in level_list:
                if level_list == [int(level_column[0])] if level_column.size else False:
                    chosen = slice(None)
                else:
                    chosen = np.flatnonzero(level_column == level)
                local = self._one_rank_step(
                    targets[chosen, 0], sample_flat[chosen], weights[chosen]
                )
                self._steps.append((level, None, (None, None), local, (None, None)))
            return
        use_fast = rows is not None
        self._structured_ok = self._structured_ok and use_fast
        samples = np.empty((0, 0), dtype=np.int64)
        sample_flat = np.empty((0, 0), dtype=np.int64)
        sample_rank = np.empty((0, 0), dtype=np.int64)
        width = 0
        places: Any = None
        if use_fast:
            targets = rows["restrict_target"]
            sample_rank = rows["restrict_sample_rank"]
            sample_flat = rows["restrict_sample_flat"]
            width = sample_flat.shape[1]
            here = targets[:, 2]
            if all(used[level] == width for level in np.unique(here).tolist()):
                weights = _uniform_weights(
                    (targets.shape[0], width), 1.0 / max(width, 1)
                )
            else:
                weights = np.zeros((targets.shape[0], width))
                for level in np.unique(here).tolist():
                    at = used[int(level)]
                    weights[here == level, :at] = 1.0 / at
        else:
            geom = geometry(
                hierarchy,
                spec["centering"],
                int(spec["halo"]),
                source_width=int(spec["halo"]),
                restriction=True,
            )
            targets, samples = geom["restrict_target"], geom["restrict_samples"]
            key = (
                targets[:, 0] * (int(targets[:, 1].max(initial=0)) + 1) + targets[:, 1]
            )
            _, last = np.unique(key[::-1], return_index=True)
            keep = np.sort(key.size - 1 - last)
            targets, samples = targets[keep], samples[keep]
            nodal = staggering(spec["centering"], hierarchy.ndim)
            # the fine points of a coarse one, level by level: a level with fewer than
            # another fills only the first columns
            used = [1] + [
                sample_count(hierarchy, nodal, level)
                for level in range(1, max_level + 1)
            ]
            weights = np.zeros(samples.shape)
            fine_levels = levels[targets[:, 2]]
            for level in range(1, max_level + 1):
                weights[fine_levels == level, : used[level]] = 1.0 / used[level]
            if hierarchy.cylindrical and not nodal[0] and samples.size:
                fine = targets[:, 2]
                shapes = geom["storage_shapes"][fine]
                stride = np.prod(shapes[:, 1:], axis=1)
                first = np.array([patch.box[0][0] for patch in patches], dtype=np.int64)
                radial = (
                    samples // stride[:, None]
                    - int(spec["halo"])
                    + first[fine][:, None]
                )
                for level in np.unique(levels[fine]).tolist():
                    chosen = np.flatnonzero(levels[fine] == level)
                    volumes = hierarchy.cell_volumes(
                        level,
                        radial[chosen, : used[level]],
                        np.zeros(1, dtype=np.int64),
                    )
                    weights[chosen, : used[level]] = volumes / volumes.sum(
                        axis=1, keepdims=True
                    )
            elif hierarchy.mapped and not any(nodal) and samples.size:
                fine = targets[:, 2]
                halo = int(spec["halo"])
                for number in np.unique(fine).tolist():
                    chosen = np.flatnonzero(fine == number)
                    patch = patches[number]
                    shape = tuple(
                        geom["storage_shapes"][number][: hierarchy.ndim].tolist()
                    )
                    columns = slice(0, used[patch.level])
                    at = np.unravel_index(samples[chosen, columns], shape)
                    index = tuple(
                        values - halo + patch.box[axis][0]
                        for axis, values in enumerate(at)
                    )
                    volumes = hierarchy.cell_volumes(patch.level, *index)
                    weights[chosen, columns] = volumes / volumes.sum(
                        axis=1, keepdims=True
                    )
            places = placement(hierarchy, name)
        fast = use_fast
        if fast:
            target_levels = targets[:, 2]
        else:
            target_levels = levels[targets[:, 2]]
        # one step per fine level, finest first: a level gets its finer values
        # before it gives them to the one below
        for level in sorted(np.unique(target_levels).tolist(), reverse=True):
            chosen = np.flatnonzero(target_levels == level)
            if fast:
                tgt = targets[chosen]
                rank = tgt[:, 0]
                flat = tgt[:, 1]
                mine = rank == me
                flats = sample_flat[chosen].reshape(-1, width)
                if comm.Get_size() == 1:
                    local = self._one_rank_step(
                        flat, sample_flat[chosen], weights[chosen]
                    )
                    self._steps.append((level, None, (None, None), local, (None, None)))
                    continue
                ranks = sample_rank[chosen].reshape(-1, width)
                weight = weights[chosen]
            else:
                row, rank, flat = places.locate(
                    targets[chosen, 0], targets[chosen, 1], write=True
                )
                mine = rank == me
                width = used[level]
                step_samples = samples[chosen, :width][row]
                _, sample_rank, sample_flat_old = places.locate(
                    np.repeat(targets[chosen, 2][row], width),
                    step_samples.reshape(-1),
                    write=False,
                )
                weight = weights[chosen, :width][row]
                flats = sample_flat_old.reshape(-1, width)
                ranks = sample_rank.reshape(-1, width)
            # a coarse point whose samples are on one rank is averaged there; the
            # mean travels to the point's rank unless it is the same
            whole = np.all(ranks == ranks[:, :1], axis=1)
            local = whole & (ranks[:, 0] == rank)
            sent = whole & ~local
            split = ~whole  # samples on several ranks: they travel, averaged on arrival
            plan = scratch = means = remote = mean = None
            if sent.any() or split.any():
                mean_rank = ranks[sent, 0]
                mean_place = _numbered(mean_rank)
                scratch_rank = rank[split]
                place = (
                    _numbered(scratch_rank)[:, None] * width + np.arange(width)
                ).reshape(-1)
                read_rank = np.concatenate([mean_rank, ranks[split].reshape(-1)])
                write_rank = np.concatenate(
                    [rank[sent], np.repeat(scratch_rank, width)]
                )
                cross = read_rank != write_rank
                message_bound = 0
                if fast and cross.any():
                    pair_size = comm.Get_size()
                    pair_counts = np.bincount(
                        read_rank[cross] * pair_size + write_rank[cross],
                        minlength=pair_size * pair_size,
                    )
                    message_bound = int(pair_counts.max(initial=0))
                mine_rows = (read_rank == me) | (write_rank == me)
                gather_root = None
                if fast and rank.size:
                    owners = np.unique(rank)
                    if owners.size == 1:
                        gather_root = int(owners[0])
                plan_args = (
                    read_rank[mine_rows],
                    np.concatenate([np.ones_like(mean_rank), np.zeros_like(place)])[
                        mine_rows
                    ],
                    np.concatenate([mean_place, flats[split].reshape(-1)])[mine_rows],
                    write_rank[mine_rows],
                    np.concatenate([np.zeros_like(mean_rank), np.ones_like(place)])[
                        mine_rows
                    ],
                    np.concatenate([flat[sent], place])[mine_rows],
                )
                if fast:
                    plan = _FastIndexPlan(
                        *plan_args,
                        comm=comm,
                        gather_root=gather_root,
                        message_bound=message_bound,
                        components=self._components,
                    )
                else:
                    plan = _index_plan(
                        *plan_args, comm=comm, components=self._components
                    )
                averaged = mean_rank == me
                means = xp.zeros(
                    max(int(averaged.sum()), 1) * self._components, dtype=spec["dtype"]
                )
                mean = self._gathered_step(
                    mean_place[averaged],
                    flats[sent][averaged],
                    weight[sent][averaged],
                )
                ours = scratch_rank == me
                scratch = xp.zeros(
                    max(int(ours.sum()) * width, 1) * self._components,
                    dtype=spec["dtype"],
                )
                remote = self._gathered_step(
                    flat[split][ours],
                    place.reshape(-1, width)[ours],
                    weight[split][ours],
                )
            local &= mine
            step = self._one_rank_step if comm.Get_size() == 1 else self._gathered_step
            self._steps.append(
                (
                    level,
                    plan,
                    (means, mean),
                    step(flat[local], flats[local], weight[local]),
                    (scratch, remote),
                )
            )

    def _apply_structured(self, data: Any, means: Any, fine_level: int) -> bool:
        """Average local fine patches of ``fine_level`` with the structured kernel."""
        if (
            xp.get_backend() != "numpy"
            or not isinstance(data, np.ndarray)
            or data.dtype != np.float64
        ):
            return False
        if not self._structured_checked:
            self._structured_checked = True
            try:
                if _fast_restrict_means_kernel.selected() == "cpp":
                    self._structured_kernel = _fast_restrict_means_kernel.resolve()
            except Exception:  # noqa: BLE001 -- uniform row fallback
                self._structured_kernel = None
        if self._structured_kernel is None:
            return False
        if self._structured_boxes is None:
            _, boxes, levels, _, _, _ = _patch_meta(self._hierarchy)
            top = int(levels.max(initial=0))
            self._structured_boxes = (
                np.ascontiguousarray(levels, dtype=np.int64),
                np.ascontiguousarray(boxes.reshape(-1), dtype=np.int64),
                np.ascontiguousarray(self._offsets, dtype=np.int64),
                np.ascontiguousarray(ratio_table(self._hierarchy, top), dtype=np.int64),
            )
        levels, boxes_flat, offsets, ratios = self._structured_boxes
        valid = self._structured_count.get(fine_level)
        if valid is None:
            expected_remote = 0
            valid_flag = 1 <= fine_level < ratios.shape[0]
            boxes = boxes_flat.reshape(-1, 6)
            if valid_flag:
                r0, r1, r2 = (int(v) for v in ratios[fine_level])
                coarse_level = fine_level - 1
                for f in range(len(levels) - 1, -1, -1):
                    if levels[f] != fine_level or offsets[f] < 0:
                        continue
                    lo0, hi0, lo1, hi1, lo2, hi2 = (int(v) for v in boxes[f])
                    if (
                        (lo0 % r0)
                        or (hi0 % r0)
                        or (lo1 % r1)
                        or (hi1 % r1)
                        or (lo2 % r2)
                        or (hi2 % r2)
                    ):
                        valid_flag = False
                        break
                    u0, u1, u2 = lo0 // r0, lo1 // r1, lo2 // r2
                    v0, v1, v2 = hi0 // r0, hi1 // r1, hi2 // r2
                    c = -1
                    for k in range(len(levels)):
                        if levels[k] != coarse_level:
                            continue
                        cl0, ch0, cl1, ch1, cl2, ch2 = (int(v) for v in boxes[k])
                        if (
                            cl0 <= u0
                            and v0 <= ch0
                            and cl1 <= u1
                            and v1 <= ch1
                            and cl2 <= u2
                            and v2 <= ch2
                        ):
                            c = k
                            break
                    if c < 0:
                        valid_flag = False
                        break
                    rows = (v0 - u0) * (v1 - u1) * (v2 - u2)
                    if offsets[c] < 0:
                        expected_remote += rows
            valid = (expected_remote, valid_flag)
            self._structured_count[fine_level] = valid
        expected_remote, valid_flag = valid
        if not valid_flag:
            return False
        if means is None:
            if expected_remote:
                return False
            means_array = np.zeros(self._components, dtype=np.float64)
        else:
            if not isinstance(means, np.ndarray) or means.dtype != np.float64:
                return False
            if expected_remote and means.size != expected_remote * self._components:
                return False
            means_array = means
        try:
            self._structured_kernel(
                self._hierarchy.ndim,
                levels,
                boxes_flat,
                ratios,
                int(fine_level),
                int(self._spec["halo"]),
                offsets,
                data,
                means_array,
                self._components,
            )
        except Exception:  # noqa: BLE001 -- uniform row fallback
            self._structured_kernel = None
            return False
        return True

    def _average(
        self,
        target: Any,
        source: Any,
        gathered: list[Any] | None,
        *,
        whole: bool = True,
    ) -> None:
        """Write the averages of the rows ``gathered`` over ``source`` into ``target``.

        With ``whole`` straight into it where the rows are all its values, in order.
        """
        if gathered is None:
            return
        places, samples, weights, full = gathered
        if whole and self._uniform and full is None:
            full = bool(
                places.size
                and places[0] == 0
                and places[-1] == places.size - 1
                and np.array_equal(places, np.arange(places.size, dtype=places.dtype))
            )
            gathered[3] = full
        if (
            whole
            and self._uniform
            and full
            and target.size == places.size
            and _uniform_rows_into(target, source, samples)
        ):
            return
        average = _uniform_rows if self._uniform else _weighted_rows
        if self._components == 1:
            target[places] = average(source, samples, weights)
            return
        for c in range(self._components):
            target[c:][places] = average(source[c:], samples, weights)

    def execute(self, level: int | None = None, name: FieldLike | None = None) -> None:
        """Restrict onto every level, or onto ``level`` only from the next finer one.

        Collective over the hierarchy's communicator.
        """
        name = self._name if name is None else name
        if name is None:
            raise ValueError(
                "the schedule was built for an unregistered field: pass the field to restrict"
            )
        field = self._hierarchy._flats.get(name) or flat_field(self._hierarchy, name)
        data = field.data
        if self._direct is not None:
            if not self._direct:
                spec = self._spec
                _, meta_boxes, meta_levels, _, _, _ = _patch_meta(self._hierarchy)
                self._direct = _restriction_plan(
                    self._hierarchy.ndim,
                    meta_levels,
                    meta_boxes.reshape(-1),
                    ratio_table(self._hierarchy, int(meta_levels.max(initial=0))),
                    _padded(self._hierarchy.base_shape, 1),
                    _padded(
                        tuple(
                            int(on)
                            for on in staggering(
                                spec["centering"], self._hierarchy.ndim
                            )
                        ),
                        0,
                    ),
                    int(spec["halo"]),
                    self._offsets,
                )
            if self._restrict_apply is None:
                self._restrict_apply = _fast_restrict_kernel.resolve()
            self._restrict_apply(
                *self._direct,
                data,
                0 if level is None else level + 1,
                self._components,
            )
            return
        if not self._steps:
            return
        for fine_level, plan, (means, mean), local, (scratch, remote) in self._steps:
            if level is not None and fine_level != level + 1:
                continue
            if isinstance(local, _DeviceRows):
                local.launch(data, data, (field.name, field.name))
                continue
            structured = False
            if self._structured_ok and remote is None:
                structured = self._apply_structured(data, means, fine_level)
            if not structured:
                self._average(means, data, mean)
                self._average(data, data, local)
            if plan is not None:
                plan.execute([data, means], [data, scratch])
            self._average(data, scratch, remote, whole=False)
            if field.name is None and isinstance(plan, _FastIndexPlan):
                plan.forget()
