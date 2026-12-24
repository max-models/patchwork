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
All transport is one ``Alltoallv`` per execution (`mpiarray.IndexPlan`) over the
hierarchy's communicator.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import mpiarray as mpa
import numpy as np
from methodcard import ConvergenceProblem, method

from patchwork.mesh.hierarchy import staggering

if TYPE_CHECKING:
    from collections.abc import Sequence

    from patchwork.mesh.hierarchy import AMRHierarchy, Patch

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


class _BoxIndex:
    """The boxes of one level in bins: which of them may overlap a query box.

    A bin is ``size`` points long per axis (the mean extent of the boxes), and
    holds the boxes that touch it, so that a query visits only the boxes near
    it: building the index and querying every box once is linear in the
    number of boxes, where testing every pair is quadratic.
    """

    def _keys(self, box: Box) -> itertools.product:
        return itertools.product(
            *(
                range(lo // size, (hi - 1) // size + 1)
                for (lo, hi), size in zip(box, self._size, strict=True)
            )
        )

    def __init__(self, boxes: list[Box]) -> None:
        self._boxes = boxes
        extents = np.array(
            [[hi - lo for lo, hi in box] for box in boxes], dtype=float
        ).reshape(len(boxes), -1)
        self._size = (
            tuple(max(1, int(np.ceil(m))) for m in extents.mean(axis=0))
            if boxes
            else ()
        )
        self._bins: dict[tuple[int, ...], list[int]] = {}
        for number, box in enumerate(boxes):
            for key in self._keys(box):
                self._bins.setdefault(key, []).append(number)

    def candidates(self, *boxes: Box) -> list[int]:
        """The numbers of the boxes that may overlap one of ``boxes``, in order."""
        found: set[int] = set()
        for box in boxes:
            if any(lo >= hi for lo, hi in box):
                continue
            for key in self._keys(box):
                found.update(self._bins.get(key, ()))
        return sorted(found)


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
        self.ratio = hierarchy.refinement_ratio
        self.periodic = hierarchy.periodic
        self._domains: dict[int, np.ndarray] = {}
        self._wholes: dict[int, bool] = {}
        self._indices: dict[int, tuple[tuple[Patch, ...], _BoxIndex]] = {}

    def own(self, patch: Patch) -> Box:
        """The patch's points as a half-open box of level indices."""
        return tuple(
            (lo, hi + on) for (lo, hi), on in zip(patch.box, self.nodal, strict=True)
        )

    def near(self, level: int, box: Box) -> list[Patch]:
        """The patches of ``level`` that may overlap ``box`` or one of its periodic images.

        In the order of `AMRHierarchy.patches_at_level`; overlaps still need
        `_overlap` (the index only rules out the patches far away).
        """
        if level not in self._indices:
            patches = self.hierarchy.patches_at_level(level)
            self._indices[level] = (
                patches,
                _BoxIndex([self.own(patch) for patch in patches]),
            )
        patches, index = self._indices[level]
        images = [_shift(box, tuple(-d for d in shift)) for shift in self.shifts(level)]
        return [patches[number] for number in index.candidates(*images)]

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
            scale = self.ratio**level
            cells = np.zeros(self.hierarchy.level_shape(level), dtype=bool)
            for patch in self.hierarchy.patches_at_level(0):
                cells[tuple(slice(lo * scale, hi * scale) for lo, hi in patch.box)] = (
                    True
                )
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
        if self.nodal[axis]:
            position = fine / self.ratio
        else:
            position = (fine + 0.5) / self.ratio - 0.5
        lower = np.floor(position).astype(np.int64)
        count = self.hierarchy.level_shape(level)[axis] + self.nodal[axis]
        if not self.periodic[axis] and count >= 2:
            lower = np.clip(lower, 0, count - 2)
        return lower, position - lower

    def quadratic_stencil(
        self, fine: np.ndarray, axis: int, level: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """The three coarse points around fine points along one axis, and their weights.

        ``level`` is the coarse level. Returns the first of the three coarse
        indices and the Lagrange weights of the three (one row per point), centred on
        the coarse point nearest each fine point (the lower one when half way).
        Next to a wall of a non-periodic axis the three points inside are taken
        (a one-sided stencil).
        """
        if self.nodal[axis]:
            position = fine / self.ratio
        else:
            position = (fine + 0.5) / self.ratio - 0.5
        lower = np.floor(position).astype(np.int64)
        first = np.where(position - lower <= 0.5, lower - 1, lower)
        count = self.hierarchy.level_shape(level)[axis] + self.nodal[axis]
        if not self.periodic[axis] and count >= 3:
            first = np.clip(first, 0, count - 3)
        return first, _lagrange(position - first)


def _coarse_buffer(
    hierarchy: AMRHierarchy,
    points: _Points,
    patch: Patch,
    field_of: Any,
    buffer_box: Box,
    dtype: Any,
    copies: list,
) -> tuple[Any, np.ndarray]:
    """A buffer on the patch's ranks for a box of the level below, and its copies.

    Appends to ``copies`` the copies of the coarse patches (across periodic
    faces too) into the buffer. Returns the buffer (``None`` where the patch is
    not held) and which of its points a coarse patch provides.
    """
    shape = tuple(hi - lo for lo, hi in buffer_box)
    available = np.zeros(shape, dtype=bool)
    buffer = (
        mpa.zeros(shape, dtype=dtype, split=None, comm=patch.comm)
        if patch.is_local
        else None
    )
    for coarse in points.near(patch.level - 1, buffer_box):
        coarse_origin = tuple(lo for lo, _ in points.own(coarse))
        for shift in points.shifts(patch.level - 1):
            part = _overlap(buffer_box, _shift(points.own(coarse), shift))
            if part is None:
                continue
            source = _shift(
                part,
                tuple(-d - o for d, o in zip(shift, coarse_origin, strict=True)),
            )
            target = _shift(part, tuple(-lo for lo, _ in buffer_box))
            copies.append((field_of(coarse), source, buffer, target))
            available[tuple(slice(s, e) for s, e in target)] = True
    return buffer, available


def _storage_index(
    array: Any, patch: Patch, index: tuple[np.ndarray, ...]
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Which level points ``index`` (one array per axis) of ``patch`` this rank stores, and where."""
    origin = tuple(lo for lo, _ in patch.box)
    layout = array.layout
    mine = np.ones(index[0].shape, dtype=bool)
    local = []
    for values, o, (b0, b1), h in zip(
        index, origin, layout.index_bounds, layout.halo, strict=True
    ):
        values = values - o
        mine &= (values >= b0 - h) & (values < b1 + h)
        local.append(values - b0 + h)
    return mine, tuple(values[mine] for values in local)


class _Bilinear:
    """Points of an array computed as weighted sums of points of a buffer.

    Two, four or eight of them (bilinear), or three, nine or 27 (quadratic).
    """

    def __init__(self, array: Any, index: tuple, buffer: Any, flat: Any, weights: Any):
        self.array, self.index, self.buffer = array, index, buffer
        self.flat, self.weights = flat, weights
        self._copies = xp.memory.DeviceCopies()

    def apply(self) -> None:
        source = self.buffer.local_with_halos
        index, flat, weights = self.index, self.flat, self.weights
        if xp.is_gpu(source):
            index, flat, weights = self._copies.get("schedule", (index, flat, weights))
        values = source.reshape(-1)[flat]
        self.array.local_with_halos[index] = (values * weights).sum(axis=1)


INTERPOLATIONS = ("bilinear", "quadratic")


def interpolate_from_below(
    hierarchy: AMRHierarchy,
    points: _Points,
    patch: Patch,
    field_of: Any,
    array: Any,
    index: tuple[np.ndarray, ...],
    dtype: Any,
    copies: list,
    interpolation: str = "bilinear",
) -> _Bilinear | None:
    """(Bi)linear or (bi)quadratic interpolation of the level below ``patch`` at its points ``index``.

    ``index`` holds the level indices of points of ``patch`` (own or halo), one array per axis,
    ``field_of(coarse)`` the array of a patch of the level below (``None``
    where this rank does not hold it) and ``array`` the patch's own array
    (``None`` likewise). Appends to ``copies`` the copies that bring the coarse
    values into a buffer on the patch's ranks; the weights leave out coarse
    points on no patch and are renormalised. ``interpolation="quadratic"``
    takes the tensor product of three coarse points per axis (`_lagrange`)
    where all of them are on a patch, and the bilinear weights elsewhere.
    Returns what to compute after the copies (see `apply_interpolations`) on
    the ranks that hold some of the points, else ``None``.
    """
    if not index[0].size:
        return None
    below = patch.level - 1
    stencils = [
        points.stencil(values, axis, below) for axis, values in enumerate(index)
    ]
    quadratic = interpolation == "quadratic"
    wide = (
        [
            points.quadratic_stencil(values, axis, below)
            for axis, values in enumerate(index)
        ]
        if quadratic
        else []
    )
    buffer_box = tuple(
        (int(lower.min()), int(lower.max()) + 2) for lower, _ in stencils
    )
    if quadratic:
        buffer_box = tuple(
            (min(lo, int(first.min())), max(hi, int(first.max()) + 3))
            for (lo, hi), (first, _) in zip(buffer_box, wide, strict=True)
        )
    shape = tuple(hi - lo for lo, hi in buffer_box)
    buffer, available = _coarse_buffer(
        hierarchy, points, patch, field_of, buffer_box, dtype, copies
    )
    # the two or four coarse points of every point, without the unavailable ones
    corners = []
    for corner in itertools.product((0, 1), repeat=len(index)):
        weight = np.ones(index[0].shape)
        at = []
        for (lower, fraction), upper, (first, _) in zip(
            stencils, corner, buffer_box, strict=True
        ):
            weight = weight * (fraction if upper else 1.0 - fraction)
            at.append(lower + upper - first)
        weight = np.where(available[tuple(at)], weight, 0.0)
        corners.append((np.ravel_multi_index(tuple(at), shape), weight))
    total = np.sum([weight for _, weight in corners], axis=0)
    keep = total > 0.0
    flat = np.stack([where for where, _ in corners], axis=1)
    weights = np.stack(
        [
            np.divide(weight, total, where=keep, out=np.zeros_like(weight))
            for _, weight in corners
        ],
        axis=1,
    )
    if quadratic:
        # the three points per axis where all of them are there, else the bilinear ones
        columns, products = [], []
        complete = np.ones(index[0].shape, dtype=bool)
        for point in itertools.product(range(3), repeat=len(index)):
            weight = np.ones(index[0].shape)
            at = []
            for (first, lagrange), k, (start, _) in zip(
                wide, point, buffer_box, strict=True
            ):
                weight = weight * lagrange[:, k]
                at.append(first + k - start)
            complete &= available[tuple(at)]
            columns.append(np.ravel_multi_index(tuple(at), shape))
            products.append(weight)
        padding = len(columns) - flat.shape[1]
        flat = np.where(
            complete[:, None],
            np.stack(columns, axis=1),
            np.pad(flat, ((0, 0), (0, padding))),
        )
        weights = np.where(
            complete[:, None],
            np.stack(products, axis=1),
            np.pad(weights, ((0, 0), (0, padding))),
        )
        keep |= complete
    if not keep.any() or array is None:
        return None
    mine, storage = _storage_index(
        array, patch, tuple(values[keep] for values in index)
    )
    if not mine.any():
        return None
    return _Bilinear(array, storage, buffer, flat[keep][mine], weights[keep][mine])


def _minmod(*values: np.ndarray) -> np.ndarray:
    """The value of smallest magnitude where all have one sign, else zero."""
    module = xp.get_array_module(*values)
    stacked = module.stack(values)
    same = module.all(stacked > 0, axis=0) | module.all(stacked < 0, axis=0)
    smallest = module.min(module.abs(stacked), axis=0)
    return module.where(same, module.sign(stacked[0]) * smallest, 0.0)


class _Conservative:
    """Fine cells as their coarse cell's value plus limited slopes (see below)."""

    def __init__(
        self,
        array: Any,
        index: tuple,
        buffer: Any,
        flat: Any,
        available: Any,
        offsets: Any,
    ):
        self.array, self.index, self.buffer = array, index, buffer
        self.flat, self.available, self.offsets = flat, available, offsets
        self._copies = xp.memory.DeviceCopies()

    def apply(self) -> None:
        source = self.buffer.local_with_halos
        module = xp.get_array_module(source)
        on_gpu = xp.is_gpu(source)
        schedule = (self.index, self.flat, self.available, self.offsets)
        if on_gpu:
            schedule = self._copies.get("schedule", schedule)
        index, flat, available, offsets = schedule
        values = source.reshape(-1)[flat]
        centre = values[:, 0]
        result = centre.copy()
        for axis in range(offsets.shape[1]):
            below, above = values[:, 1 + 2 * axis], values[:, 2 + 2 * axis]
            has_below = available[:, 2 * axis]
            has_above = available[:, 2 * axis + 1]
            up, down = above - centre, centre - below
            # monotonized central (MC) where both neighbours exist; flat where
            # one is missing, since a one-sided slope can undershoot (e.g. go
            # negative) on the side without a neighbour
            slope = module.where(
                has_below & has_above,
                _minmod(2.0 * up, 2.0 * down, 0.5 * (up + down)),
                0.0,
            )
            result += slope * offsets[:, axis]
        self.array.local_with_halos[index] = result


@method(
    equations={
        "fill": r"u_f = u_c + \sum_a \sigma_a\, \xi_a, \qquad \xi = \frac{(i \bmod r) + \frac12}{r} - \frac12",
        "slope": r"\sigma = \mathrm{minmod}\Big(2\Delta_+,\ 2\Delta_-,\ \tfrac12(\Delta_+ + \Delta_-)\Big), \qquad \sigma = 0 \text{ without both neighbours}",
        "radial_shift": r"\xi_r \to \xi_r - \frac{\Delta r \sum_k \xi_k^2}{r\, r_c} \quad (r\text{–}z)",
        "mean": r"\frac{\sum_{f \subset c} V_f u_f}{\sum_{f \subset c} V_f} = u_c",
    },
    assumptions=(
        "cell-centered fields; the volume-weighted mean of the fine cells of a coarse cell is its value",
        "no new extrema (a positive density stays positive); a linear field is reproduced away from walls",
    ),
    references=(
        "[van Leer, J. Comput. Phys. 23, 276 (1977)](https://doi.org/10.1016/0021-9991(77)90095-X): the monotonized central limiter",
    ),
)
def conservative_from_below(
    hierarchy: AMRHierarchy,
    points: _Points,
    patch: Patch,
    field_of: Any,
    array: Any,
    index: tuple[np.ndarray, ...],
    dtype: Any,
    copies: list,
) -> _Conservative | None:
    """Conservative interpolation of the level below at cells ``index`` of ``patch``.

    For cell-centered fields: each fine cell takes the value of the coarse
    cell it lies in plus a slope along each axis times its offset from that
    cell's centre. The slope is the monotonized central difference of the two
    coarse neighbours, and zero where one of them is missing (at a wall, or
    at the edge of the level below). So the fine cells of a coarse cell
    average to its value (weighted by their volumes in r–z, where the radial
    offsets are measured from the cell's volume-weighted centre), no new
    extrema appear (a positive density stays positive), and a linear field is
    reproduced away from walls (on a graded axis, where the coarse neighbours
    have the coarse cell's size: the slope is per coarse cell).
    Arguments and result as for `interpolate_from_below`.
    """
    if not index[0].size:
        return None
    ratio = points.ratio
    parent = [values // ratio for values in index]
    offsets = np.stack(
        [((values % ratio) + 0.5) / ratio - 0.5 for values in index], axis=1
    )
    if hierarchy.cylindrical:
        # In r–z the fine cells weigh with their radius: measure the radial
        # offsets from the volume-weighted centre of the coarse cell, so that the
        # volume-weighted mean of the fine cells is the coarse value.
        spacing = hierarchy.cell_sizes(patch.level - 1, 0, parent[0])
        radius = hierarchy._mid_radius(patch.level - 1, parent[0])
        squares = np.sum((((np.arange(ratio) + 0.5) / ratio) - 0.5) ** 2)
        offsets[:, 0] -= spacing * squares / (ratio * radius)
    elif hierarchy.mapped:
        # the fine cells weigh with their volumes: measure the offsets from the
        # volume-weighted centre of the coarse cell, so that the volume-weighted
        # mean of the fine cells is the coarse value.
        local = np.stack(
            np.meshgrid(*(np.arange(ratio),) * len(index), indexing="ij"), axis=-1
        ).reshape(-1, len(index))
        fine_index = tuple(
            np.asarray(parent[axis])[:, None] * ratio + local[None, :, axis]
            for axis in range(len(index))
        )
        volumes = hierarchy.cell_volumes(patch.level, *fine_index)
        steps = (local + 0.5) / ratio - 0.5
        offsets -= (volumes @ steps) / volumes.sum(axis=1, keepdims=True)
    buffer_box = tuple((int(p.min()) - 1, int(p.max()) + 2) for p in parent)
    shape = tuple(hi - lo for lo, hi in buffer_box)
    buffer, available = _coarse_buffer(
        hierarchy, points, patch, field_of, buffer_box, dtype, copies
    )
    centre = [p - first for p, (first, _) in zip(parent, buffer_box, strict=True)]
    # the coarse cell, then its neighbours below and above along each axis
    stencil = [tuple(centre)]
    for axis in range(len(index)):
        for step in (-1, 1):
            neighbour = list(centre)
            neighbour[axis] = neighbour[axis] + step
            stencil.append(tuple(neighbour))
    flat = np.stack([np.ravel_multi_index(at, shape) for at in stencil], axis=1)
    there = np.stack([available[at] for at in stencil], axis=1)
    keep = there[:, 0]  # a fine cell needs its coarse cell
    if not keep.any() or array is None:
        return None
    mine, storage = _storage_index(
        array, patch, tuple(values[keep] for values in index)
    )
    if not mine.any():
        return None
    return _Conservative(
        array,
        storage,
        buffer,
        flat[keep][mine],
        there[keep][mine][:, 1:],
        offsets[keep][mine],
    )


def apply_interpolations(interpolations: list) -> None:
    """Compute the interpolated points from their filled buffers."""
    for interpolation in interpolations:
        interpolation.apply()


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


@method(
    equations={
        "same_level": r"u_\mathrm{halo} = u \text{ of a patch of the same level (periodic images included)}",
        "position": r"X = \frac{i_f + \frac12}{r} - \frac12 \ \text{(cells)}, \qquad X = \frac{i_f}{r} \ \text{(nodes)}",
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
class HaloExchange:
    """Fill the halo of every patch of field ``name``; see the module docstring.

    The geometry comes from the compiled ``mesh_schedules`` kernel as rows of
    points (`patchwork.mesh.schedules`); the exchange works on the flat array of
    the field on each rank (`patchwork.mesh.schedules.flat_field`): the copies
    within a level are one gather and one scatter, the values of the level below
    one more gather, the interpolation one weighted sum. Between ranks the values
    travel in one ``Alltoallv`` (`mpiarray.IndexPlan`). Collective over the
    hierarchy's communicator, as is `execute`.
    """

    def __init__(
        self,
        hierarchy: AMRHierarchy,
        name: str,
        *,
        level: int | None = None,
        below: str | None = None,
        interpolation: str = "bilinear",
    ) -> None:
        """Find where every halo point comes from.

        With ``level``, only for the patches of that level; with ``below``,
        interpolating field ``below`` of the level below instead of ``name``.
        ``interpolation`` is ``"bilinear"`` (two coarse points per axis) or
        ``"quadratic"`` (three, `_lagrange`): the halo points no patch of the
        same level covers take it from the level below. The patch's own
        points, those it shares with the level below included, are not
        touched.
        """
        from patchwork.mesh.schedules import Placement, flat_field, geometry

        if interpolation not in INTERPOLATIONS:
            raise ValueError(
                f"interpolation must be one of {INTERPOLATIONS}, got {interpolation!r}"
            )
        spec = hierarchy._field_specs[name]
        below = name if below is None else below
        self._hierarchy = hierarchy
        self._name = name
        self._level = level
        self._width = int(spec["halo"])
        self._field = flat_field(hierarchy, name)
        self._source = flat_field(hierarchy, below)
        self._plan: Any = None
        self._interpolated: tuple | None = None
        self._scratch: Any = None
        if not self._width:
            return
        source_spec = hierarchy._field_specs[below]
        rows = geometry(
            hierarchy,
            spec["centering"],
            self._width,
            source_width=int(source_spec["halo"]),
            halos=True,
            quadratic=interpolation == "quadratic",
            level=level,
        )
        places = Placement(hierarchy, name)
        sources = places if below == name else Placement(hierarchy, below)
        comm = hierarchy.comm
        me = comm.Get_rank()
        # the copies within a level: from the block that has the point to every writer
        same = rows["same"]
        row, target_rank, target_flat = places.locate(
            same[:, 0], same[:, 1], write=True
        )
        _, source_rank, source_flat = places.locate(
            same[row, 2], same[row, 3], write=False
        )
        # the rows of the plan: (rank, array, flat index) read and written
        reads = [(source_rank, np.zeros_like(row), source_flat)]
        writes = [(target_rank, np.zeros_like(row), target_flat)]
        # the interpolated points: written on their rank from coarse values
        target = rows["interp_target"]
        row, rank, flat = places.locate(target[:, 0], target[:, 1], write=True)
        stencil = rows["interp_slots"][row]
        weights = rows["interp_weights"][row]
        mine = rank == me
        slots = rows["slots"]
        _, slot_rank, slot_flat = sources.locate(slots[:, 1], slots[:, 2], write=False)
        if comm.Get_size() == 1:
            # everything here: the interpolation reads the field below directly
            values = slot_flat[stencil[mine]]
        else:
            # every coarse value a rank needs, once, into its scratch array
            # one key per (rank, slot), sorted by rank, then slot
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
        self._plan = mpa.IndexPlan(
            *(np.concatenate(column) for column in zip(*reads, strict=True)),
            *(np.concatenate(column) for column in zip(*writes, strict=True)),
            comm=comm,
        )
        if mine.any():
            self._interpolated = (
                xp.asarray(flat[mine].astype(np.intp)),
                xp.asarray(values.astype(np.intp)),
                xp.asarray(weights[mine]),
            )
        # the halos between the blocks of a patch on several ranks
        self._shared = [
            patch
            for patch in hierarchy.local_patches
            if len(patch.ranks) > 1 and (level is None or patch.level == level)
        ]

    def execute(self) -> None:
        """Fill the halos. Collective over the hierarchy's communicator."""
        if self._plan is None:
            return
        data = self._field.data
        if self._scratch is None:
            self._plan.execute([data, self._source.data], [data])
            source = self._source.data
        else:
            self._plan.execute([data, self._source.data], [data, self._scratch])
            source = self._scratch
        if self._interpolated is not None:
            target, stencil, weights = self._interpolated
            data[target] = (source[stencil] * weights).sum(axis=1)
        for patch in self._shared:
            patch.field(self._name).update_halos()


def _numbered(ranks: np.ndarray) -> np.ndarray:
    """The place of every entry among the entries of its rank, in their order."""
    order = np.argsort(ranks, kind="stable")
    place = np.empty(ranks.size, dtype=np.int64)
    first = np.searchsorted(ranks[order], ranks[order], side="left")
    place[order] = np.arange(ranks.size) - first
    return place


def _gathered(
    target: np.ndarray, samples: np.ndarray, weights: np.ndarray
) -> tuple | None:
    """The targets, sample indices and weights of a weighted gather, on the device; None if empty."""
    if not target.size:
        return None
    return (
        xp.asarray(target.astype(np.intp)),
        xp.asarray(samples.astype(np.intp)),
        xp.asarray(weights),
    )


@method(
    equations={
        "cells": r"u_c = \frac{\sum_{f \subset c} V_f\, u_f}{\sum_{f \subset c} V_f}",
        "nodes": r"u_c = u_f \quad \text{at the coinciding fine node}",
        "faces_and_edges": r"u_c = \frac{1}{r^{k}} \sum_{f} u_f \quad \text{over the } r^k \text{ fine points that tile it along its } k \text{ cell axes}",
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
    the fine values of the others travel to it (one `mpiarray.IndexPlan` for both).
    Collective over the hierarchy's communicator, as is `execute`.
    """

    def __init__(self, hierarchy: AMRHierarchy, name: str) -> None:
        """Find the fine points of every coarse point under a finer patch."""
        from patchwork.mesh.schedules import Placement, flat_field, geometry

        spec = hierarchy._field_specs[name]
        self._field = flat_field(hierarchy, name)
        rows = geometry(
            hierarchy, spec["centering"], int(spec["halo"]), restriction=True
        )
        targets, samples = rows["restrict_target"], rows["restrict_samples"]
        patches = hierarchy.patches
        levels = np.array([patch.level for patch in patches], dtype=np.int64)
        # where coarse points are under several fine patches, the last one gives the value
        key = targets[:, 0] * (int(targets[:, 1].max(initial=0)) + 1) + targets[:, 1]
        _, last = np.unique(key[::-1], return_index=True)
        keep = np.sort(key.size - 1 - last)
        targets, samples = targets[keep], samples[keep]
        weights = np.full(samples.shape, 1.0 / max(samples.shape[1], 1))
        nodal = staggering(spec["centering"], hierarchy.ndim)
        if hierarchy.cylindrical and not nodal[0] and samples.size:
            # the fine cells of a coarse cell differ in their radius: volume weights
            fine = targets[:, 2]
            shapes = rows["storage_shapes"][fine]
            stride = np.prod(shapes[:, 1:], axis=1)
            first = np.array([patch.box[0][0] for patch in patches], dtype=np.int64)
            radial = (
                samples // stride[:, None] - int(spec["halo"]) + first[fine][:, None]
            )
            for level in np.unique(levels[fine]).tolist():
                chosen = levels[fine] == level
                volumes = hierarchy.cell_volumes(
                    level, radial[chosen], np.zeros(1, dtype=np.int64)
                )
                weights[chosen] = volumes / volumes.sum(axis=1, keepdims=True)
        elif hierarchy.mapped and not any(nodal) and samples.size:
            # the fine cells of a coarse cell differ in their volume: volume weights
            fine = targets[:, 2]
            halo = int(spec["halo"])
            for number in np.unique(fine).tolist():
                chosen = np.flatnonzero(fine == number)
                patch = patches[number]
                shape = tuple(rows["storage_shapes"][number][: hierarchy.ndim].tolist())
                at = np.unravel_index(samples[chosen], shape)
                index = tuple(
                    values - halo + patch.box[axis][0] for axis, values in enumerate(at)
                )
                volumes = hierarchy.cell_volumes(patch.level, *index)
                weights[chosen] = volumes / volumes.sum(axis=1, keepdims=True)
        places = Placement(hierarchy, name)
        comm = hierarchy.comm
        me = comm.Get_rank()
        self._steps: list[tuple] = []
        # one step per fine level, finest first: a level gets its finer values
        # before it gives them to the one below
        for level in sorted(np.unique(levels[targets[:, 2]]).tolist(), reverse=True):
            chosen = np.flatnonzero(levels[targets[:, 2]] == level)
            row, rank, flat = places.locate(
                targets[chosen, 0], targets[chosen, 1], write=True
            )
            mine = rank == me
            step_samples = samples[chosen][row]
            _, sample_rank, sample_flat = places.locate(
                np.repeat(targets[chosen, 2][row], samples.shape[1]),
                step_samples.reshape(-1),
                write=False,
            )
            weight = weights[chosen][row]
            width = samples.shape[1]
            flats = sample_flat.reshape(-1, width)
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
                plan = mpa.IndexPlan(
                    np.concatenate([mean_rank, ranks[split].reshape(-1)]),
                    np.concatenate([np.ones_like(mean_rank), np.zeros_like(place)]),
                    np.concatenate([mean_place, flats[split].reshape(-1)]),
                    np.concatenate([rank[sent], np.repeat(scratch_rank, width)]),
                    np.concatenate([np.zeros_like(mean_rank), np.ones_like(place)]),
                    np.concatenate([flat[sent], place]),
                    comm=comm,
                )
                averaged = mean_rank == me
                means = xp.zeros(max(int(averaged.sum()), 1), dtype=spec["dtype"])
                mean = _gathered(
                    mean_place[averaged], flats[sent][averaged], weight[sent][averaged]
                )
                ours = scratch_rank == me
                scratch = xp.zeros(max(int(ours.sum()) * width, 1), dtype=spec["dtype"])
                remote = _gathered(
                    flat[split][ours],
                    place.reshape(-1, width)[ours],
                    weight[split][ours],
                )
            local &= mine
            self._steps.append(
                (
                    level,
                    plan,
                    (means, mean),
                    _gathered(flat[local], flats[local], weight[local]),
                    (scratch, remote),
                )
            )

    def execute(self, level: int | None = None) -> None:
        """Restrict onto every level, or onto ``level`` only from the next finer one.

        Collective over the hierarchy's communicator.
        """
        data = self._field.data
        for fine_level, plan, (means, mean), local, (scratch, remote) in self._steps:
            if level is not None and fine_level != level + 1:
                continue
            for target, source, gathered in ((means, data, mean), (data, data, local)):
                if gathered is not None:
                    places, samples, weights = gathered
                    target[places] = (source[samples] * weights).sum(axis=1)
            if plan is not None:
                plan.execute([data, means], [data, scratch])
            if remote is not None:
                places, samples, weights = remote
                data[places] = (scratch[samples] * weights).sum(axis=1)
