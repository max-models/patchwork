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


def _weighted_sum(values: Any, weights: Any) -> Any:
    """The sum along the last axis of ``values * weights``, fast for a few columns.

    A matrix product with a vector of ones beats ``(values * weights).sum(axis=1)``
    by 3-5x for the four (2D) to eight (3D) stencil columns, in NumPy and CuPy alike.
    """
    module = xp.get_array_module(values, weights)
    ones = module.ones(values.shape[1], dtype=weights.dtype)
    return (values * weights) @ ones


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
            from patchwork.kernels.row_sum import kernel as row_sum

            result = np.empty(samples.shape[0], dtype=np.float64)
            if samples.shape[0]:
                row_sum(source, samples, weights, result)
            return result
        except Exception:  # noqa: BLE001 -- no compiled kernel: fall back
            pass
    return _weighted_sum(source[samples], weights)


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
        self._serial_copy: tuple | None = None
        self._interpolated: tuple | None = None
        self._scratch: Any = None
        self._fast_fill: Any = False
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
            # everything here: the copies are direct indices, the interpolation
            # reads the field below directly (no IndexPlan to build or execute)
            values = slot_flat[stencil[mine]]
            self._serial_copy = (
                xp.asarray(source_flat.astype(np.intp)),
                xp.asarray(target_flat.astype(np.intp)),
            )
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
        if comm.Get_size() != 1:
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
        data = self._field.data
        source = self._source.data
        if self._serial_copy is not None and not xp.is_gpu(data) and not self._shared:
            fast: Any = getattr(self, "_fast_fill", False)
            if fast is False:
                fast = None
                if isinstance(data, np.ndarray) and data.dtype == np.float64:
                    try:
                        from patchwork.kernels.halo_fill import kernel as fill

                        host: Any = fill.host_kernel.kernel
                        raw = host.get("cpp")
                        empty_i = np.empty(0, dtype=np.int64)
                        from_index, to_index = self._serial_copy
                        from_index = np.ascontiguousarray(from_index, dtype=np.int64)
                        to_index = np.ascontiguousarray(to_index, dtype=np.int64)
                        if self._interpolated is None:
                            target = empty_i
                            stencil = np.empty((0, 1), dtype=np.int64)
                            weights = np.empty((0, 1), dtype=np.float64)
                        else:
                            target, stencil, weights = self._interpolated
                            target = np.ascontiguousarray(target, dtype=np.int64)
                            stencil = np.ascontiguousarray(stencil, dtype=np.int64)
                            weights = np.ascontiguousarray(weights, dtype=np.float64)
                        fast = (raw, from_index, to_index, target, stencil, weights)
                    except Exception:  # noqa: BLE001 -- use the general path
                        fast = None
                self._fast_fill = fast
            if fast is not None:
                raw, from_index, to_index, target, stencil, weights = fast
                raw(
                    data,
                    source,
                    from_index,
                    to_index,
                    target,
                    stencil,
                    weights,
                )
                for patch in self._shared:
                    patch.field(self._name).update_halos()
                return
        if self._serial_copy is not None:
            from_index, to_index = self._serial_copy
            if from_index.size:
                data[to_index] = data[from_index]
        elif self._plan is not None:
            if self._scratch is None:
                self._plan.execute([data, self._source.data], [data])
            else:
                self._plan.execute([data, self._source.data], [data, self._scratch])
                source = self._scratch
        else:
            return
        if self._interpolated is not None:
            target, stencil, weights = self._interpolated
            data[target] = _weighted_rows(source, stencil, weights)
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
        self._fast_restrict: Any = False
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
        if level is None and isinstance(data, np.ndarray) and data.dtype == np.float64:
            fast: Any = getattr(self, "_fast_restrict", False)
            if fast is False:
                fast = None
                try:
                    parts = []
                    offsets = [0]
                    width = None
                    for _, plan, (means, _), local, (_, remote) in self._steps:
                        if plan is not None or means is not None or remote is not None:
                            parts = None
                            break
                        if local is not None:
                            places, samples, weights = local
                            parts.append(
                                (
                                    places,
                                    samples,
                                    weights,
                                )
                            )
                            width = samples.shape[1]
                            offsets.append(offsets[-1] + places.size)
                        else:
                            offsets.append(offsets[-1])
                    if parts is not None:
                        if parts:
                            places = np.ascontiguousarray(
                                np.concatenate([p for p, _, _ in parts]), dtype=np.int64
                            )
                            samples = np.ascontiguousarray(
                                np.concatenate([s for _, s, _ in parts]), dtype=np.int64
                            )
                            weights = np.ascontiguousarray(
                                np.concatenate([w for _, _, w in parts]),
                                dtype=np.float64,
                            )
                        elif width is not None:
                            places = np.empty(0, dtype=np.int64)
                            samples = np.empty((0, width), dtype=np.int64)
                            weights = np.empty((0, width), dtype=np.float64)
                        else:
                            places = np.empty(0, dtype=np.int64)
                            samples = np.empty((0, 1), dtype=np.int64)
                            weights = np.empty((0, 1), dtype=np.float64)
                        from patchwork.kernels.restrict_fill import kernel as fill

                        host: Any = fill.host_kernel.kernel
                        raw = host.get("cpp")
                        fast = (
                            raw,
                            places,
                            samples,
                            weights,
                            np.asarray(offsets, dtype=np.int64),
                        )
                except Exception:  # noqa: BLE001 -- use the general path
                    fast = None
                self._fast_restrict = fast
            if fast is not None:
                raw, places, samples, weights, offsets = fast
                raw(data, places, samples, weights, offsets)
                return
        for fine_level, plan, (means, mean), local, (scratch, remote) in self._steps:
            if level is not None and fine_level != level + 1:
                continue
            for target, source, gathered in ((means, data, mean), (data, data, local)):
                if gathered is not None:
                    places, samples, weights = gathered
                    target[places] = _weighted_rows(source, samples, weights)
            if plan is not None:
                plan.execute([data, means], [data, scratch])
            if remote is not None:
                places, samples, weights = remote
                data[places] = _weighted_rows(scratch, samples, weights)
