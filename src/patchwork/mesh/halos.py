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
hierarchy's communicator. On one rank, whole-domain non-periodic hierarchies run
the compiled flat-buffer path (`fast_schedules`/`fast_halo_apply`/`fast_restrict`)
with one kernel call for the halo fill and one for the restriction; the row-based
Python/NumPy path remains the fallback when the compiled kernels are unavailable.
"""

from __future__ import annotations

import itertools
from math import prod
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import mpiarray as mpa
import numpy as np
from methodcard import ConvergenceProblem, method

from patchwork.kernels.fast_halo_apply import kernel as _fast_halo_apply_kernel
from patchwork.kernels.fast_restrict import kernel as _fast_restrict_kernel
from patchwork.kernels.row_sum import kernel as _row_sum_kernel
from patchwork.mesh.hierarchy import staggering
from patchwork.mesh.schedules import (
    _padded,
    _patch_meta,
    fast_capable,
    fast_geometry,
    flat_field,
    geometry,
    placement,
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

# Load and warm the direct restriction kernel once, with the module.
try:
    _fast_restrict_kernel.selected()
    _restrict_data = np.zeros(16, dtype=np.float64)
    _restrict_levels = np.array([0, 1], dtype=np.int64)
    _restrict_boxes = np.array([0, 2, 0, 1, 0, 1, 0, 4, 0, 1, 0, 1], dtype=np.int64)
    _fast_restrict_kernel(
        1,
        _restrict_levels,
        _restrict_boxes,
        2,
        np.array([2, 1, 1], dtype=np.int64),
        np.zeros(3, dtype=np.int64),
        1,
        np.array([0, 8], dtype=np.int64),
        _restrict_data,
        0,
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
            result = np.empty(samples.shape[0], dtype=np.float64)
            if samples.shape[0]:
                _row_sum_kernel(source, samples, weights, result)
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
class _FastIndexPlan:
    """A rank-local index transport plan built without MPI collectives.

    The fast schedule rows are identical on every rank and in the same order,
    so the send and receive sides already agree and no consistency collective
    is needed at build time. Execution is one ``Alltoallv``, like
    ``mpiarray.IndexPlan``, but the plan is only the rows this rank reads or
    writes.
    """

    @staticmethod
    def _groups(
        arrays: np.ndarray, indices: np.ndarray, places: np.ndarray
    ) -> list[tuple[int, Any, Any]]:
        groups = []
        for number in np.unique(arrays).tolist():
            chosen = np.flatnonzero(arrays == number)
            groups.append(
                (
                    int(number),
                    xp.asarray(indices[chosen].astype(np.intp)),
                    xp.asarray(places[chosen].astype(np.intp)),
                )
            )
        return groups

    @classmethod
    def _side(
        cls,
        partner: np.ndarray,
        arrays: np.ndarray,
        indices: np.ndarray,
        size: int,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[int, Any, Any]]]:
        counts = np.bincount(partner, minlength=size).astype(np.int64)
        offsets = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
        if partner.size == 0:
            return counts, offsets, []
        order = np.argsort(partner, kind="stable")
        places = np.empty(partner.size, dtype=np.int64)
        places[order] = np.arange(partner.size, dtype=np.int64)
        return counts, offsets, cls._groups(arrays, indices, places)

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
    ) -> None:
        self._comm = comm
        self._size = comm.Get_size()
        me = comm.Get_rank()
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
        local = (sr == me) & (tr == me)
        self._local = self._pairs(sa[local], si[local], ta[local], ti[local])
        send = (sr == me) & (tr != me)
        self._send_counts, self._send_offsets, self._send_groups = self._side(
            tr[send], sa[send], si[send], self._size
        )
        receive = (tr == me) & (sr != me)
        self._receive_counts, self._receive_offsets, self._receive_groups = self._side(
            sr[receive], ta[receive], ti[receive], self._size
        )

    @staticmethod
    def _flat(array: Any, kind: str, number: int) -> Any:
        if not array.flags.c_contiguous:
            raise ValueError(f"{kind} array {number} is not C-contiguous")
        return array.reshape(-1)

    def execute(self, sources: Sequence[Any], targets: Sequence[Any]) -> None:
        """Move the elements from ``sources`` into ``targets``."""
        flat_sources = [
            self._flat(array, "source", number) for number, array in enumerate(sources)
        ]
        flat_targets = [
            self._flat(array, "target", number) for number, array in enumerate(targets)
        ]
        local = [
            (
                target,
                target_index,
                flat_sources[source][source_index],
            )
            for source, target, source_index, target_index in self._local
        ]
        receive = None
        if self._size > 1:
            dtype = (flat_sources or flat_targets)[0].dtype
            send = xp.empty(int(self._send_counts.sum()), dtype=dtype)
            for number, index, place in self._send_groups:
                send[place] = flat_sources[number][index]
            receive = xp.empty(int(self._receive_counts.sum()), dtype=dtype)
            if xp.mpi.get_mpi_cuda_aware() is None:
                xp.mpi.set_mpi_cuda_aware(False)
            receiving = xp.mpi.mpi_buffer(receive, send=False, recv=True)
            with xp.mpi.mpi_buffer(send) as sendbuf, receiving as recvbuf:
                self._comm.Alltoallv(
                    [sendbuf, (self._send_counts, self._send_offsets)],
                    [recvbuf, (self._receive_counts, self._receive_offsets)],
                )
        for target, target_index, values in local:
            flat_targets[target][target_index] = values
        if receive is not None:
            for number, index, place in self._receive_groups:
                flat_targets[number][index] = receive[place]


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
        if interpolation not in INTERPOLATIONS:
            raise ValueError(
                f"interpolation must be one of {INTERPOLATIONS}, got {interpolation!r}"
            )
        spec = hierarchy._field_specs[name]
        below_name = name if below is None else below
        source_spec = hierarchy._field_specs[below_name]
        self._hierarchy = hierarchy
        self._name = name
        self._below = below_name
        self._level = level
        self._width = int(spec["halo"])
        self._plan: Any = None
        self._serial_copy: tuple | None = None
        self._copy_count = 0
        self._interpolated: tuple | None = None
        self._compact: tuple | None = None
        self._fill_mode: str | None = None
        self._host_execution = False
        self._copy_scratch: np.ndarray | None = None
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
        self._shared: list[Any] = []
        if not self._width:
            return
        comm = hierarchy.comm
        me = comm.Get_rank()
        rows = None
        if fast_capable(hierarchy) and level is None and interpolation == "bilinear":
            try:
                rows = fast_geometry(hierarchy, name, below_name)
            except Exception:  # noqa: BLE001 -- no compiled fast kernel: general path
                rows = None
        if rows is not None:
            same = rows.get("same")
            stencil = rows["interp_slots"]
            weights = rows["interp_weights"]
            if rows["single"]:
                host = xp.get_backend() == "numpy"
                same_source = rows["same_source"]
                same_target = rows["same_target"]
                self._serial_copy = (
                    (same_source, same_target)
                    if host
                    else (xp.asarray(same_source), xp.asarray(same_target))
                )
                self._copy_count = int(same_target.size)
                target = rows["interp_target"]
                if rows.get("compact"):
                    self._compact = (
                        (
                            target,
                            rows["interp_slots"],
                            rows["interp_weights"],
                            rows["interp_strides"],
                        )
                        if host
                        else (
                            xp.asarray(target),
                            xp.asarray(rows["interp_slots"]),
                            xp.asarray(rows["interp_weights"]),
                            rows["interp_strides"],
                        )
                    )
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
                if host:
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
                return
            assert same is not None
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
            ours = needed_rank == me
            values = place[ours][
                np.searchsorted(needed_slot[ours], stencil[mine].reshape(-1))
            ].reshape(stencil[mine].shape)
            self._scratch = xp.zeros(max(int(ours.sum()), 1), dtype=spec["dtype"])
            if comm.Get_size() != 1:
                # Local copies are direct index writes; only cross-rank rows go
                # through the MPI plan, which keeps the plan build small.
                same_source_rank = same[:, 2]
                same_target_rank = same[:, 0]
                same_local = (same_source_rank == me) & (same_target_rank == me)
                if same_local.any():
                    self._local_same = (
                        same[same_local, 1].copy(),
                        same[same_local, 3].copy(),
                    )
                same_rows = ~same_local & (
                    (same_source_rank == me) | (same_target_rank == me)
                )
                slot_source_rank = slot_rank[needed_slot]
                slot_local = (slot_source_rank == me) & (needed_rank == me)
                if slot_local.any():
                    self._local_slots = (
                        place[slot_local].copy(),
                        slot_flat[needed_slot][slot_local].copy(),
                    )
                slot_rows = ~slot_local & (
                    (slot_source_rank == me) | (needed_rank == me)
                )
                count = int(same_rows.sum() + slot_rows.sum())
                source_rank = np.empty(count, dtype=np.int64)
                source_array = np.empty(count, dtype=np.int64)
                source_index = np.empty(count, dtype=np.int64)
                target_rank = np.empty(count, dtype=np.int64)
                target_array = np.empty(count, dtype=np.int64)
                target_index = np.empty(count, dtype=np.int64)
                cut = int(same_rows.sum())
                source_rank[:cut] = same_source_rank[same_rows]
                source_array[:cut] = 0
                source_index[:cut] = same[same_rows, 3]
                target_rank[:cut] = same_target_rank[same_rows]
                target_array[:cut] = 0
                target_index[:cut] = same[same_rows, 1]
                source_rank[cut:] = slot_source_rank[slot_rows]
                source_array[cut:] = 1
                source_index[cut:] = slot_flat[needed_slot][slot_rows]
                target_rank[cut:] = needed_rank[slot_rows]
                target_array[cut:] = 1
                target_index[cut:] = place[slot_rows]
                self._plan = _FastIndexPlan(
                    source_rank,
                    source_array,
                    source_index,
                    target_rank,
                    target_array,
                    target_index,
                    comm=comm,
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
            self._serial_copy = (
                xp.asarray(source_flat.astype(np.intp)),
                xp.asarray(target_flat.astype(np.intp)),
            )
            self._copy_count = int(source_flat.size)
            self._host_execution = host
            if host:
                self._apply_kernel = _fast_halo_apply_kernel.resolve()
                if self._copy_count:
                    self._copy_scratch = _halo_scratch(self._copy_count)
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
            if self._serial_copy is not None:
                self._fill_mode = "rows"
        self._shared = [
            patch
            for patch in hierarchy.local_patches
            if len(patch.ranks) > 1 and (level is None or patch.level == level)
        ]

    def execute(self, name: str | None = None, below: str | None = None) -> None:
        """Fill the halos. Collective over the hierarchy's communicator."""
        field_name = self._name if name is None else name
        source_name = self._below if below is None else below
        flats = self._hierarchy._flats
        flat = flats.get(field_name)
        data = (
            flat.data
            if flat is not None
            else flat_field(self._hierarchy, field_name).data
        )
        if source_name == field_name:
            source = data
        else:
            flat = flats.get(source_name)
            source = (
                flat.data
                if flat is not None
                else flat_field(self._hierarchy, source_name).data
            )
        applied_fill = False
        if (
            self._fill_mode is not None
            and self._host_execution
            and data.dtype == np.float64
            and source.dtype == np.float64
        ):
            copy_to = copy_from = _NO_INDEX
            copy_count = 0
            if self._serial_copy is not None:
                from_index, to_index = self._serial_copy
                copy_from, copy_to = from_index, to_index
                copy_count = self._copy_count
            scratch = (
                self._copy_scratch if self._copy_scratch is not None else _NO_SCRATCH
            )
            try:
                if self._fill_mode == "compact":
                    self._apply_kernel(
                        self._fill_ndim,
                        source,
                        self._fill_target,
                        self._fill_base,
                        self._fill_fractions,
                        self._fill_strides,
                        _NO_INDEX,
                        _NO_FLOAT,
                        0,
                        copy_to,
                        copy_from,
                        copy_count,
                        1,
                        scratch,
                        data,
                    )
                else:
                    self._apply_kernel(
                        0,
                        source,
                        self._fill_target,
                        _NO_INDEX,
                        _NO_FLOAT,
                        _NO_INDEX,
                        self._fill_slots,
                        self._fill_weights,
                        self._fill_columns,
                        copy_to,
                        copy_from,
                        copy_count,
                        0,
                        scratch,
                        data,
                    )
                applied_fill = True
            except Exception:  # noqa: BLE001 -- no compiled kernel: fallback
                applied_fill = False
        if applied_fill:
            if self._shared:
                for patch in self._shared:
                    patch.field(field_name).update_halos()
            return
        if self._serial_copy is not None:
            from_index, to_index = self._serial_copy
            if from_index.size:
                data[to_index] = data[from_index]
        elif self._plan is not None:
            if self._local_same is not None:
                to_index, from_index = self._local_same
                data[to_index] = data[from_index]
            if self._local_slots is not None:
                to_index, from_index = self._local_slots
                self._scratch[to_index] = source[from_index]
            if self._scratch is None:
                self._plan.execute([data, source], [data])
            else:
                self._plan.execute([data, source], [data, self._scratch])
                source = self._scratch
        elif self._compact is None and self._interpolated is None:
            return
        if not applied_fill and self._interpolated is not None:
            target, stencil, weights = self._interpolated
            data[target] = _weighted_rows(source, stencil, weights)
        if not applied_fill and self._compact is not None:
            target, base, fractions, strides = self._compact
            if target.size:
                ndim = int(fractions.shape[1])
                columns = 1 << ndim
                offsets = []
                for mask in range(columns):
                    offset = 0
                    for axis in range(ndim):
                        if (mask >> (ndim - 1 - axis)) & 1:
                            offset += int(strides[axis])
                    offsets.append(offset)
                stencil = (
                    base[:, None]
                    + xp.asarray(np.asarray(offsets, dtype=np.intp))[None, :]
                )
                weight_parts = []
                for mask in range(columns):
                    part = None
                    for axis in range(ndim):
                        fraction = fractions[:, axis]
                        bit = (mask >> (ndim - 1 - axis)) & 1
                        factor = fraction if bit else 1.0 - fraction
                        part = factor if part is None else part * factor
                    weight_parts.append(part)
                weights = xp.stack(weight_parts, axis=1)
                data[target] = _weighted_rows(source, stencil, weights)
        for patch in self._shared:
            patch.field(field_name).update_halos()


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
    target = target if target.dtype == np.intp else target.astype(np.intp)
    samples = samples if samples.dtype == np.intp else samples.astype(np.intp)
    if xp.get_backend() == "numpy":
        return target, samples, weights
    return xp.asarray(target), xp.asarray(samples), xp.asarray(weights)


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
        spec = hierarchy._field_specs[name]
        self._hierarchy = hierarchy
        self._name = name
        self._steps: list[tuple] = []
        self._direct: tuple | None = None
        if hierarchy.max_level == 0:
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
        ):
            self._direct = ()
            self._restrict_apply = _fast_restrict_kernel.resolve()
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
        if rows is not None and rows.get("restrict_direct"):
            _, meta_boxes, meta_levels, _, _, _ = _patch_meta(hierarchy)
            self._direct = (
                hierarchy.ndim,
                meta_levels,
                meta_boxes.reshape(-1),
                hierarchy.refinement_ratio,
                _padded(hierarchy.base_shape, 1),
                _padded(
                    tuple(
                        int(on) for on in staggering(spec["centering"], hierarchy.ndim)
                    ),
                    0,
                ),
                int(spec["halo"]),
                flat_field(hierarchy, name).offsets,
            )
            return
        if rows is not None and rows["single"]:
            targets = rows["restrict_target"]
            sample_flat = rows["restrict_sample_flat"]
            width = sample_flat.shape[1]
            weights = _uniform_weights(sample_flat.shape, 1.0 / max(width, 1))
            level_column = targets[:, 1]
            if level_column.size and np.all(level_column == level_column[0]):
                level_list = [int(level_column[0])]
            else:
                level_list = sorted(np.unique(level_column).tolist(), reverse=True)
            for level in level_list:
                if level_list == [int(level_column[0])] if level_column.size else False:
                    chosen = slice(None)
                else:
                    chosen = np.flatnonzero(level_column == level)
                local = _gathered(
                    targets[chosen, 0], sample_flat[chosen], weights[chosen]
                )
                self._steps.append((level, None, (None, None), local, (None, None)))
            return
        use_fast = rows is not None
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
            weights = _uniform_weights((targets.shape[0], width), 1.0 / max(width, 1))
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
            weights = np.full(samples.shape, 1.0 / max(samples.shape[1], 1))
            nodal = staggering(spec["centering"], hierarchy.ndim)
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
                    chosen = levels[fine] == level
                    volumes = hierarchy.cell_volumes(
                        level, radial[chosen], np.zeros(1, dtype=np.int64)
                    )
                    weights[chosen] = volumes / volumes.sum(axis=1, keepdims=True)
            elif hierarchy.mapped and not any(nodal) and samples.size:
                fine = targets[:, 2]
                halo = int(spec["halo"])
                for number in np.unique(fine).tolist():
                    chosen = np.flatnonzero(fine == number)
                    patch = patches[number]
                    shape = tuple(
                        geom["storage_shapes"][number][: hierarchy.ndim].tolist()
                    )
                    at = np.unravel_index(samples[chosen], shape)
                    index = tuple(
                        values - halo + patch.box[axis][0]
                        for axis, values in enumerate(at)
                    )
                    volumes = hierarchy.cell_volumes(patch.level, *index)
                    weights[chosen] = volumes / volumes.sum(axis=1, keepdims=True)
            places = placement(hierarchy, name)
        fast = use_fast
        if fast:
            target_levels = targets[:, 2]
        else:
            width = samples.shape[1]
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
                    local = _gathered(
                        flat,
                        sample_flat[chosen],
                        weights[chosen],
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
                step_samples = samples[chosen][row]
                _, sample_rank, sample_flat_old = places.locate(
                    np.repeat(targets[chosen, 2][row], samples.shape[1]),
                    step_samples.reshape(-1),
                    write=False,
                )
                weight = weights[chosen][row]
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
                mine_rows = (read_rank == me) | (write_rank == me)
                plan_class = _FastIndexPlan if fast else mpa.IndexPlan
                plan = plan_class(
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

    def execute(self, level: int | None = None, name: str | None = None) -> None:
        """Restrict onto every level, or onto ``level`` only from the next finer one.

        Collective over the hierarchy's communicator.
        """
        if self._direct is not None:
            field_name = self._name if name is None else name
            flat = self._hierarchy._flats.get(field_name)
            data = (
                flat.data
                if flat is not None
                else flat_field(self._hierarchy, field_name).data
            )
            if not self._direct:
                spec = self._hierarchy._field_specs[self._name]
                _, meta_boxes, meta_levels, _, _, _ = _patch_meta(self._hierarchy)
                self._direct = (
                    self._hierarchy.ndim,
                    meta_levels,
                    meta_boxes.reshape(-1),
                    self._hierarchy.refinement_ratio,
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
                    flat_field(self._hierarchy, self._name).offsets,
                )
            ndim, levels, boxes_flat, ratio, base_shape, nodal, width, offsets = (
                self._direct
            )
            self._restrict_apply(
                ndim,
                levels,
                boxes_flat,
                ratio,
                base_shape,
                nodal,
                width,
                offsets,
                data,
                0 if level is None else level + 1,
            )
            return
        if not self._steps:
            return
        field_name = self._name if name is None else name
        data = flat_field(self._hierarchy, field_name).data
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
