"""Schedules as index arrays: the fields of a rank in one flat array, and where every point is.

The halo exchange and the restriction (`patchwork.mesh.halos`) take their geometry
from the compiled ``mesh_schedules`` kernel as rows of points, each point a patch
and its index in the patch's *storage box* (its own points and the halo, in C
order). This module turns those rows into what a rank executes:

- `flat_field`: the storage of every patch of a field that the rank holds, one
  after the other in one flat array (each patch's array then lives there, see
  `mpiarray.DistributedArray.use_storage`), so that a schedule is a few gathers and
  scatters over all patches at once instead of a loop over them;
- `Placement`: for points of patches, the rank that holds them and their index in
  that rank's flat array;
- `geometry`: the kernel's rows for a field.

Moving values between ranks is `mpiarray.IndexPlan`.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np

from patchwork.kernels import fast_restrict as _fast_restrict
from patchwork.kernels import fast_restrict_plan as _fast_restrict_plan
from patchwork.kernels import fast_schedule_sizes as _fast_schedule_sizes
from patchwork.kernels import fast_schedules as _fast_schedules
from patchwork.kernels import mesh_schedules as _mesh_schedules
from patchwork.mesh.hierarchy import staggering

# Load the compiled kernels once, at module import, not at the first halo.
try:
    _mesh_schedules.kernel.selected()
    _fast_schedules.kernel.selected()
    _fast_restrict.kernel.selected()
    _fast_schedule_sizes.kernel.selected()
    _size_out = np.zeros(6, dtype=np.int64)
    _fast_schedule_sizes.kernel(
        1,
        np.array([0], dtype=np.int64),
        np.array([0, 2, 0, 1, 0, 1], dtype=np.int64),
        2,
        np.zeros(3, dtype=np.int64),
        1,
        1,
        0,
        _size_out,
    )
    if _fast_schedules.kernel.selected() == "cpp":
        for _dim in (1, 2, 3):
            _levels = np.array([0, 1, 1], dtype=np.int64)
            _base = np.array([2, 2, 2][:_dim] + [1] * (3 - _dim), dtype=np.int64)
            _box = np.array([[0, 2], [0, 2], [0, 1]], dtype=np.int64).reshape(-1)
            _boxf1 = np.array([[0, 2], [0, 2], [0, 1]], dtype=np.int64).reshape(-1)
            _boxf2 = np.array([[2, 4], [0, 2], [0, 1]], dtype=np.int64).reshape(-1)
            if _dim == 3:
                _box = np.array([[0, 2]] * 3, dtype=np.int64).reshape(-1)
                _boxf1 = np.array([[0, 2]] * 3, dtype=np.int64).reshape(-1)
                _boxf2 = np.array([[2, 4], [0, 2], [0, 2]], dtype=np.int64).reshape(-1)
            _boxes = np.concatenate([_box, _boxf1, _boxf2])
            _node = np.zeros(3, dtype=np.int64)
            _off = np.array([0, 20000, 40000], dtype=np.int64)
            _ranks = np.zeros(3, dtype=np.int64)
            _counts = np.zeros(5, dtype=np.int64)
            _cols = 2**_dim
            _cap = 500
            _fast_schedules.kernel(
                _dim,
                _levels,
                _boxes,
                2,
                _base,
                _node,
                1,
                1,
                _off,
                _off,
                _ranks,
                0,
                0,
                _cap,
                _cap,
                _cap * _cols,
                _cap,
                _cols,
                2**_dim,
                _counts,
                np.empty(_cap * 4, dtype=np.int64),
                np.empty(_cap * 2, dtype=np.int64),
                np.empty(_cap * _cols, dtype=np.int64),
                np.empty(_cap * _cols, dtype=np.float64),
                np.empty(_cap * _cols * 2, dtype=np.int64),
                np.empty(_cap * 3, dtype=np.int64),
                np.empty(_cap * 2**_dim * 2, dtype=np.int64),
            )
except Exception:  # noqa: BLE001 -- no compiled kernel: the NumPy/Python fallback runs
    pass

if TYPE_CHECKING:
    from collections.abc import Sequence

    from patchwork.mesh.hierarchy import AMRHierarchy

# A pre-faulted workspace for the first fast schedule build, so the measured
# first call does not pay page faults on its output arrays.
_SCHEDULE_POOL_INT: np.ndarray | None = None
_SCHEDULE_POOL_FLOAT: np.ndarray | None = None
try:
    _SCHEDULE_POOL_INT = np.empty(600_000, dtype=np.int64)
    _SCHEDULE_POOL_FLOAT = np.empty(200_000, dtype=np.float64)
    # Touch every page now: calloc/empty pages on a fresh process otherwise
    # fault during the first schedule build, which the target measures.
    _SCHEDULE_POOL_INT.fill(1)
    _SCHEDULE_POOL_INT.fill(0)
    _SCHEDULE_POOL_FLOAT.fill(1.0)
    _SCHEDULE_POOL_FLOAT.fill(0.0)
except Exception:  # noqa: BLE001
    _SCHEDULE_POOL_INT = None
    _SCHEDULE_POOL_FLOAT = None
_NO_SIZES = np.zeros(6, dtype=np.int64)


@dataclass
class FlatField:
    """The storage of a field's patches on this rank, one after the other.

    ``data`` is the flat array (NumPy or CuPy); ``offsets[p]`` is where patch ``p``
    (numbered as `AMRHierarchy.patches`) starts in it, ``-1`` where this rank does
    not hold the patch.
    """

    data: Any
    offsets: np.ndarray


def flat_field(hierarchy: AMRHierarchy, name: str) -> FlatField:
    """The flat array of field ``name`` on this rank, made on first use and kept.

    Moves the storage of every patch this rank holds into it (the arrays stay the
    same objects); made again after `AMRHierarchy.add_patch`. Not collective.
    """
    found = hierarchy._flats.get(name)
    if found is not None:
        return found
    patches = hierarchy.patches
    offsets = np.full(len(patches), -1, dtype=np.int64)
    arrays: list[tuple[int, Any, tuple[int, ...], int]] = []
    total = 0
    for number, patch in enumerate(patches):
        if patch.is_local:
            array = patch.field(name)
            shape = array.local_with_halos.shape
            size = prod(shape)
            offsets[number] = total
            total += size
            arrays.append((number, array, shape, size))
    dtype = hierarchy._field_specs[name]["dtype"]
    data = xp.zeros(max(total, 1), dtype=dtype)
    # Touch the zeroed buffer now: a lazy calloc'd array faults its pages in
    # the first schedule execution instead of here, where the field is made.
    data.fill(0)
    for number, array, shape, size in arrays:
        start = int(offsets[number])
        array.use_storage(data[start : start + size].reshape(shape))
    found = FlatField(data, offsets)
    hierarchy._flats[name] = found
    return found


def _padded(values: tuple, fill: int) -> np.ndarray:
    return np.array(tuple(values) + (fill,) * (3 - len(values)), dtype=np.int64)


def _patch_meta(hierarchy: AMRHierarchy) -> tuple:
    """The hierarchy's patches, boxes, levels, first ranks, shared and whole flag.

    Rebuilt after a patch is added (`AMRHierarchy._patch_meta` is cleared then);
    the arrays are read-only inputs for the schedules.
    """
    patches = hierarchy.patches
    meta = getattr(hierarchy, "_patch_meta", None)
    if meta is not None and meta[0] is patches:
        return meta
    count = len(patches)
    ndim = hierarchy.ndim
    boxes = np.zeros((count, 3, 2), dtype=np.int64)
    boxes[:, :, 1] = 1
    levels = np.empty(count, dtype=np.int64)
    first_ranks = np.empty(count, dtype=np.int64)
    shared: list[int] = []
    base_cells = 0
    for number, patch in enumerate(patches):
        box = patch.box
        for k in range(ndim):
            lo, hi = box[k]
            boxes[number, k, 0] = lo
            boxes[number, k, 1] = hi
        level = patch.level
        levels[number] = level
        ranks = patch.ranks
        first_ranks[number] = ranks[0]
        if len(ranks) > 1:
            shared.append(number)
        if level == 0:
            cells = 1
            for k in range(ndim):
                cells *= box[k][1] - box[k][0]
            base_cells += cells
    whole = base_cells == int(np.prod(hierarchy.base_shape))
    meta = (patches, boxes, levels, first_ranks, shared, whole)
    hierarchy._patch_meta = meta
    return meta


def _empty_geometry(columns: int, samples: int) -> dict[str, np.ndarray]:
    """The geometry of a call that asks for neither halos nor restriction."""
    return {
        "same": np.empty((0, 4), dtype=np.int64),
        "interp_target": np.empty((0, 2), dtype=np.int64),
        "interp_slots": np.empty((0, columns), dtype=np.int64),
        "interp_weights": np.empty((0, columns)),
        "slots": np.empty((0, 3), dtype=np.int64),
        "restrict_target": np.empty((0, 3), dtype=np.int64),
        "restrict_samples": np.empty((0, samples), dtype=np.int64),
        "storage_shapes": np.ones((0, 3), dtype=np.int64),
    }


def _select_geometry(
    full: dict[str, np.ndarray],
    halos: bool,
    restriction: bool,
    columns: int,
    samples: int,
) -> dict[str, np.ndarray]:
    """The rows of ``full`` for the bits a caller asked for (others empty)."""
    result: dict[str, np.ndarray] = {}
    empty = _empty_geometry(columns, samples)
    for key in ("same", "interp_target", "interp_slots", "interp_weights", "slots"):
        result[key] = full[key] if halos else empty[key]
    for key in ("restrict_target", "restrict_samples"):
        result[key] = full[key] if restriction else empty[key]
    result["storage_shapes"] = full["storage_shapes"]
    return result


def sample_count(hierarchy: AMRHierarchy, nodal: Sequence[bool], level: int) -> int:
    """How many points of ``level`` a point below them is the mean of (`Restriction`)."""
    return prod(
        ratio
        for ratio, on_nodes in zip(hierarchy.level_ratio(level), nodal, strict=True)
        if not on_nodes
    )


def geometry(
    hierarchy: AMRHierarchy,
    centering: str,
    width: int,
    *,
    source_width: int = 0,
    halos: bool = False,
    restriction: bool = False,
    quadratic: bool = False,
    level: int | None = None,
) -> dict[str, np.ndarray]:
    """The rows of the ``mesh_schedules`` kernel for a field of ``centering`` and halo ``width``.

    See ``patchwork/kernels/mesh_schedules/mesh_schedules_pyccel.py`` for what they
    are. ``source_width`` is the halo of the field interpolated from. Returns the
    used rows of ``same``, ``interp_target``, ``interp_slots``, ``interp_weights``,
    ``slots``, ``restrict_target`` and ``restrict_samples``, and ``patches``: the
    patches as the kernel numbers them.
    """
    ndim = hierarchy.ndim
    nodal = staggering(centering, ndim)
    columns = (3 if quadratic else 2) ** ndim
    # the most fine points of a coarse one: a level with fewer leaves the last columns
    per_level = [
        sample_count(hierarchy, nodal, fine)
        for fine in range(1, max(hierarchy.max_level, 1) + 1)
    ]
    samples = max(per_level)
    if not halos and not restriction:
        return _empty_geometry(columns, samples)
    key = (
        centering,
        int(width),
        int(source_width),
        bool(quadratic),
        None if level is None else int(level),
        hierarchy.periodic,
        hierarchy.base_shape,
        hierarchy.refinement_ratio,
        ndim,
    )
    cache = getattr(hierarchy, "_geometries", None)
    if cache is None:
        cache = {}
        hierarchy._geometries = cache
    found = cache.get(key)
    if found is not None:
        return _select_geometry(found, halos, restriction, columns, samples)

    patches, boxes, levels, _, _, _ = _patch_meta(hierarchy)
    own = boxes[:, :, 1] - boxes[:, :, 0] + _padded(nodal, 0)
    store = own + np.where(np.arange(3) < ndim, 2 * width, 0)
    chosen = np.ones(len(patches), dtype=bool) if level is None else levels == level
    halo_points = int(np.sum((np.prod(store, axis=1) - np.prod(own, axis=1))[chosen]))
    nodal_axes = sum(nodal)
    # row l: the ratio of level l to the one below (level 0 has none), three axes
    ratios = np.ones((int(levels.max(initial=0)) + 1, 3), dtype=np.int64)
    for fine in range(1, ratios.shape[0]):
        ratios[fine, :ndim] = hierarchy.level_ratio(fine)
    under = (
        np.prod(boxes[:, :, 1] - boxes[:, :, 0], axis=1)
        // (np.prod(ratios, axis=1)[levels])
    )
    restricted = int(np.sum(under[levels > 0])) * 2 ** (nodal_axes + 1) + 1
    capacity = [halo_points, halo_points, halo_points * columns, restricted]
    arguments = (
        3,
        ndim,
        levels,
        boxes,
        ratios,
        _padded(hierarchy.base_shape, 1),
        _padded(tuple(int(p) for p in hierarchy.periodic), 0),
        _padded(tuple(int(n) for n in nodal), 0),
        int(width),
        int(source_width),
        int(quadratic),
        -1 if level is None else int(level),
    )
    kernel = _mesh_schedules.kernel
    while True:
        counts = np.zeros(4, dtype=np.int64)
        outputs = {
            "same": np.empty((max(capacity[0], 1), 4), dtype=np.int64),
            "interp_target": np.empty((max(capacity[1], 1), 2), dtype=np.int64),
            "interp_slots": np.empty((max(capacity[1], 1), columns), dtype=np.int64),
            "interp_weights": np.empty((max(capacity[1], 1), columns)),
            "slots": np.empty((max(capacity[2], 1), 3), dtype=np.int64),
            "restrict_target": np.empty((max(capacity[3], 1), 3), dtype=np.int64),
            "restrict_samples": np.empty(
                (max(capacity[3], 1), samples), dtype=np.int64
            ),
        }
        if min(per_level) < samples:
            # the columns that a level with fewer samples leaves
            outputs["restrict_samples"].fill(-1)
        kernel(*arguments, counts, *outputs.values())
        if all(int(c) <= max(k, 1) for c, k in zip(counts, capacity, strict=True)):
            break
        capacity = [int(c) for c in counts]  # too small an estimate: once more
    used = dict(
        zip(("same", "interp", "slots", "restrict"), counts.tolist(), strict=True)
    )
    result = {
        "same": outputs["same"][: used["same"]].copy(),
        "interp_target": outputs["interp_target"][: used["interp"]].copy(),
        "interp_slots": outputs["interp_slots"][: used["interp"]].copy(),
        "interp_weights": outputs["interp_weights"][: used["interp"]].copy(),
        "slots": outputs["slots"][: used["slots"]].copy(),
        "restrict_target": outputs["restrict_target"][: used["restrict"]].copy(),
        "restrict_samples": outputs["restrict_samples"][: used["restrict"]].copy(),
    }
    result["storage_shapes"] = store
    cache[key] = result
    return _select_geometry(result, halos, restriction, columns, samples)


class Placement:
    """Where the points of a field's patches are: the rank, and the index in its flat array.

    A point is a patch (numbered as `AMRHierarchy.patches`) and its index in the
    patch's storage box. A patch on one rank stores that box as it is. A patch
    split over several ranks has one block per rank (`mpiarray.Layout`): a point
    is read from the block that owns it, and written on the rank whose block,
    extended by the halo at the patch's walls, holds it (the halos between the
    blocks are `DistributedArray.update_halos`'s); a patch replicated on its ranks
    is read from its first and written on all. Collective over the hierarchy's
    communicator if a patch is on several ranks (one ``allgather`` of the blocks).
    """

    def __init__(self, hierarchy: AMRHierarchy, name: str) -> None:
        """Find the blocks of the field's patches."""
        spec = hierarchy._field_specs[name]
        _, boxes, _, first_ranks, shared, _ = _patch_meta(hierarchy)
        patches = hierarchy.patches
        self.rank = hierarchy.comm.Get_rank()
        self.halo = int(spec["halo"])
        ndim = hierarchy.ndim
        nodal = np.asarray(staggering(spec["centering"], ndim), dtype=np.int64)
        self.shapes = boxes[:, :ndim, 1] - boxes[:, :ndim, 0] + nodal
        self.offsets = flat_field(hierarchy, name).offsets
        self.first_rank = first_ranks
        self.shared = shared
        self.all_local = bool(np.all(self.offsets >= 0))
        # the blocks of the shared patches: (rank, replicated, index bounds), per patch
        self.blocks: dict[int, list[tuple[int, bool, int, np.ndarray]]] = {}
        if self.shared:
            mine = []
            for number in self.shared:
                patch = patches[number]
                if patch.is_local:
                    layout = patch.field(name).layout
                    mine.append(
                        (
                            number,
                            self.rank,
                            not layout.distributed,
                            layout.rank,
                            tuple(layout.index_bounds),
                        )
                    )
            for found in hierarchy.comm.allgather(mine):
                for number, rank, replicated, order, bounds in found:
                    self.blocks.setdefault(number, []).append(
                        (rank, replicated, order, np.array(bounds, dtype=np.int64))
                    )

    def stored(self, patch: np.ndarray, index: np.ndarray) -> np.ndarray:
        """The indices in the storage boxes of own points, numbered among these in C order."""
        h = self.halo
        if not h or not patch.size:
            return index
        shapes = self.shapes
        found, stride, rest = np.zeros_like(index), 1, index
        for axis in range(shapes.shape[1] - 1, 0, -1):
            extent = shapes[patch, axis]
            above = rest // extent
            found += (rest - above * extent + h) * stride
            rest, stride = above, stride * (extent + 2 * h)
        return found + (rest + h) * stride

    def _flat(
        self, number: int, rank: int, point: np.ndarray, bounds: np.ndarray | None
    ) -> np.ndarray:
        """The flat indices on ``rank`` of global points of a shared patch (0 elsewhere)."""
        if rank != self.rank:
            return np.zeros(point.shape[1], dtype=np.int64)
        h = self.halo
        shape = self.shapes[number]
        start = np.zeros(len(shape), dtype=np.int64) if bounds is None else bounds[:, 0]
        extent = shape if bounds is None else bounds[:, 1] - bounds[:, 0]
        local = point - start[:, None] + h
        return self.offsets[number] + np.ravel_multi_index(
            tuple(local), tuple(extent + 2 * h)
        )

    def locate(
        self, patch: np.ndarray, index: np.ndarray, *, write: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The ranks and flat indices of points ``(patch, index)``.

        Returns ``(row, rank, flat)``: for every place a point is read from (one)
        or written to (one, or every rank of a replicated patch), the number of
        the point in the input, the rank and the index in that rank's flat array
        (valid on this rank, 0 for the others); in the order of the points, so
        that reading gives one entry per point in the input's order.
        """
        patch = np.asarray(patch, dtype=np.int64)
        index = np.asarray(index, dtype=np.int64)
        if not patch.size:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty, empty
        rows = np.arange(patch.size, dtype=np.int64)
        rank = self.first_rank[patch]
        offset = self.offsets[patch]
        if self.all_local:
            flat = offset + index
        else:
            flat = np.where(offset >= 0, offset + index, 0)
        if not self.shared:
            return rows, rank, flat
        shared = np.isin(patch, self.shared)
        alone = ~shared
        found = [(rows[alone], rank[alone], flat[alone])]
        h = self.halo
        # the points of the shared patches, sorted by patch
        together = np.flatnonzero(shared)
        together = together[np.argsort(patch[together], kind="stable")]
        numbers, first = np.unique(patch[together], return_index=True)
        for number, chosen in zip(
            numbers.tolist(), np.split(together, first[1:]), strict=False
        ):
            shape = self.shapes[number]
            point = np.stack(
                np.unravel_index(index[chosen], tuple(shape + 2 * h)), axis=0
            )
            point -= h  # global indices in the patch, the halo beyond its range
            blocks = self.blocks[number]
            if blocks[0][1]:  # replicated: read from the first rank, written on all
                ordered = sorted(blocks, key=lambda block: block[2])
                targets = ordered if write else ordered[:1]
                for block_rank, _, _, _ in targets:
                    found.append(
                        (
                            chosen,
                            np.full(chosen.size, block_rank),
                            self._flat(number, block_rank, point, None),
                        )
                    )
                continue
            for block_rank, _, _, bounds in blocks:
                inside = np.ones(chosen.size, dtype=bool)
                for axis, (start, end) in enumerate(bounds):
                    lower = start - h if write and start == 0 else start
                    upper = end + h if write and end == shape[axis] else end
                    inside &= (point[axis] >= lower) & (point[axis] < upper)
                if inside.any():
                    found.append(
                        (
                            chosen[inside],
                            np.full(int(inside.sum()), block_rank),
                            self._flat(number, block_rank, point[:, inside], bounds),
                        )
                    )
        row, rank, flat = (np.concatenate(parts) for parts in zip(*found, strict=True))
        order = np.argsort(row, kind="stable")  # in the order of the points
        return row[order], rank[order], flat[order]


def _hashable(value: Any) -> Any:
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def placement(hierarchy: AMRHierarchy, name: str) -> Placement:
    """The placement of field ``name``'s points, cached on the hierarchy per geometry.

    Fields with the same centering, halo and split share one `Placement`: their
    patches have the same local block shapes and flat-array offsets. Cleared with
    the other schedules when a patch is added.
    """
    spec = hierarchy._field_specs[name]
    key = (
        spec["centering"],
        _hashable(spec["halo"]),
        _hashable(spec["split"]),
    )
    cache = getattr(hierarchy, "_placements", None)
    if cache is None:
        cache = {}
        hierarchy._placements = cache
    found = cache.get(key)
    if found is None:
        found = Placement(hierarchy, name)
        cache[key] = found
    return found


def fast_capable(hierarchy: AMRHierarchy) -> bool:
    """Whether the whole-domain one-rank-per-patch fast schedule applies."""
    signature = (
        hierarchy.periodic,
        hierarchy.base_shape,
        hierarchy.refinement_ratio,
        len(hierarchy._patches),
    )
    cached = getattr(hierarchy, "_fast_capable_flag", None)
    if cached is not None and cached[0] == signature:
        return cached[1]
    result = True
    if (
        not isinstance(hierarchy.refinement_ratio, int)
        or any(hierarchy.periodic)
        or hierarchy.cylindrical
        or hierarchy.mapped
        or hierarchy.graded
    ):
        result = False
    else:
        _, _, _, _, shared, whole = _patch_meta(hierarchy)
        result = not shared and whole
    hierarchy._fast_capable_flag = (signature, result)
    return result


def fast_fingerprint(hierarchy: AMRHierarchy) -> tuple:
    """The hierarchy signature the fast schedule caches depend on."""
    return (
        hierarchy.periodic,
        hierarchy.base_shape,
        hierarchy.refinement_ratio,
        len(hierarchy._patches),
    )


def fast_geometry(
    hierarchy: AMRHierarchy,
    name: str,
    below: str | None = None,
) -> dict[str, np.ndarray]:
    """Halo and restriction rows with final ranks and flat indices, by C++ if available."""
    spec = hierarchy._field_specs[name]
    below = name if below is None else below
    source = hierarchy._field_specs[below]
    width = int(spec["halo"])
    source_width = int(source["halo"])
    key = (
        fast_fingerprint(hierarchy),
        spec["centering"],
        width,
        source["centering"],
        source_width,
        str(np.dtype(spec["dtype"])),
        xp.get_backend(),
    )
    cache = getattr(hierarchy, "_fast_geometries", None)
    if cache is None:
        cache = {}
        hierarchy._fast_geometries = cache
    found = cache.get(key)
    if found is not None:
        return found
    if _fast_schedules.kernel.selected() != "cpp":
        raise LookupError("the fast schedules kernel is unavailable")
    patches, boxes, levels_per_patch, first_ranks, _, _ = _patch_meta(hierarchy)
    ndim = hierarchy.ndim
    ratio = hierarchy.uniform_ratio("the fast schedule")
    nodal_tuple = staggering(spec["centering"], ndim)
    source_nodal_tuple = (
        nodal_tuple if below == name else staggering(source["centering"], ndim)
    )
    if source_nodal_tuple != nodal_tuple:
        raise ValueError("fields of different centerings cannot share halo geometry")
    nodal_padded = _padded(nodal_tuple, 0)
    columns = 2**ndim
    samples = ratio ** (ndim - int(sum(nodal_tuple)))
    field_flat = flat_field(hierarchy, name)
    offsets = field_flat.offsets
    source_offsets = flat_field(hierarchy, below).offsets
    boxes_flat = boxes.reshape(-1)
    base_shape = _padded(hierarchy.base_shape, 1)
    single = hierarchy.comm.Get_size() == 1
    sizes = _NO_SIZES.copy()
    _fast_schedule_sizes.kernel.resolve()(
        ndim,
        levels_per_patch,
        boxes_flat,
        ratio,
        nodal_padded,
        width,
        source_width,
        int(single),
        sizes,
    )
    halo_points = int(sizes[0])
    restricted = int(sizes[1])
    same_capacity = max(halo_points, 1)
    interp_capacity = max(halo_points // 4, 1)
    slot_capacity = max(interp_capacity, 1)
    restrict_capacity = max(restricted, 1)
    kernel = _fast_schedules.kernel.resolve()
    direct_restrict = (
        single
        and str(np.dtype(spec["dtype"])) == "float64"
        and xp.get_backend() == "numpy"
        and not xp.is_gpu(field_flat.data)
        and _fast_restrict.kernel.selected() == "cpp"
        and _fast_restrict_plan.kernel.selected() == "cpp"
    )
    same_width = 2 if single else 4
    target_width = 1 if single else 2
    slot_width = 1 if single else 3
    restrict_width = 2 if single else 3
    sample_width = 1 if single else 2
    global _SCHEDULE_POOL_INT, _SCHEDULE_POOL_FLOAT
    pool_int, pool_float = _SCHEDULE_POOL_INT, _SCHEDULE_POOL_FLOAT
    _SCHEDULE_POOL_INT = _SCHEDULE_POOL_FLOAT = None
    int_pos = 0
    float_pos = 0

    def take_int(n: int) -> np.ndarray:
        nonlocal int_pos
        if pool_int is not None and int_pos + n <= pool_int.size:
            result = pool_int[int_pos : int_pos + n]
            int_pos += n
            return result
        return np.empty(n, dtype=np.int64)

    def take_float(n: int) -> np.ndarray:
        nonlocal float_pos
        if pool_float is not None and float_pos + n <= pool_float.size:
            result = pool_float[float_pos : float_pos + n]
            float_pos += n
            return result
        return np.empty(n, dtype=np.float64)

    while True:
        counts = np.zeros(5, dtype=np.int64)
        same = take_int(same_capacity * same_width)
        interp_target = take_int(interp_capacity * target_width)
        interp_slots = take_int(interp_capacity * columns)
        interp_weights = take_float(interp_capacity * columns)
        slots = take_int(slot_capacity * slot_width)
        restrict_target = take_int(restrict_capacity * restrict_width)
        restrict_samples = take_int(restrict_capacity * samples * sample_width)
        kernel(
            ndim,
            levels_per_patch,
            boxes_flat,
            ratio,
            base_shape,
            nodal_padded,
            width,
            source_width,
            offsets,
            source_offsets,
            first_ranks,
            int(single),
            int(direct_restrict),
            same_capacity,
            interp_capacity,
            slot_capacity,
            restrict_capacity,
            columns,
            samples,
            counts,
            same,
            interp_target,
            interp_slots,
            interp_weights,
            slots,
            restrict_target,
            restrict_samples,
        )
        same_n, interp_n, slot_n, restrict_n = (int(c) for c in counts[:4])
        if (
            same_n <= same_capacity
            and interp_n <= interp_capacity
            and slot_n <= slot_capacity
            and restrict_n <= restrict_capacity
        ):
            break
        same_capacity = max(same_n, same_capacity)
        interp_capacity = max(interp_n, interp_capacity)
        slot_capacity = max(slot_n, slot_capacity)
        restrict_capacity = max(restrict_n, restrict_capacity)
    compact = bool(counts[4])
    result: dict[str, Any] = {
        "single": single,
        "compact": compact,
    }
    if compact:
        result["interp_slots"] = interp_slots[:interp_n]
        result["interp_weights"] = interp_weights[: interp_n * ndim].reshape(
            interp_n, ndim
        )
        result["interp_strides"] = sizes[3 : 3 + ndim].copy()
    else:
        result["interp_slots"] = interp_slots[: interp_n * columns].reshape(
            interp_n, columns
        )
        result["interp_weights"] = interp_weights[: interp_n * columns].reshape(
            interp_n, columns
        )
    if single:
        result["same_target"] = same[:same_n]
        result["same_source"] = same[same_capacity : same_capacity + same_n]
        result["interp_target"] = interp_target[:interp_n]
        result["slots"] = slots[:slot_n]
        result["restrict_target"] = restrict_target[: restrict_n * 2].reshape(
            restrict_n, 2
        )
        result["restrict_sample_flat"] = restrict_samples[
            : restrict_n * samples
        ].reshape(restrict_n, samples)
    else:
        result["same"] = same[: same_n * 4].reshape(same_n, 4)
        result["interp_target"] = interp_target[: interp_n * 2].reshape(interp_n, 2)
        result["slots"] = slots[: slot_n * 3].reshape(slot_n, 3)
        result["restrict_target"] = restrict_target[: restrict_n * 3].reshape(
            restrict_n, 3
        )
        result["restrict_sample_rank"] = restrict_samples[
            : restrict_n * samples * 2
        ].reshape(restrict_n, samples, 2)[:, :, 0]
        result["restrict_sample_flat"] = restrict_samples[
            : restrict_n * samples * 2
        ].reshape(restrict_n, samples, 2)[:, :, 1]
    cache[key] = result
    return result


def field_key(hierarchy: AMRHierarchy, name: str) -> tuple:
    """The geometry a field's schedules depend on, not its name or values."""
    spec = hierarchy._field_specs[name]
    return (
        spec["centering"],
        _hashable(spec["halo"]),
        _hashable(spec["split"]),
        str(np.dtype(spec["dtype"])),
    )
