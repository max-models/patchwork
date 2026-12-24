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

from patchwork.kernels import mesh_schedules as _mesh_schedules
from patchwork.mesh.hierarchy import staggering

# Load the compiled kernel once, at module import, not at the first halo.
try:
    _mesh_schedules.kernel.selected()
except Exception:  # noqa: BLE001 -- no compiled kernel: the NumPy/Python fallback runs
    pass

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import AMRHierarchy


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
    arrays: list[tuple[int, Any, Any, tuple[int, ...], int]] = []
    total = 0
    for number, patch in enumerate(patches):
        if patch.is_local:
            array = patch.field(name)
            storage = array.local_with_halos
            shape = storage.shape
            size = prod(shape)
            offsets[number] = total
            total += size
            arrays.append((number, array, storage, shape, size))
    dtype = hierarchy._field_specs[name]["dtype"]
    data = xp.zeros(max(total, 1), dtype=dtype)
    for number, array, storage, shape, size in arrays:
        start = int(offsets[number])
        view = data[start : start + size].reshape(shape)
        view[...] = storage
        array._data = view
        array._halo_buffers.clear()
    found = FlatField(data, offsets)
    hierarchy._flats[name] = found
    return found


def _padded(values: tuple, fill: int) -> np.ndarray:
    return np.array(tuple(values) + (fill,) * (3 - len(values)), dtype=np.int64)


def _patch_meta(hierarchy: AMRHierarchy) -> tuple:
    """The hierarchy's patches, boxes, levels, first ranks and shared patches, kept.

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
    if count:
        boxes[:, :ndim] = np.asarray(
            [patch.box for patch in patches], dtype=np.int64
        ).reshape(count, ndim, 2)
    levels = np.fromiter(
        (patch.level for patch in patches), dtype=np.int64, count=count
    )
    first_ranks = np.fromiter(
        (patch.ranks[0] for patch in patches), dtype=np.int64, count=count
    )
    shared = [number for number, patch in enumerate(patches) if len(patch.ranks) > 1]
    meta = (patches, boxes, levels, first_ranks, shared)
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
    ratio = hierarchy.refinement_ratio
    samples = ratio ** (ndim - sum(nodal))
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

    patches, boxes, levels, _, _ = _patch_meta(hierarchy)
    own = boxes[:, :, 1] - boxes[:, :, 0] + _padded(nodal, 0)
    store = own + np.where(np.arange(3) < ndim, 2 * width, 0)
    chosen = np.ones(len(patches), dtype=bool) if level is None else levels == level
    halo_points = int(np.sum((np.prod(store, axis=1) - np.prod(own, axis=1))[chosen]))
    nodal_axes = sum(nodal)
    under = np.prod(boxes[:, :, 1] - boxes[:, :, 0], axis=1) // ratio**ndim
    restricted = int(np.sum(under[levels > 0])) * 2 ** (nodal_axes + 1) + 1
    capacity = [halo_points, halo_points, halo_points * columns, restricted]
    arguments = (
        3,
        ndim,
        levels,
        boxes,
        ratio,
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
        _, boxes, _, first_ranks, shared = _patch_meta(hierarchy)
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
