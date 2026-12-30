"""Block-structured adaptive mesh hierarchy and mpiarray-backed patch fields."""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import mpiarray as mpa
import numpy as np
import scope_profiler as sp
from maybempi import MPI
from methodcard import Rule, method

from patchwork._profiling import PROFILE_TAGS, markers, rank_cells
from patchwork.maps.mapping import (
    CoordinateMap,
    cell_measures,
    face_measures,
    map_of,
)
from patchwork.mesh.box_index import BoxIndex
from patchwork.mesh.ratios import (
    Ratio,
    normalized_ratio,
    powers_of_two,
    ratio_of_level,
    scale_of_level,
)

if TYPE_CHECKING:
    import os
    from collections.abc import Callable, Iterator, Mapping, Sequence

    import xarray as xr
    from mpiarray import DistributedArray

    from patchwork.fields.field import Field
    from patchwork.maps.fast_inverse import FastInverse
    from patchwork.mesh.line import Line
    from patchwork.mesh.schedules import FieldLike, HierarchyStorage

#: A half-open box of cells, ``((i_lower, i_upper),)`` in 1D and
#: ``((i_lower, i_upper), (j_lower, j_upper))`` in 2D.
IndexBox = tuple[tuple[int, int], ...]
PhysicalBounds = tuple[tuple[float, float], ...]

#: The numbers of dimensions a hierarchy may have.
DIMENSIONS = (1, 2, 3)

#: The float64 dtype of the compiled 2D fast paths.
_FLOAT64 = np.dtype(np.float64)

#: The geometries of a hierarchy: a Cartesian plane ``(x, y)``, or the
#: axisymmetric ``(r, z)`` plane of a body of revolution (``"cylindrical"``).
GEOMETRIES = ("cartesian", "cylindrical")

#: Where the values of a field sit: the cell centres, the nodes (cell corners), the faces
#: normal to an axis or the edges along one (`staggering`).
CENTERINGS = (
    "cell",
    "node",
    "x-face",
    "y-face",
    "z-face",
    "x-edge",
    "y-edge",
    "z-edge",
)


def staggering(centering: str, ndim: int) -> tuple[bool, ...]:
    """Whether the points of a field of ``centering`` are nodes along each axis.

    ``False`` along an axis: the points sit at the cell centres of that axis.
    A cell-centered field is ``False`` along every axis, a node-centered one
    ``True``; an ``x``-face is a node along ``x`` and a cell centre along the
    others, an ``x``-edge the opposite. In 2D the ``z``-edges are the nodes and
    the ``x``-edges the ``y``-faces; in 1D the ``x``-faces are the nodes and the
    ``x``-edges the cells. A patch of ``n`` cells along an axis holds ``n + 1``
    points along it where they are nodes, ``n`` where they are cell centres.
    """
    if centering not in CENTERINGS:
        raise ValueError(f"centering must be one of {CENTERINGS}, got {centering!r}")
    if centering in ("cell", "node"):
        return (centering == "node",) * ndim
    kind = centering[2:]
    axis = "xyz".index(centering[0])
    if kind == "face":
        if axis >= ndim:
            raise ValueError(f"a {ndim}D hierarchy has no {centering}s")
        return tuple(a == axis for a in range(ndim))
    if axis >= ndim and ndim != 2:
        raise ValueError(f"a {ndim}D hierarchy has no {centering}s")
    return tuple(a != axis for a in range(ndim))


def _cell_key_capacity(cells: Sequence[int], patches: int) -> int:
    """Return how many cell keys a hierarchy of `patches` patches can address.

    The largest key `cell_key` gives is one less: a patch index below `patches`
    times the finest-lattice cell count along each axis.
    """
    return int(patches) * math.prod(int(cell) for cell in cells)


def _check_cell_key_range(cells: Sequence[int], patches: int) -> None:
    """Refuse a hierarchy whose packed cell keys do not fit in int64.

    Parameters
    ----------
    cells : sequence of int
        Finest-lattice cell counts along the three axes.
    patches : int
        Number of patches.

    Raises:
    ------
    OverflowError
        If the largest key, ``patches * cells[0] * cells[1] * cells[2] - 1``, is
        above ``2**63 - 1``.
    """
    if _cell_key_capacity(cells, patches) > np.iinfo(np.int64).max + 1:
        raise OverflowError(
            f"cell_key: {patches} patches on "
            f"{tuple(int(cell) for cell in cells)} finest cells need keys "
            "beyond int64"
        )


def _box(value: Sequence[Sequence[int]], ndim: int = 2) -> IndexBox:
    """Normalize and validate a half-open integer box of ``ndim`` axes."""
    if len(value) != ndim or any(len(axis) != 2 for axis in value):
        expected = ", ".join(f"({a}_lower, {a}_upper)" for a in "ij"[:ndim])
        raise ValueError(f"a patch box must be ({expected},)")
    result = tuple((int(axis[0]), int(axis[1])) for axis in value)
    if any(lo < 0 or hi <= lo for lo, hi in result):
        raise ValueError(
            f"patch bounds must be non-empty and non-negative, got {result}"
        )
    if any(int(axis[0]) != axis[0] or int(axis[1]) != axis[1] for axis in value):
        raise ValueError("patch bounds must be integers")
    return result  # type: ignore[return-value]


def _shared_cells(a: IndexBox, b: IndexBox) -> int:
    """Number of cells two half-open boxes have in common."""
    count = 1
    for (x0, x1), (y0, y1) in zip(a, b, strict=True):
        count *= max(min(x1, y1) - max(x0, y0), 0)
    return count


def _overlap(a: IndexBox, b: IndexBox) -> bool:
    """Return whether two half-open boxes overlap in their interiors."""
    return all(
        max(x0, y0) < min(x1, y1) for (x0, x1), (y0, y1) in zip(a, b, strict=True)
    )


def _refine_box(box: IndexBox, ratio: Sequence[int]) -> IndexBox:
    """The cells of ``box`` on the level above, ``ratio`` (one per axis) times finer.

    Proved in ``verification/index_box.dfy`` (``Refine``): coarsening the result gives
    ``box`` back, it is aligned to the level below, and it has the product of the
    ratios times the cells.
    """
    return tuple((lo * r, hi * r) for (lo, hi), r in zip(box, ratio, strict=True))


def _coarsen_box(box: IndexBox, ratio: Sequence[int]) -> IndexBox:
    """The cells of the level below under ``box``, by floor division of its bounds.

    Exact for a box aligned to the level below, as every fine patch is: refining the
    result then gives ``box`` back (``Coarsen`` in ``verification/index_box.dfy``).
    """
    return tuple((lo // r, hi // r) for (lo, hi), r in zip(box, ratio, strict=True))


def _device_rows(flat: Sequence[Any]) -> Any:
    """Equally long device arrays as the rows of one: a view if they are rows of a matrix."""
    width = flat[0].size
    if len(flat) == 1:
        return flat[0].reshape(1, width)
    base = flat[0].base
    if base is not None and base.flags.c_contiguous and base.dtype == flat[0].dtype:
        # one allocation, known by its address
        same = all(
            array.base is not None
            and array.base.data.ptr == base.data.ptr
            and array.dtype == base.dtype
            and array.flags.c_contiguous
            for array in flat
        )
        starts = [(a.data.ptr - base.data.ptr) // base.dtype.itemsize for a in flat]
        step = starts[1] - starts[0]
        if (
            same
            and step >= width
            and base.size % step == 0
            and starts[0] % step + width <= step
            and all(b - a == step for a, b in itertools.pairwise(starts))
        ):
            row, first = divmod(starts[0], step)
            matrix = base.reshape(-1, step)
            return matrix[row : row + len(flat), first : first + width]
    return xp.get_array_module(*flat).stack(flat)


def field_blocks(
    hierarchy: AMRHierarchy, name: FieldLike
) -> dict[int, tuple[list[tuple[int, IndexBox]], bool]]:
    """Which block of field ``name`` every rank holds, by patch number (collective).

    For each patch (index in `AMRHierarchy.patches`): the ranks of the hierarchy's
    communicator that hold a part of it, each with its block ``((a0, a1), (b0, b1))`` in
    the patch's own indices, and whether the field is replicated (every rank of a patch
    on several ranks holds all of it). A component axis is not in the blocks.
    """
    from patchwork.mesh.schedules import point_layout

    mine = []
    rank = hierarchy.comm.Get_rank()
    for number, patch in enumerate(hierarchy.patches):
        if patch.is_local:
            bounds = tuple(point_layout(hierarchy, name, patch).index_bounds)
            mine.append((number, rank, bounds))
    table: dict[int, list[tuple[int, IndexBox]]] = {}
    for part in hierarchy.comm.allgather(mine):
        for number, holder, bounds in part:
            table.setdefault(number, []).append((holder, bounds))
    result = {}
    for number in range(len(hierarchy.patches)):
        members = sorted(table[number])
        replicated = len(members) > 1 and all(
            bounds == members[0][1] for _, bounds in members
        )
        result[number] = (members, replicated)
    return result


def _grid_meta(hierarchy: AMRHierarchy) -> tuple[np.ndarray, np.ndarray]:
    """The boxes ``(n, 4)`` and levels ``(n,)`` of the hierarchy's patches, kept."""
    cached = getattr(hierarchy, "_fast_transfer_meta", None)
    patches = hierarchy.patches
    if cached is not None and cached[2] == len(patches):
        return cached[0], cached[1]
    count = len(patches)
    boxes = np.empty((count, 4), dtype=np.int64)
    levels = np.empty(count, dtype=np.int64)
    for number, patch in enumerate(patches):
        (x0, x1), (y0, y1) = patch.box
        boxes[number] = (x0, x1, y0, y1)
        levels[number] = patch.level
    hierarchy._fast_transfer_meta = (boxes, levels, count)  # type: ignore[attr-defined]
    return boxes, levels


def _fast_field_halo_2d(hierarchy: AMRHierarchy, name: str) -> tuple[int, int]:
    """The cell storage halo of a 2D field, from a local patch when there is one."""
    fast_halos = getattr(hierarchy, "_fast_halos", None)
    if fast_halos is not None:
        found = fast_halos.get(name)
        if found is not None:
            return found
    for patch in hierarchy.patches:
        if patch.is_local:
            halo = patch.field(name).layout.halo
            pair = (int(halo[0]), int(halo[1]))
            if fast_halos is None:
                fast_halos = {}
                hierarchy._fast_halos = fast_halos
            fast_halos[name] = pair
            return pair
    halo = hierarchy._field_specs[name]["halo"]
    if isinstance(halo, int):
        pair = (halo, halo)
    else:
        pair = (int(halo[0]), int(halo[1]))
    if fast_halos is None:
        fast_halos = {}
        hierarchy._fast_halos = fast_halos
    fast_halos[name] = pair
    return pair


def _fast_dist_meta_2d(
    hierarchy: AMRHierarchy, name: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any, Any]:
    """The boxes, levels and offsets of one 2D field ordered by owning rank.

    The local flat storage of the hierarchy concatenates the patches of each rank
    in patch order, so ordering all patches by (owner rank, patch) makes each
    rank's storage one contiguous block. The halo and storage sizes are computed
    from the patch shapes and the field's halo.
    """
    cache = getattr(hierarchy, "_fast_dist_meta", None)
    if cache is not None:
        found = cache.get(name)
        if found is not None:
            return found
    patches = hierarchy.patches
    count = len(patches)
    boxes, levels = _grid_meta(hierarchy)
    hx, hy = _fast_field_halo_2d(hierarchy, name)
    owners = np.empty(count, dtype=np.int64)
    sizes = np.empty(count, dtype=np.int64)
    for number, patch in enumerate(patches):
        owners[number] = patch.ranks[0]
        nx, ny = patch.shape
        sizes[number] = (nx + 2 * hx) * (ny + 2 * hy)
    order = np.argsort(owners, kind="stable")
    dboxes = boxes[order]
    dlevels = levels[order]
    dsizes = sizes[order]
    doffsets = np.cumsum(dsizes) - dsizes
    chunks = [0] * hierarchy.comm.Get_size()
    for owner, size in zip(owners.tolist(), sizes.tolist(), strict=True):
        chunks[owner] += size
    starts = []
    running = 0
    for chunk in chunks:
        starts.append(running)
        running += chunk
    meta = (dboxes, dlevels, doffsets, chunks, starts)
    if cache is None:
        cache = {}
        hierarchy._fast_dist_meta = cache
    cache[name] = meta
    return meta


#: Scratch buffers of the distributed 2D transfer, by role and size (bounded).
_TRANSFER_SCRATCH: dict[tuple[str, int], np.ndarray] = {}


def _transfer_scratch(role: str, size: int, *, zero: bool) -> np.ndarray:
    """A reusable transfer buffer; ``old`` buffers need not be zeroed."""
    key = (role, size)
    cached = _TRANSFER_SCRATCH.get(key)
    if cached is None:
        if len(_TRANSFER_SCRATCH) >= 8:
            _TRANSFER_SCRATCH.clear()
        cached = np.zeros(max(size, 1), dtype=np.float64)
        _TRANSFER_SCRATCH[key] = cached
    elif zero:
        cached.fill(0.0)
    return cached if size else cached[:0]


def host_copies(source: Any, target: Any) -> tuple[Any, Any]:
    """``source`` and an array to fill for ``target``, both on the host.

    Arrays on the host are returned themselves. For a ``target`` on the device the second
    is a new array of zeros: `to_target` copies it there once it is filled.
    """
    filled = np.zeros(target.shape, target.dtype) if xp.is_gpu(target) else target
    return xp.to_numpy(source), filled


def to_target(filled: np.ndarray, target: Any) -> None:
    """Copy what `host_copies` gave for ``target`` into it, if that is on the device."""
    if filled is not target:
        target[...] = xp.to_cupy(filled)


def each_component(
    source: np.ndarray,
    target: np.ndarray,
    components: int,
    move: Callable[[np.ndarray, np.ndarray], None],
) -> None:
    """Call ``move(source, target)`` for every component of two flat arrays on the host.

    A field with several components is handed over as scalar copies of each, which the
    compiled transfer of cells takes; the values written are copied back.
    """
    if components == 1:
        move(source, target)
        return
    for component in range(components):
        part = slice(component, None, components)
        filled = target[part].copy()
        move(source[part].copy(), filled)
        target[part] = filled


_FLAT_FIELD: Any = None


def _transfer_distributed_2d(
    old: AMRHierarchy,
    new: AMRHierarchy,
    names: Sequence[str],
    raw: Any,
) -> bool:
    """Move 2D cell-centered float64 fields between single-rank patches over MPI."""
    comm = old.comm
    rank = comm.Get_rank()
    old_cache = getattr(old, "_fast_dist_meta", None)
    new_cache = new._fast_dist_meta
    old_halos = getattr(old, "_fast_halos", None)
    new_halos = new._fast_halos
    old_flats = old._flats
    new_flats = new._flats
    from patchwork.mesh.transfer import transfer_ratios

    base_x, base_y = int(new.base_shape[0]), int(new.base_shape[1])
    for name in names:
        old_flat = old_flats.get(name)
        if old_flat is None:
            old_flat = _FLAT_FIELD(old, name)
        new_flat = new_flats[name]
        old_data, new_data = host_copies(old_flat.data, new_flat.data)
        old_meta = None if old_cache is None else old_cache.get(name)
        if old_meta is None:
            old_meta = _fast_dist_meta_2d(old, name)
        new_meta = new_cache.get(name)
        if new_meta is None:
            new_meta = _fast_dist_meta_2d(new, name)
        old_chunks = old_meta[3]
        new_chunks = new_meta[3]
        components = new_flat.components
        if (
            old_data.size != max(old_chunks[rank], 1) * components
            or new_data.size != max(new_chunks[rank], 1) * components
        ):
            return False
        old_halo = None if old_halos is None else old_halos.get(name)
        if old_halo is None:
            old_halo = _fast_field_halo_2d(old, name)
        new_halo = None if new_halos is None else new_halos.get(name)
        if new_halo is None:
            new_halo = _fast_field_halo_2d(new, name)

        def move(
            source: np.ndarray,
            target: np.ndarray,
            old_meta: tuple = old_meta,
            new_meta: tuple = new_meta,
            old_halo: tuple = old_halo,
            new_halo: tuple = new_halo,
        ) -> None:
            old_boxes, old_levels, old_offsets, old_chunks, old_starts = old_meta
            new_boxes, new_levels, new_offsets, new_chunks, new_starts = new_meta
            ratios = transfer_ratios(new, int(new_levels.max(initial=0)))
            total_old = int(sum(old_chunks))
            old_full = _transfer_scratch("old", total_old, zero=False)
            comm.Allgatherv(
                source[: old_chunks[rank]],
                [old_full, old_chunks, old_starts, MPI.DOUBLE],
            )
            total_new = int(sum(new_chunks))
            new_full = _transfer_scratch("new", total_new, zero=True)
            raw(
                old_full,
                new_full,
                old_boxes,
                old_levels,
                old_offsets,
                old_halo[0],
                old_halo[1],
                new_boxes,
                new_levels,
                new_offsets,
                new_halo[0],
                new_halo[1],
                base_x,
                base_y,
                ratios,
            )
            begin = new_starts[rank]
            end = begin + new_chunks[rank]
            if end > begin:
                target[:] = new_full[begin:end]
            else:
                target.fill(0.0)

        each_component(old_data, new_data, components, move)
        to_target(new_data, new_flat.data)
    return True


#: The compiled transfer kernel of the single-rank 2D fast regrid, loaded on first use.
_FAST_TRANSFER_KERNEL: Any = None


#: The flat-field helpers and the regrid helpers, imported on first use (they import us).
_FLAT_CLASS: Any = None
_COMBINE_TAGS: Any = None
_COMBINE_TAGS_WORDS: Any = None
_NEW_BOXES: Any = None
_NEW_BOXES_KERNEL: Any = None
_NEW_BOXES_RAW: Any = None
_REBUILD_META: Any = None
_QUADTREE_BOXES: Any = None
#: The compiled deposit kernels without the found patch output (2D and 3D), loaded on first use.
_FAST_DEPOSIT_KERNELS: Any = None

#: The placements a hierarchy takes by name (besides a function of the patch).
_PLACEMENTS = ("all", "balanced", "morton", "hilbert")

#: The points `AMRHierarchy.locate` takes at once: more are located a part at a time.
LOCATE_CHUNK = 2**20

#: Tag of the messages that carry a gathered patch field to another rank.
_GATHER_TAG = 7311


def _limits_in(lower: float, upper: float, dtype: Any) -> tuple[Any, Any, Any]:
    """``[lower, upper)`` in the type ``dtype`` (float64 for integers): first, end and last.

    The smallest number at or above ``lower``, the smallest at or above ``upper`` and the
    largest below ``upper``. A bound that float32 does not hold is rounded up, so that a
    comparison with them gives what one with the bounds in float64 does.
    """
    kind = np.dtype(dtype).type if np.issubdtype(dtype, np.floating) else np.float64

    def at_least(bound: float) -> Any:
        value = kind(bound)
        return value if float(value) >= bound else np.nextafter(value, kind(np.inf))

    end = at_least(upper)
    return at_least(lower), end, np.nextafter(end, kind(-np.inf))


def _built_in(shape: Any) -> bool:
    """Whether ``shape`` is one of patchwork's built-in splines (degree 1 to 3)."""
    from patchwork.fields.splines import SPLINES

    return any(shape is built for degree, built in SPLINES.items() if 1 <= degree <= 3)


def _share_time(
    times: dict, patches: Sequence[Any], owner: Any, seconds: float
) -> None:
    """Add ``seconds`` spent on markers of several patches to ``times``, split by markers."""
    if not owner.size:
        return
    numbers, counts = np.unique(xp.to_numpy(owner), return_counts=True)
    for number, count in zip(numbers.tolist(), counts.tolist(), strict=True):
        key = (patches[number].level, patches[number].box)
        times[key] = times.get(key, 0.0) + seconds * count / owner.size


def _patches_with_markers(owner: Any, num_patches: int) -> Any:
    """The numbers of the patches that have markers (``owner``: each marker's patch), on the host."""
    counts = xp.get_array_module(owner).bincount(owner, minlength=num_patches)
    return np.flatnonzero(xp.to_numpy(counts))


def _by_patch(found: Any) -> Iterator[tuple[int, Any]]:
    """The markers of each patch: ``(patch number, their indices)``, in the order of the patches.

    One stable sort of the patch numbers (``-1``, outside the domain, left out),
    instead of a scan of all markers for every patch; the indices of a patch are
    in increasing order.
    """
    if not found.size:
        return
    module = xp.get_array_module(found)
    order = module.argsort(found, kind="stable")
    ordered = found[order]
    numbers, starts = np.unique(xp.to_numpy(ordered), return_index=True)
    ends = np.append(starts[1:], ordered.size)
    for number, start, end in zip(numbers, starts, ends, strict=True):
        if number >= 0:
            yield int(number), order[start:end]


@dataclass(slots=True)
class Patch:
    """One rectangular patch; its box uses level-local, half-open cell indices.

    A patch lives on some of the ranks of its hierarchy: ``ranks``, the same on
    every rank. On those ranks ``comm`` is the patch's own communicator, over
    which mpiarray splits its fields; on the others it is ``None`` and the
    patch holds no data (``is_local`` is false).
    """

    level: int
    box: IndexBox
    ranks: tuple[int, ...] = (0,)
    comm: Any = field(default=None, repr=False, compare=False)
    _fields: dict[str, DistributedArray] = field(default_factory=dict, repr=False)

    @property
    def is_local(self) -> bool:
        """Whether this rank holds a part of the patch."""
        return self.comm is not None

    @property
    def shape(self) -> tuple[int, ...]:
        """Number of cells along each axis."""
        return tuple(hi - lo for lo, hi in self.box)

    @property
    def node_shape(self) -> tuple[int, ...]:
        """Number of nodes (cell corners) along each axis: one more than cells."""
        return tuple(hi - lo + 1 for lo, hi in self.box)

    @property
    def field_names(self) -> tuple[str, ...]:
        """Names of allocated fields on this patch."""
        return tuple(self._fields)

    def field(self, name: str) -> DistributedArray:
        """Get an allocated field by name, on a rank that holds the patch."""
        if not self.is_local:
            raise RuntimeError(
                f"this rank holds no part of the level-{self.level} patch {self.box}: "
                f"it is on ranks {self.ranks} (see AMRHierarchy.local_patches)"
            )
        try:
            return self._fields[name]
        except KeyError as exc:
            raise KeyError(
                f"patch at level {self.level} has no field {name!r}"
            ) from exc

    def local_node_coordinates(
        self, hierarchy: AMRHierarchy, name: str
    ) -> tuple[Any, ...]:
        """Coordinates of this rank's nodes of the node-centered field ``name``.

        One array per axis (``x``, or ``x`` and ``y``) of the shape of
        ``field(name).local``, for filling it.
        """
        import numpy as np

        bounds = self.field(name).layout.index_bounds
        axes = self.node_coordinates(hierarchy)
        return tuple(
            np.meshgrid(
                *(a[b0:b1] for a, (b0, b1) in zip(axes, bounds, strict=False)),
                indexing="ij",
            )
        )

    def local_cell_centers(
        self, hierarchy: AMRHierarchy, name: str | None = None
    ) -> tuple[Any, ...]:
        """Coordinates of this rank's cells of the cell-centered field ``name``.

        One array per axis of the shape of ``field(name).local``, for filling
        it. Without ``name``, of the first cell-centered field allocated.
        """
        if not self.is_local:
            raise RuntimeError(
                f"this rank holds no part of the level-{self.level} patch {self.box}: "
                f"it is on ranks {self.ranks} (see AMRHierarchy.local_patches)"
            )
        if name is None:
            cell_fields = [
                array
                for array in self._fields.values()
                if tuple(array.shape)[: len(self.shape)] == self.shape
            ]
            if not cell_fields:
                raise RuntimeError(
                    "allocate a cell-centered field before requesting local cell centers"
                )
            layout = cell_fields[0].layout
        else:
            layout = self.field(name).layout
            if tuple(layout.shape)[: len(self.shape)] != self.shape:
                raise ValueError(f"field {name!r} is not cell-centered")
        import numpy as np

        axes = []
        for axis, ((i0, _), (b0, b1)) in enumerate(
            zip(self.box, layout.index_bounds, strict=False)  # not the components
        ):
            nodes = hierarchy._nodes_between(self.level, axis, i0 + b0, i0 + b1)
            axes.append(0.5 * (nodes[:-1] + nodes[1:]))
        return tuple(np.meshgrid(*axes, indexing="ij"))

    def local_coordinates(self, hierarchy: AMRHierarchy, name: str) -> tuple[Any, ...]:
        """Coordinates of this rank's points of field ``name``, of any centering.

        One array per axis of the shape of ``field(name).local``, for filling
        it: the nodes along the axes where the field's points are nodes
        (`staggering`), the cell centres along the others.
        """
        import numpy as np

        layout = self.field(name).layout
        nodal = staggering(hierarchy.centering(name), hierarchy.ndim)
        axes = []
        for axis, ((i0, _), (b0, b1), on_nodes) in enumerate(
            zip(self.box, layout.index_bounds[: len(nodal)], nodal, strict=True)
        ):
            if on_nodes:
                axes.append(
                    hierarchy._nodes_between(self.level, axis, i0 + b0, i0 + b1 - 1)
                )
            else:
                nodes = hierarchy._nodes_between(self.level, axis, i0 + b0, i0 + b1)
                axes.append(0.5 * (nodes[:-1] + nodes[1:]))
        return tuple(np.meshgrid(*axes, indexing="ij"))

    def node_coordinates(self, hierarchy: AMRHierarchy) -> tuple[Any, ...]:
        """Coordinates of the nodes of the whole patch along each axis (1D arrays)."""
        return tuple(
            hierarchy._nodes_between(self.level, axis, i0, i1).copy()
            for axis, (i0, i1) in enumerate(self.box)
        )

    def physical_bounds(self, hierarchy: AMRHierarchy) -> PhysicalBounds:
        """Physical interval (1D) or rectangle (2D) occupied by this patch."""
        return tuple(
            (
                float(hierarchy._nodes_between(self.level, axis, i0, i0)[0]),
                float(hierarchy._nodes_between(self.level, axis, i1, i1)[0]),
            )
            for axis, (i0, i1) in enumerate(self.box)
        )


def _ring(r0: float, dr: float, dz: float) -> AMRHierarchy:
    """Four by four rings from the radius ``r0`` (for the rules of the metric)."""
    return AMRHierarchy(
        base_shape=(4, 4),
        bounds=((r0, r0 + 4.0 * dr), (0.0, 4.0 * dz)),
        geometry="cylindrical",
    )


def _metric_rules() -> dict:
    """The SymPy rules of the r–z metric of `AMRHierarchy` (for the tests)."""
    import sympy

    r0, dr, dz = sympy.symbols("r0 dr dz", positive=True)
    ranges = {"r0": (0.0, 2.0), "dr": (0.1, 1.0), "dz": (0.1, 1.0)}
    return {
        "ring_volume": Rule(
            2 * sympy.pi * (r0 + sympy.Rational(3, 2) * dr) * dr * dz,
            implementation=lambda r0, dr, dz: float(
                _ring(r0, dr, dz).cell_volumes(0, 1, 0)
            ),
            ranges=ranges,
        ),
        "radial_face": Rule(
            2 * sympy.pi * (r0 + dr) * dz,
            implementation=lambda r0, dr, dz: float(
                _ring(r0, dr, dz).face_areas(0, 0, 1, 0)
            ),
            ranges=ranges,
        ),
        "axial_face": Rule(
            sympy.pi * ((r0 + 2 * dr) ** 2 - (r0 + dr) ** 2),
            # the area of an axial face does not depend on the height
            implementation=lambda r0, dr: float(
                _ring(r0, dr, 1.0).face_areas(0, 1, 1, 0)
            ),
            ranges=ranges,
        ),
    }


@method(
    equations={
        "levels": r"h_{L,a} = \frac{h_{0,a}}{\prod_{l \le L} r_{l,a}}, \qquad r_{l,a} \ge 1, \quad \max_a r_{l,a} \ge 2",
        "nesting": r"\mathrm{lo}_{L,a} \equiv \mathrm{hi}_{L,a} \equiv 0 \pmod{r_{L,a}}, \qquad \prod_a \Big[\tfrac{\mathrm{lo}_{L,a}}{r_{L,a}}, \tfrac{\mathrm{hi}_{L,a}}{r_{L,a}}\Big) \subset \bigcup_{\text{patches of } L-1} \text{box}",
        "ring_volume": r"V = 2\pi r_c\,\Delta r\,\Delta z, \qquad r_c = \tfrac12 (r_0 + r_1)",
        "radial_face": r"A_r = 2\pi r_f\,\Delta z",
        "axial_face": r"A_z = \pi (r_1^2 - r_0^2) = 2\pi r_c\,\Delta r",
        "plane": r"V = \Delta x\,\Delta y, \quad A = \Delta y \text{ or } \Delta x \ \text{(2D)}; \qquad V = \Delta x, \quad A = 1 \ \text{(1D)}",
    },
    assumptions=(
        r"one refinement ratio per axis and level, 1 along an axis that is not refined; patch boxes half open, in cells of their level",
        r"proper nesting by a margin is not required by `add_patch`; `regrid` enforces it",
        r"in $(r, z)$: 2D, $r_0 \ge 0$, the radius not periodic; the ring volumes and areas are exact, so the faces of a cell close it and fine faces add up to the coarse one",
    ),
    symbolic=_metric_rules,
)
class AMRHierarchy:
    """A 1D, 2D or 3D nested patch hierarchy with mpiarray-backed fields.

    The number of dimensions is that of ``base_shape``: ``(nx,)`` cells for a
    line (a uniform 1D grid is a hierarchy of one level), ``(nx, ny)`` for a
    plane, ``(nx, ny, nz)`` for a box. Boxes, bounds, ``periodic`` and point
    coordinates then have one entry per axis, and everything below works the
    same way in all of them.

    Patch coordinates are integer cell bounds on their own refinement level.
    A child patch's bounds must align with the parent level and lie within the
    patches of that level. The refinement ratio is two by default; it can differ
    per axis (1 along an axis that is not refined) and per level. Fields
    are cell-centered, node-centered (one value per cell corner), or on the
    faces or edges (see `allocate_field`). ``periodic`` flags the axes on which the last
    cell neighbours the first; the node-centered solver
    (`NodalPoisson`) uses it. Without an MPI launcher,
    mpiarray supplies a serial communicator and the same interface works with a
    single process.

    Under MPI every rank builds the same hierarchy, with the same calls in the
    same order. Each patch then lives on some of the ranks of ``comm`` and has
    a communicator of its own for them: a small patch on one rank, a large one
    on several, over which mpiarray splits its fields. ``placement`` says
    where a patch goes that is added without ``ranks``: ``"all"`` puts it on
    every rank, ``"balanced"`` on the one rank that holds the fewest cells so
    far, ``"morton"`` or ``"hilbert"`` along that space-filling curve when
    `regrid` places the patches (`curve_ranks`: the patches of all levels in
    the order of the curve, cut into runs of about equal cells with the base
    level counted, one run per rank, so that neighbouring patches and the
    patches over them tend to share a rank; the Hilbert curve has no jumps, so
    its runs are more compact; a patch added by `add_patch` goes where
    ``"balanced"`` would put it), or a function ``placement(level, box)`` that
    returns the ranks (as ``ranks`` of `add_patch` takes them). With
    ``max_cells_per_rank``, a ``"balanced"`` patch with more cells than that is
    split over as many of the least loaded ranks as it needs (at most all of
    them); a patch placed along a curve stays on one rank.

    The domain is the rectangle of ``base_shape`` cells, or with ``base_boxes``
    the union of those boxes of base cells: an L, a T, a rectangle with a notch.
    The boxes are the patches of level zero. Where the domain does not fill
    the rectangle, its edge is a boundary like the rectangle's own faces.

    ``geometry`` is ``"cartesian"``, a plane ``(x, y)``, or ``"cylindrical"``,
    the axisymmetric plane ``(r, z)`` of a body of revolution: the first axis
    is the radius (``bounds[0][0] >= 0``, not periodic), and a cell is a ring
    of volume ``2 pi r dr dz`` (`cell_volumes`). `integral`,
    `restrict` and the conservative interpolation of `regrid` then
    weight cells by their volumes. Fields are per unit length along ``z`` in
    the Cartesian plane and totals over the ring in r–z; in 1D they are per
    unit area of the planes normal to ``x``. The r–z plane is 2D only.
    """

    def _communicator(self, ranks: tuple[int, ...]) -> Any:
        """The communicator of a group of ranks; ``None`` on a rank outside it.

        Collective for a group that is neither one rank nor all of them (a
        split of the hierarchy's communicator), the first time the group is used.
        """
        if len(ranks) == self.comm.Get_size():
            return self.comm
        if ranks not in self._communicators:
            rank = self.comm.Get_rank()
            if len(ranks) == 1:
                group = MPI.COMM_SELF if rank == ranks[0] else None
            else:
                member = rank in ranks
                group = self.comm.Split(color=0 if member else MPI.UNDEFINED, key=rank)
                if not member:
                    group = None
            self._communicators[ranks] = group
        return self._communicators[ranks]

    def _new_patch(
        self, level: int, box: IndexBox, ranks: int | Sequence[int] | None
    ) -> Patch:
        """A patch on ``ranks`` (or where ``placement`` puts it), with its communicator."""
        size = self.comm.Get_size()
        cells = _shared_cells(box, box)
        if ranks is None and callable(self.placement):
            ranks = self.placement(level, box)
        if ranks is None:
            if self.placement == "all":
                chosen = tuple(range(size))
            else:
                limit = self.max_cells_per_rank
                wanted = 1 if limit is None else min(size, max(1, -(-cells // limit)))
                least_loaded = sorted(
                    range(size), key=lambda r: (self._cells_on_rank[r], r)
                )
                chosen = tuple(sorted(least_loaded[:wanted]))
        else:
            listed = [ranks] if isinstance(ranks, int) else list(ranks)
            chosen = tuple(sorted({int(rank) for rank in listed}))
            if not chosen or len(chosen) != len(listed):
                raise ValueError(f"ranks must be distinct and not empty, got {ranks!r}")
            if chosen[0] < 0 or chosen[-1] >= size:
                raise ValueError(
                    f"ranks {chosen} are not all ranks of a communicator of {size}"
                )
        for rank in chosen:
            self._cells_on_rank[rank] += cells / len(chosen)
        return Patch(
            level=level, box=box, ranks=chosen, comm=self._communicator(chosen)
        )

    def _check_map(self) -> None:
        """Refuse a map that is not right-handed, touches its axis or does not close.

        The map is sampled on at most 17 points per axis (at least five, even
        on a coarse base): ``det DF`` must be positive and finite there, and a
        periodic logical axis must close on the whole sample grid of the other
        axes, ``F(... lower) == F(... upper)``. The closure is compared with a
        relative tolerance, so a large radius is not refused by the round-off
        of ``r sin 2 pi``.
        """
        if self.map is None or not self.mapped:
            return
        samples = []
        for axis in range(self.ndim):
            lower, upper = self.bounds[axis]
            count = min(max(int(self.base_shape[axis]), 4), 16)
            samples.append(lower + (upper - lower) * np.arange(count + 1) / count)
        grid = np.meshgrid(*samples, indexing="ij")
        try:
            determinant = self.map.det(tuple(grid))
        except (AttributeError, NotImplementedError) as error:
            raise ValueError(
                f"the map must provide F, DF, its inverse, det and the metric: {error}"
            ) from error
        # a map with singular corners (``CoreDiscMap``) has det DF = 0 at the corners of
        # its first two axes, where a right angle meets a smooth boundary: those points
        # are not checked
        checked = np.ones(determinant.shape, dtype=bool)
        if getattr(self.map, "singular_corners", False):
            at_bound = [
                np.isclose(grid[axis], self.bounds[axis][0])
                | np.isclose(grid[axis], self.bounds[axis][1])
                for axis in range(min(2, self.ndim))
            ]
            checked = ~(at_bound[0] & at_bound[1])
        if (
            not np.all(np.isfinite(determinant[checked]))
            or np.min(determinant[checked]) <= 0.0
        ):
            raise ValueError(
                "the map needs det DF > 0 on the domain: it is left-handed or "
                "touches an axis (r = 0 is not part of a mapped domain)"
            )
        metric = self.map.metric(tuple(grid))
        moved = np.moveaxis(metric, (0, 1), (-2, -1))
        if not np.all(np.linalg.eigvalsh(moved)[checked] > 0.0):
            raise ValueError("the map's metric tensor must be positive definite")
        # the lines where the map's Jacobian jumps must be cell faces of the base lattice,
        # or a kink inside a cell makes the discretization first order
        kinks: tuple = getattr(self.map, "kinks", ())
        for axis, lines in enumerate(kinks):
            lower, upper = self.bounds[axis]
            cells = int(self.base_shape[axis])
            for position in lines:
                index = (position - lower) / (upper - lower) * cells
                if abs(index - round(index)) > 1e-9:
                    raise ValueError(
                        f"the map has a kink at {position:g} on axis {axis}, which is not "
                        f"a cell face of the {cells} base cells: the kink would lie "
                        "inside a cell and the solve would be first order"
                    )
        for axis, flag in enumerate(self.map.periodic):
            if not flag or not self.periodic[axis]:
                continue
            others = [other for other in range(self.ndim) if other != axis]
            sample = np.meshgrid(*(samples[other] for other in others), indexing="ij")
            starts = [np.empty_like(sample[0]) for _ in range(self.ndim)]
            ends = [np.empty_like(sample[0]) for _ in range(self.ndim)]
            for k, other in enumerate(others):
                starts[other] = sample[k]
                ends[other] = sample[k]
            starts[axis] = np.full_like(sample[0], self.bounds[axis][0])
            ends[axis] = np.full_like(sample[0], self.bounds[axis][1])
            first = np.array(self.map.physical(tuple(starts)))
            second = np.array(self.map.physical(tuple(ends)))
            scale = max(
                1.0, float(np.max(np.abs(first))), float(np.max(np.abs(second)))
            )
            if not np.allclose(first, second, rtol=1e-12, atol=1e-12 * scale):
                gap = float(np.max(np.abs(first - second)))
                raise ValueError(
                    f"the map does not close along periodic axis {axis}: "
                    f"the largest gap is {gap:.3e}"
                )

    def __init__(
        self,
        base_shape: tuple[int, ...],
        bounds: Sequence[Sequence[float] | None] | None = None,
        *,
        refinement_ratio: int | Sequence[Any] = 2,
        periodic: Sequence[bool] | None = None,
        base_boxes: Sequence[Sequence[Sequence[int]]] | None = None,
        placement: str | Callable[[int, IndexBox], Any] = "all",
        max_cells_per_rank: int | None = None,
        base_ranks: Sequence[int | Sequence[int] | None] | None = None,
        comm: Any = None,
        geometry: str = "cartesian",
        axis_nodes: Sequence[Any] | None = None,
        map: Any = None,
    ) -> None:
        """Create the base level: ``base_shape`` cells over the physical ``bounds``.

        ``bounds`` is ``((x_lower, x_upper),)`` in 1D and ``((x_lower,
        x_upper), (y_lower, y_upper))`` in 2D, the map's ``bounds`` or the unit
        interval or square by default; ``periodic`` has one flag per axis, the
        map's ``periodic`` flags or none periodic by default.
        ``refinement_ratio`` is an integer for all axes and levels, a tuple with one
        integer per axis (``(2, 1)`` refines only across the first axis: a ratio of 1 is
        allowed as long as another axis refines), or a list with one of these per level
        (``[2, (4, 1)]``), whose last entry holds for all finer levels.
        ``base_boxes`` are half-open boxes of base cells that do not overlap;
        their union is the domain. By default it is the whole rectangle.
        ``base_ranks`` gives the ranks of each base box, as ``ranks`` of
        `add_patch` does for a patch; by default ``placement`` decides.
        ``axis_nodes`` grades axes: one entry per axis, ``None`` for a uniform axis
        or the ``n + 1`` increasing physical positions of its base nodes; the
        bounds of a graded axis are its first and last node (``bounds`` may then
        leave them out as ``None``, or must agree).
        ``map`` takes the logical grid to the physical domain: a
        `patchwork.maps.mapping.CoordinateMap` (``"annulus"`` by name), with
        ``bounds`` and ``periodic`` in logical coordinates. Patches, lattices and
        kernels stay in the logical coordinate; the map supplies the measures,
        the metric and the conversion of points. The identity map, and ``None``,
        keep the Cartesian path bit for bit.
        """
        import numpy as np

        ndim = len(base_shape)
        if ndim not in DIMENSIONS or any(int(n) != n or n <= 0 for n in base_shape):
            raise ValueError(
                "base_shape must contain one to three positive integer cell counts"
            )
        self.map: CoordinateMap | None = map_of(map, ndim)
        self._inverse: FastInverse | None = None  # see _point_inverse
        if bounds is None and self.map is not None:
            declared_bounds = getattr(self.map, "bounds", ())
            if declared_bounds:
                bounds = declared_bounds
        if axis_nodes is None:
            axis_nodes = (None,) * ndim
        if len(axis_nodes) != ndim:
            raise ValueError("axis_nodes must have one entry per axis")
        graded = []
        for axis, nodes in enumerate(axis_nodes):
            if nodes is None:
                graded.append(None)
                continue
            nodes = np.array(nodes, dtype=float)
            if nodes.shape != (int(base_shape[axis]) + 1,):
                raise ValueError(
                    f"axis_nodes[{axis}] needs the {int(base_shape[axis]) + 1} positions "
                    f"of the base nodes, got shape {nodes.shape}"
                )
            if not np.all(np.diff(nodes) > 0.0):
                raise ValueError(f"axis_nodes[{axis}] must increase strictly")
            nodes.setflags(write=False)
            graded.append(nodes)
        given: Any = (None,) * ndim if bounds is None else bounds
        if len(given) == ndim:
            filled: list[Any] = []
            for axis, pair in enumerate(given):
                nodes = graded[axis]
                if nodes is None:
                    filled.append((0.0, 1.0) if pair is None else pair)
                    continue
                ends = (float(nodes[0]), float(nodes[-1]))
                if pair is not None and not np.allclose(
                    pair, ends, rtol=1e-12, atol=0.0
                ):
                    raise ValueError(
                        f"bounds[{axis}] = {tuple(pair)} differ from the ends {ends} of "
                        f"axis_nodes[{axis}]"
                    )
                filled.append(ends)
            given = tuple(filled)
        bounds_pairs: Any = given
        if len(bounds_pairs) != ndim or any(len(axis) != 2 for axis in bounds_pairs):
            expected = ", ".join(f"({a}_lower, {a}_upper)" for a in "xyz"[:ndim])
            raise ValueError(f"bounds must be ({expected},), one pair per axis")
        if any(hi <= lo for lo, hi in bounds_pairs):
            raise ValueError("each physical upper bound must exceed its lower bound")
        self.base_shape = tuple(int(n) for n in base_shape)
        self.bounds = tuple(tuple(float(x) for x in axis) for axis in bounds_pairs)
        self.axis_nodes: tuple[Any, ...] = tuple(graded)
        # physical node positions by (level, axis), see node_positions
        self._positions: dict[tuple[int, int], Any] = {}
        #: The ratio in its shortest form (`patchwork.mesh.ratios`): an integer where all
        #: axes and levels have the same; see `level_ratio` and `level_scale`.
        self.refinement_ratio: Ratio = normalized_ratio(refinement_ratio, ndim)
        if periodic is None:
            declared_periodic = (
                getattr(self.map, "periodic", ()) if self.map is not None else ()
            )
            given_periodic: Any = (
                declared_periodic if declared_periodic else (False,) * ndim
            )
        else:
            given_periodic = periodic
        if len(given_periodic) != ndim:
            raise ValueError("periodic must have one flag per axis")
        self.periodic = tuple(bool(flag) for flag in given_periodic)
        if geometry not in GEOMETRIES:
            raise ValueError(f"geometry must be one of {GEOMETRIES}, got {geometry!r}")
        if geometry == "cylindrical":
            if ndim != 2:
                raise ValueError("a cylindrical domain is the 2D r–z plane")
            if self.bounds[0][0] < 0.0:
                raise ValueError("a cylindrical domain needs a radius r >= 0")
            if self.periodic[0]:
                raise ValueError(
                    "the radius of a cylindrical domain cannot be periodic"
                )
        self.geometry = geometry
        if self.mapped:
            if self.graded:
                raise ValueError("a coordinate map and graded axes do not combine yet")
            if self.cylindrical:
                raise ValueError(
                    "a coordinate map and geometry='cylindrical' do not combine: "
                    "the map carries the geometry"
                )
        self._check_map()
        self.comm = mpa.default_comm() if comm is None else comm
        if not callable(placement) and placement not in _PLACEMENTS:
            raise ValueError(
                f"placement must be one of {', '.join(repr(item) for item in _PLACEMENTS)} "
                f"or a function, got {placement!r}"
            )
        if max_cells_per_rank is not None and int(max_cells_per_rank) < 1:
            raise ValueError("max_cells_per_rank must be at least 1")
        self.placement = placement
        self.max_cells_per_rank = (
            None if max_cells_per_rank is None else int(max_cells_per_rank)
        )
        # one communicator per group of ranks, shared by the patches on it (and
        # by the hierarchies regrid makes from this one, which set it beforehand)
        if not hasattr(self, "_communicators"):
            self._communicators: dict[tuple[int, ...], Any] = {}
        self._cells_on_rank = [0.0] * self.comm.Get_size()
        # halo exchanges and restrictions, by kind and field; rebuilt after add_patch
        self._schedules: dict[tuple[str, str], Any] = {}
        self._schedule_signatures: dict[tuple[str, str], tuple] = {}
        self._default_halo: dict[str, tuple[tuple, Any]] = {}
        self._default_restrict: dict[str, tuple[tuple, Any]] = {}
        # each field's storage on this rank in one flat array (schedules.flat_field)
        self._flats: dict[Any, Any] = {}
        # the schedule geometry rows and point placements, by geometry; rebuilt after add_patch
        self._geometries: dict[Any, Any] = {}
        self._fast_geometries: dict[Any, Any] = {}
        self._fast_capable_flag: Any = None
        self._placements: dict[Any, Any] = {}
        self._patch_meta: Any = None
        self._layout_cache: dict[Any, Any] = {}
        # the layouts of fields with components and of unregistered ones (field_layout)
        self._point_layouts: dict[Any, Any] = {}
        # the fast 2D regrid and marker tables (single rank)
        self._full_domain_2d: Any = None
        self._fast_transfer_meta: Any = None
        self._fast_transfer_owners: Any = None
        self._fast_halos: Any = None
        self._fast_dist_meta: dict[str, Any] = {}
        self._fast_base_meta: Any = None
        self._fast_base_patches: Any = None
        self._fast_base_single_ok: Any = None
        self._fast_tag_cache: Any = None
        self._fast_single_patches = False
        self._fast_tag_prepare = False
        self._fast_fields_ok = True
        self._fast_rebuilt_geometry_ok: Any = None
        self._fast_field_cache: dict[str, Any] = {}
        self._deferred_patches: Any = None
        self._deferred_fields: Any = None
        # the leaf-cell tables of the fast marker deposit and gather (single rank)
        self._marker_nodes: Any = None
        self._marker_cache: dict[Any, Any] = {}
        # which patch owns each cell of every level, rebuilt after add_patch (locate)
        self._locators: tuple[Any, ...] | None = None
        # their device copies, and those of the node maps, for points on a GPU
        self._device_copies = xp.memory.DeviceCopies()
        self._field_specs: dict[Any, dict[str, Any]] = {}
        #: free attributes, such as the time and the step: numbers, strings or arrays,
        #: which `save`, `load`, `regrid` and `to_xarray` keep
        self.attrs: dict[str, Any] = {}
        whole = tuple((0, n) for n in self.base_shape)
        boxes = (
            [whole] if base_boxes is None else [_box(box, ndim) for box in base_boxes]
        )
        if not boxes:
            raise ValueError("base_boxes must hold at least one box")
        index = BoxIndex()
        for box in boxes:
            if any(hi > n for (_, hi), n in zip(box, self.base_shape, strict=True)):
                raise ValueError(f"base box {box} exceeds the base shape {base_shape}")
            if any(_overlap(box, boxes[number]) for number in index.candidates(box)):
                raise ValueError(f"base box {box} overlaps another base box")
            index.add(box)
        if base_ranks is None:
            base_ranks = [None] * len(boxes)
        if len(base_ranks) != len(boxes):
            raise ValueError("base_ranks needs one entry per base box")
        self._patches: list[Patch] = []
        self._ordered: tuple[Patch, ...] | None = (
            None  # the patches sorted, see `patches`
        )
        # the boxes of each level in the order they were added, and their index
        self._boxes: dict[int, tuple[list[IndexBox], BoxIndex | None]] = {
            0: (boxes, index)
        }
        for box, ranks in zip(boxes, base_ranks, strict=True):
            self._patches.append(self._new_patch(0, box, ranks))

    @property
    def ndim(self) -> int:
        """Number of dimensions: 1, 2 or 3."""
        return len(self.base_shape)

    @property
    def lower_bound(self) -> tuple[float, ...]:
        """Lower (lower-left) corner of the domain in the hierarchy's coordinates.

        That is the physical corner, or the logical one on a mapped hierarchy.
        """
        return tuple(lo for lo, _ in self.bounds)

    @property
    def upper_bound(self) -> tuple[float, ...]:
        """Upper (upper-right) corner of the domain in the hierarchy's coordinates.

        That is the physical corner, or the logical one on a mapped hierarchy.
        """
        return tuple(hi for _, hi in self.bounds)

    def _materialize(self) -> None:
        """Create the patches, field arrays and metadata of a fast-rebuilt hierarchy."""
        deferred_patches = getattr(self, "_deferred_patches", None)
        if deferred_patches is not None:
            self._deferred_patches = None
            patch_new = Patch.__new__
            patches_list = []
            boxes_by_level: dict[int, tuple[list, Any]] = {}
            if deferred_patches[0] == "records":
                _, records, slot_comm = deferred_patches
                for box, level, owner in records:
                    made = patch_new(Patch)
                    made.level = level
                    made.box = box
                    made.ranks = (owner,)
                    made.comm = slot_comm[owner]
                    made._fields = {}
                    patches_list.append(made)
                    entry = boxes_by_level.get(level)
                    if entry is None:
                        boxes_by_level[level] = ([box], None)
                    else:
                        entry[0].append(box)
                count = len(records)
                if getattr(self, "_fast_transfer_meta", None) is None:
                    boxes_meta = np.empty((count, 4), dtype=np.int64)
                    levels_meta = np.empty(count, dtype=np.int64)
                    for number, (box, level, _owner) in enumerate(records):
                        (x0, x1), (y0, y1) = box
                        boxes_meta[number] = (x0, x1, y0, y1)
                        levels_meta[number] = level
                    self._fast_transfer_meta = (boxes_meta, levels_meta, count)
                base_boxes_arr = np.array(
                    [
                        (box[0][0], box[0][1], box[1][0], box[1][1])
                        for box, level, _owner in records
                        if level == 0
                    ],
                    dtype=np.int64,
                )
                base_owners_arr = np.array(
                    [owner for _box, level, owner in records if level == 0],
                    dtype=np.int64,
                )
                self._fast_base_meta = (base_boxes_arr, base_owners_arr)
            else:
                _, boxes_patch, levels_patch, owners_patch, slot_comm = deferred_patches
                count = boxes_patch.shape[0]
                boxes_rows = boxes_patch.tolist()
                levels_rows = levels_patch.tolist()
                owners_rows = owners_patch.tolist()
                for number in range(count):
                    x0, x1, y0, y1 = boxes_rows[number]
                    box = ((x0, x1), (y0, y1))
                    level = levels_rows[number]
                    owner = owners_rows[number]
                    made = patch_new(Patch)
                    made.level = level
                    made.box = box
                    made.ranks = (owner,)
                    made.comm = slot_comm[owner]
                    made._fields = {}
                    patches_list.append(made)
                    entry = boxes_by_level.get(level)
                    if entry is None:
                        boxes_by_level[level] = ([box], None)
                    else:
                        entry[0].append(box)
                if getattr(self, "_fast_transfer_meta", None) is None:
                    self._fast_transfer_meta = (boxes_patch, levels_patch, count)
                nbase = 0
                while nbase < count and levels_rows[nbase] == 0:
                    nbase += 1
                self._fast_base_meta = (
                    boxes_patch[:nbase],
                    owners_patch[:nbase],
                )
            self._patches = patches_list
            self._ordered = tuple(patches_list)
            self._boxes = boxes_by_level
            self._fast_base_patches = tuple(
                patch for patch in patches_list if patch.level == 0
            )
        deferred = getattr(self, "_deferred_fields", None)
        if not deferred:
            return
        self._deferred_fields = {}
        patches = self._patches
        array_cls = mpa.DistributedArray
        array_new = array_cls.__new__
        for name, entry in deferred.items():
            shape_cache, template, hx, hy, local_offsets = entry
            flat_field_obj = self._flats[name]
            flat = flat_field_obj.data
            components = flat_field_obj.components
            for number, patch in enumerate(patches):
                if not patch.is_local:
                    continue
                shape = patch.shape
                found = shape_cache.get(shape)
                if found is None:
                    storage_shape = (shape[0] + 2 * hx, shape[1] + 2 * hy)
                    size = storage_shape[0] * storage_shape[1]
                    if flat_field_obj.num_components is not None:
                        from patchwork.mesh.schedules import field_layout

                        layout = field_layout(self, flat_field_obj.spec, patch)
                        storage_shape = layout.storage_shape
                        size *= components
                    elif template._shape == shape:
                        layout = template
                    else:
                        layout = mpa.Layout.__new__(mpa.Layout)
                        attrs = template.__dict__.copy()
                        attrs["_shape"] = shape
                        attrs["_cuts"] = ((0, shape[0]), (0, shape[1]))
                        attrs["_index_bounds"] = attrs["_cuts"]
                        layout.__dict__.update(attrs)
                    found = (layout, storage_shape, size)
                    shape_cache[shape] = found
                layout, storage_shape, size = found
                offset = local_offsets[number] * components
                storage = flat[offset : offset + size].reshape(storage_shape)
                array = array_new(array_cls)
                array._layout = layout
                array._data = storage
                array._halo_buffers = {}
                array._dims = None
                array._unit = None
                patch._fields[name] = array
        if getattr(self, "_fast_tag_prepare", False):
            try:
                from patchwork.mesh.regrid import _prepare_tag_meta

                cache = {}
                for name in self._field_specs:
                    meta = _prepare_tag_meta(self, name)
                    if meta is not None:
                        cache[name] = meta
                self._fast_tag_cache = cache
            except Exception:  # noqa: BLE001 -- optional fast-path cache
                self._fast_tag_cache = None

    @property
    def patches(self) -> tuple[Patch, ...]:
        """All patches, ordered by level and then lower corner."""
        if getattr(self, "_deferred_patches", None) is not None or getattr(
            self, "_deferred_fields", None
        ):
            self._materialize()
        if self._ordered is None or len(self._ordered) != len(self._patches):
            self._ordered = tuple(sorted(self._patches, key=lambda p: (p.level, p.box)))
        return self._ordered

    @property
    def max_level(self) -> int:
        """Finest level currently present."""
        if getattr(self, "_deferred_patches", None) is not None:
            self._materialize()
        return max(p.level for p in self._patches)

    @property
    def field_names(self) -> tuple[str, ...]:
        """Names allocated throughout the hierarchy."""
        return tuple(self._field_specs)

    def spacing(self, level: int = 0) -> tuple[float, ...]:
        """Cell spacing at a refinement level, per axis."""
        return tuple(
            (hi - lo) / (n * scale)
            for (lo, hi), n, scale in zip(
                self.bounds, self.base_shape, self.level_scale(level), strict=True
            )
        )

    def level_ratio(self, level: int) -> tuple[int, ...]:
        """Cells of ``level`` (1 and up) along one cell of the level below, per axis."""
        return ratio_of_level(self.refinement_ratio, self.ndim, level)

    def level_scale(self, level: int, below: int = 0) -> tuple[int, ...]:
        """Cells of ``level`` along one cell of level ``below`` (the base), per axis."""
        return scale_of_level(self.refinement_ratio, self.ndim, level, below)

    @property
    def isotropic(self) -> bool:
        """Whether each level there is refined alike along all axes (levels may differ)."""
        ratio = self.refinement_ratio
        return isinstance(ratio, int) or all(
            len(set(self.level_ratio(level))) == 1
            for level in range(1, self.max_level + 1)
        )

    def uniform_ratio(self, what: str) -> int:
        """The one refinement ratio of all axes and levels, which ``what`` needs.

        Raises:
        ------
        NotImplementedError
            If the ratio differs between axes or levels.
        """
        ratio = self.refinement_ratio
        if isinstance(ratio, int):
            return ratio
        raise NotImplementedError(
            f"{what} needs one refinement ratio for all axes and levels, "
            f"the hierarchy has {ratio}"
        )

    @property
    def cylindrical(self) -> bool:
        """Whether the hierarchy is the axisymmetric r–z plane."""
        return self.geometry == "cylindrical"

    @property
    def on_axis(self) -> bool:
        """Whether a cylindrical domain reaches the axis (its radius starts at 0)."""
        return self.cylindrical and self.bounds[0][0] == 0.0

    @property
    def mapped(self) -> bool:
        """Whether a coordinate map takes the logical grid to the physical domain."""
        return self.map is not None and not self.map.is_identity

    def _nodes_between(self, level: int, axis: int, first: int, last: int) -> Any:
        """`node_positions` from node ``first`` to node ``last``, both included.

        It computes only these: all nodes of a deep level can be more than fit in memory.
        """
        import numpy as np

        cached = self._positions.get((level, axis))
        if cached is not None:
            return cached[first : last + 1]
        index = np.arange(first, last + 1)
        logical = self.bounds[axis][0] + index * self.spacing(level)[axis]
        nodes = np.array(
            logical if self.mapped else self.to_physical(axis, logical), dtype=float
        )
        if not self.mapped and self.axis_nodes[axis] is not None:
            # the base nodes to the last bit: the end nodes lie on the bounds
            ratio = self.level_scale(level)[axis]
            base = index % ratio == 0
            nodes[base] = np.asarray(self.axis_nodes[axis])[index[base] // ratio]
        return nodes

    def node_positions(self, level: int, axis: int) -> Any:
        """Positions of the nodes of ``level`` along ``axis``: ``n + 1`` values.

        They are logical on a mapped hierarchy: a mapped node has no single
        position along an axis, and `physical_points` gives its physical one.

        ``n`` is the number of cells of the level along the axis. On a uniform axis
        ``x_0 + i h``; on a graded axis (``axis_nodes``) the base nodes, and between
        them the nodes of finer levels evenly spaced (the map from the logical to the
        physical coordinate is linear in every base cell). Kept per level and axis.
        """
        key = (level, axis)
        cached = self._positions.get(key)
        if cached is None:
            cached = self._nodes_between(level, axis, 0, self.level_shape(level)[axis])
            cached.setflags(write=False)
            self._positions[key] = cached
        return cached

    def line(self) -> Line:
        """The leaf nodes of a 1D hierarchy, sorted, as a `Line`.

        The spaces and solves give the same results on it as on the hierarchy, with the
        nodes, edges and cells numbered from left to right (`CellOperator` with
        ``coarse_fine="symmetric"``: its default takes a quadratic ghost value at the level
        jumps, which a line does not have). It is taken from the patches
        there are now: a patch added later is not in it. Under MPI every rank gets the
        whole line, and the solves on it are serial.
        """
        from patchwork.mesh.line import line_of

        return line_of(self)

    @property
    def graded(self) -> bool:
        """Whether an axis is graded (``axis_nodes``): its cells differ in size."""
        return any(nodes is not None for nodes in self.axis_nodes)

    def _base_logical(self, axis: int) -> Any:
        """The logical positions of the base nodes along ``axis``."""
        import numpy as np

        lower, upper = self.bounds[axis]
        count = self.base_shape[axis]
        return lower + (upper - lower) * np.arange(count + 1) / count

    def _periods(self, axis: int, values: Any) -> Any:
        """Whole periods of a periodic axis by which ``values`` lie beyond its lower bound."""
        lower, upper = self.bounds[axis]
        module = xp.get_array_module(values)
        return module.floor((values - lower) / (upper - lower)) * (upper - lower)

    def to_physical(self, axis: int, logical: Any) -> Any:
        """The physical coordinate along ``axis`` of a logical one (arrays of any shape).

        The logical coordinate is the uniform one that patches, levels and the
        kernels use: ``x_0 + i h`` at node ``i`` of a level; both share the bounds.
        On a uniform axis the two are the same and ``logical`` is returned as given;
        on a graded axis the map is linear between the base nodes and continuous.
        Beyond the domain it continues the end cells, or on a periodic axis maps a
        point whole periods beyond it to the point as many periods beyond.
        On a mapped hierarchy the axes do not convert separately: use
        `physical_points` and `logical_points`.
        """
        if self.mapped:
            raise ValueError(
                "a mapped hierarchy converts points, not axes: use "
                "physical_points and logical_points"
            )
        nodes = self.axis_nodes[axis]
        if nodes is None:
            return logical
        module = xp.get_array_module(logical)
        on_gpu = xp.is_gpu(logical)
        logical = module.asarray(logical, dtype=float)
        shift = self._periods(axis, logical) if self.periodic[axis] else 0.0
        logical = logical - shift
        base = self._base_logical(axis)
        if on_gpu:
            nodes = self._device_copies.get(("nodes", axis), nodes)
            base = module.asarray(base)
        h = float(base[1] - base[0])
        cell = module.clip(
            module.floor((logical - base[0]) / h).astype(np.int64), 0, base.size - 2
        )
        fraction = (logical - base[cell]) / h
        return nodes[cell] + fraction * (nodes[cell + 1] - nodes[cell]) + shift

    def to_logical(self, axis: int, physical: Any) -> Any:
        """The logical coordinate along ``axis`` of a physical one: `to_physical` inverted.

        ``physical`` is returned as given on a uniform axis. On a graded axis the
        base cell is found by bisection of the sorted base nodes; beyond the domain
        as `to_physical`. A mapped hierarchy converts points, not axes.
        """
        if self.mapped:
            raise ValueError(
                "a mapped hierarchy converts points, not axes: use "
                "physical_points and logical_points"
            )
        nodes = self.axis_nodes[axis]
        if nodes is None:
            return physical
        module = xp.get_array_module(physical)
        on_gpu = xp.is_gpu(physical)
        physical = module.asarray(physical, dtype=float)
        shift = self._periods(axis, physical) if self.periodic[axis] else 0.0
        physical = physical - shift
        base = self._base_logical(axis)
        if on_gpu:
            nodes = self._device_copies.get(("nodes", axis), nodes)
            base = module.asarray(base)
        cell = module.clip(
            module.searchsorted(nodes, physical, side="right") - 1, 0, nodes.size - 2
        )
        fraction = (physical - nodes[cell]) / (nodes[cell + 1] - nodes[cell])
        return base[cell] + fraction * (base[cell + 1] - base[cell]) + shift

    def _keep_on_wall(self, logical: list[Any], coordinates: Sequence[Any]) -> None:
        """Move points outside a wall by no more than their rounding onto it, in place.

        The way back rounds, and single-precision coordinates are rounded already. A point
        just outside is on the wall if the wall there is at the same physical point, to 16
        roundings of the type of its coordinates.
        """
        walls = [axis for axis, flag in enumerate(self.periodic) if not flag]
        beside = np.zeros(np.shape(logical[0]), dtype=bool)
        near = np.ones(np.shape(logical[0]), dtype=bool)
        moved = [np.asarray(values, dtype=float) for values in logical]
        for axis in walls:
            lower, upper = self.bounds[axis]
            inside = np.clip(moved[axis], lower, upper)  # keeps NaN
            beside |= inside != moved[axis]
            near &= np.abs(inside - moved[axis]) < 1e-2 * (upper - lower)
            moved[axis] = inside
        chosen = np.flatnonzero(beside & near)
        if not chosen.size:
            return
        given = [np.asarray(values).reshape(-1)[chosen] for values in coordinates]
        rounding = max(
            np.finfo(values.dtype if values.dtype.kind == "f" else float).eps
            for values in given
        )
        wall = self.map.physical(  # type: ignore[union-attr]
            tuple(values.reshape(-1)[chosen] for values in moved)
        )
        size = np.max([np.abs(values) for values in given], axis=0).astype(float)
        on = np.ones(chosen.size, dtype=bool)
        for values, there in zip(given, wall, strict=True):
            on &= np.abs(values - there) <= 16.0 * rounding * size
        for axis in walls:
            values = np.array(logical[axis], dtype=float)
            values.reshape(-1)[chosen[on]] = moved[axis].reshape(-1)[chosen[on]]
            logical[axis] = values

    def _point_inverse(self) -> FastInverse:
        """The inverse of the map, with its table once there is one."""
        if self._inverse is None or self._inverse.whole is not self.map:
            from patchwork.maps.fast_inverse import FastInverse

            assert self.map is not None
            self._inverse = FastInverse(self.map, self.bounds, self.periodic)
        return self._inverse

    def logical_points(self, coordinates: Sequence[Any]) -> tuple[Any, ...]:
        """The logical coordinates of points given by one physical array per axis.

        On a mapped hierarchy the map is inverted (the annulus analytically, and
        on a periodic axis the point is moved whole periods into the domain). After
        ``map.table_after`` points a map of the plane, also inside a torus, is inverted by a compiled table, corrected to
        the rounding of ``map.inverse`` (`patchwork.maps.fast_inverse`).
        """
        if self.mapped:
            if any(map(xp.is_gpu, coordinates)):
                raise NotImplementedError(
                    "a map is inverted on the host: give device markers in logical "
                    "coordinates (logical=True)"
                )
            given = tuple(np.asarray(values, dtype=float) for values in coordinates)
            logical = list(
                self._point_inverse()(given, lambda: self.level_shape(self.max_level))
            )
            for axis, flag in enumerate(self.periodic):
                if flag:
                    lower, upper = self.bounds[axis]
                    period = upper - lower
                    values = np.asarray(logical[axis], dtype=float)
                    shift = np.floor((values - lower) / period) * period
                    logical[axis] = values - shift
            self._keep_on_wall(logical, coordinates)
            return tuple(logical)
        return tuple(
            self.to_logical(axis, values) for axis, values in enumerate(coordinates)
        )

    def physical_points(self, coordinates: Sequence[Any]) -> tuple[Any, ...]:
        """The physical coordinates of points given by one logical array per axis."""
        if self.mapped:
            return self.map.physical(tuple(coordinates))  # type: ignore[union-attr]
        return tuple(
            self.to_physical(axis, values) for axis, values in enumerate(coordinates)
        )

    def cell_sizes(self, level: int, axis: int, i: Any) -> Any:
        """Physical sizes along ``axis`` of the cells of ``level`` with index ``i`` there.

        On a mapped hierarchy the cells are images of logical boxes and their
        physical lengths differ along the axis, so no single index suffices:
        the spaces take the lengths from the map at the cells they know.
        """
        import numpy as np

        if self.mapped:
            raise ValueError(
                "a mapped cell has no single physical size along one axis: "
                "evaluate DF at the cell's centre"
            )
        i = np.asarray(i, dtype=np.int64)
        if self.axis_nodes[axis] is None:
            return np.full(i.shape, self.spacing(level)[axis])
        nodes = self.node_positions(level, axis)
        return nodes[i + 1] - nodes[i]

    def _mid_radius(self, level: int, i: Any) -> Any:
        """The mid-radii of the cells of ``level`` with radial index ``i`` (r–z)."""
        import numpy as np

        i = np.asarray(i, dtype=np.int64)
        if self.axis_nodes[0] is None:
            return self.bounds[0][0] + (i + 0.5) * self.spacing(level)[0]
        nodes = self.node_positions(level, 0)
        return 0.5 * (nodes[i] + nodes[i + 1])

    def _check_index(self, index: tuple[Any, ...]) -> None:
        """Raise unless ``index`` holds one array of indices per axis."""
        if len(index) != self.ndim:
            raise ValueError(
                f"a {self.ndim}D hierarchy takes {self.ndim} index arrays, got {len(index)}"
            )

    def cell_volumes(self, level: int, *index: Any) -> Any:
        """Volumes of the cells of ``level`` with indices ``index`` (one array per axis).

        The arrays broadcast against each other, as do the sizes. ``dx`` on a line
        (per unit area), ``dx * dy`` in the plane, ``dx dy dz`` in 3D; ``2 pi r dr
        dz`` in r–z, with ``r`` the cell's mid-radius (the exact volume of the
        ring). ``dx`` and the others are the physical sizes of the cells
        (`cell_sizes`), which differ along a graded axis.
        """
        import numpy as np

        self._check_index(index)
        if self.mapped:
            spacing = self.spacing(level)
            lower = tuple(
                self.bounds[axis][0] + np.asarray(index[axis]) * spacing[axis]
                for axis in range(self.ndim)
            )
            shape = np.broadcast_shapes(*(np.shape(value) for value in index))
            span = tuple(np.full(shape, spacing[axis]) for axis in range(self.ndim))
            return cell_measures(self.map, lower, span)  # type: ignore[arg-type]
        volume = np.ones(())
        for axis, i in enumerate(index):
            volume = volume * self.cell_sizes(level, axis, i)
        if self.cylindrical:
            volume = volume * 2.0 * np.pi * self._mid_radius(level, index[0])
        return np.broadcast_to(
            volume, np.broadcast_shapes(*(np.shape(i) for i in index))
        )

    def face_areas(self, level: int, axis: int, *index: Any) -> Any:
        """Areas of the faces of ``level`` normal to ``axis``, one index array per axis.

        Along ``axis`` the index numbers the faces (face ``i`` is the lower face of
        cell ``i``), along the others the cells the faces belong to; the arrays
        broadcast. ``1`` on a line (per unit area), the product of the other cell
        sizes in the plane (per unit length out of it) and in 3D; in r–z, ``2 pi r
        dz`` for a radial face at ``r`` and ``2 pi r dr`` for an axial face of a cell
        of mid-radius ``r``, so that the faces of a cell close it (`cell_volumes`)
        and the faces of the fine cells over a coarse face add up to it.
        """
        import numpy as np

        if not 0 <= axis < self.ndim:
            raise ValueError(f"axis {axis} is not an axis of a {self.ndim}D hierarchy")
        self._check_index(index)
        if self.mapped:
            spacing = self.spacing(level)
            # the face is at the position of index[axis]; the others are the
            # lower corners of its transverse extent
            position = tuple(
                self.bounds[other][0] + np.asarray(index[other]) * spacing[other]
                for other in range(self.ndim)
            )
            shape = np.broadcast_shapes(*(np.shape(value) for value in index))
            span = tuple(
                np.full(shape, spacing[other]) if other != axis else np.zeros(shape)
                for other in range(self.ndim)
            )
            return face_measures(self.map, axis, position, span)  # type: ignore[arg-type]
        area = np.ones(())
        for other, i in enumerate(index):
            if other != axis:
                area = area * self.cell_sizes(level, other, i)
        if self.cylindrical:
            nodes = self.node_positions(level, 0)
            i = np.asarray(index[0], dtype=np.int64)
            if axis == 0:
                area = area * 2.0 * np.pi * nodes[i]
            else:
                area = area * 2.0 * np.pi * self._mid_radius(level, i)
        return np.broadcast_to(area, np.broadcast_shapes(*(np.shape(i) for i in index)))

    def level_shape(self, level: int) -> tuple[int, ...]:
        """Number of cells in the full domain at a refinement level."""
        return tuple(
            n * scale
            for n, scale in zip(self.base_shape, self.level_scale(level), strict=True)
        )

    def cell_share(self, level: int) -> float:
        """The cells of all patches over those of a uniform grid at a refinement level.

        What the refinement costs: below 1 it saves cells. Coarse cells below finer patches
        count too, as they are stored and computed.
        """
        cells = sum(math.prod(patch.shape) for patch in self.patches)
        return cells / math.prod(self.level_shape(level))

    def patches_at_level(self, level: int) -> tuple[Patch, ...]:
        """Patches on one level."""
        return tuple(p for p in self.patches if p.level == level)

    @property
    def local_patches(self) -> tuple[Patch, ...]:
        """The patches this rank holds a part of, ordered as `patches`."""
        return tuple(patch for patch in self.patches if patch.is_local)

    @property
    def cells_on_rank(self) -> tuple[float, ...]:
        """Cells of all patches held by every rank (a patch on several ranks is shared)."""
        return tuple(self._cells_on_rank)

    def storage(self, name: FieldLike) -> HierarchyStorage:
        """The values of field ``name`` on this rank, as a `HierarchyStorage`.

        One flat array over all patches this rank holds, halos included, of which the
        arrays of `Patch.field` are views: for arithmetic on all patches at once. Its
        `HierarchyStorage.like` makes a field on the same points that is not registered. Every
        method of the hierarchy that takes the name of a field takes a storage too. Take
        it again after `add_patch`. Not collective. `field` gives the same values with
        operators.
        """
        from patchwork.mesh.schedules import flat_field

        return flat_field(self, name)

    def field(self, name: str) -> Field:
        """The node-centered field ``name`` as a `patchwork.Field`, for computing with it.

        A handle to the registered field, not a copy: ``E += B`` writes into the arrays of
        `Patch.field`, and after `add_patch` it has the new patch too. `regrid` leaves it
        on this hierarchy: take it from the new one again. Not collective.

        Examples:
        --------
        >>> E, B = mesh.field("E"), mesh.field("B")
        >>> drift = E.cross(B) / B.dot(B)  # not registered
        """
        from patchwork.fields.field import Field

        storage = self.storage(name)
        centering = storage.spec["centering"]
        if centering != "node":
            raise NotImplementedError(
                f"a Field on a hierarchy has its values on the nodes, and {name!r} is "
                f"{centering}-centered"
            )
        return Field._of(storage)

    def create_storage(
        self, num_components: int, dtype: Any, name: str | None = None
    ) -> HierarchyStorage:
        """Zeros on the nodes, for `patchwork.Field`; registered if there is a ``name``.

        With the default halo and split of `allocate_field`; allocate a field there and
        take it with `field` for others. One component gives a scalar field, which the
        solvers take. With a name it is as collective as `allocate_field`.
        """
        from patchwork.mesh.schedules import node_storage

        if name is None:
            return node_storage(self, num_components, dtype)
        self.allocate_field(
            name,
            dtype=dtype,
            centering="node",
            num_components=None if num_components == 1 else num_components,
        )
        return self.storage(name)

    def _array(self, patch: Patch, name: FieldLike) -> DistributedArray:
        """`Patch.field`, for a storage too."""
        if isinstance(name, str):
            return patch.field(name)
        return self.storage(name).array(patch)

    def gather(self, patch: Patch, name: FieldLike, root: int | None = None) -> Any:
        """The whole of field ``name`` of ``patch`` as a NumPy array.

        Collective over the hierarchy's communicator: every rank calls it,
        whether it holds the patch or not. The array is returned on every rank,
        or with ``root`` on that rank only (``None`` on the others).
        """
        size = self.comm.Get_size()
        rank = self.comm.Get_rank()
        # collective over the patch's own ranks: each of them gets the whole array
        data = self._array(patch, name).to_numpy() if patch.is_local else None
        if size == 1 or len(patch.ranks) == size:
            return data if root is None or rank == root else None
        holder = patch.ranks[0]
        if root is None:
            return self.comm.bcast(data if rank == holder else None, root=holder)
        if root in patch.ranks:
            return data if rank == root else None
        if rank == holder:
            self.comm.send(data, dest=root, tag=_GATHER_TAG)
        if rank == root:
            return self.comm.recv(source=holder, tag=_GATHER_TAG)
        return None

    def _zeros(self, patch: Patch, spec: dict[str, Any]) -> DistributedArray:
        """A zero array for one patch of a field with allocation ``spec``."""
        if spec["num_components"] is not None:
            from patchwork.mesh.schedules import field_layout

            return mpa.zeros(
                dtype=spec["dtype"], layout=field_layout(self, spec, patch)
            )
        nodal = staggering(spec["centering"], self.ndim)
        shape = tuple(n + on for n, on in zip(patch.shape, nodal, strict=True))
        return mpa.zeros(
            shape,
            dtype=spec["dtype"],
            split=spec["split"],
            halo=spec["halo"],
            comm=patch.comm,
        )

    def _near(self, level: int, box: IndexBox) -> list[IndexBox]:
        """The boxes of the patches of ``level`` that may overlap ``box``."""
        entry = self._boxes.get(level)
        if entry is None:
            return []
        boxes, index = entry
        if index is None:
            index = BoxIndex(boxes)
            self._boxes[level] = (boxes, index)
        return [boxes[number] for number in index.candidates(box)]

    def add_patch(
        self,
        level: int,
        box: Sequence[Sequence[int]],
        ranks: int | Sequence[int] | None = None,
    ) -> Patch:
        """Add a non-overlapping, properly nested fine patch.

        ``box`` is half-open and measured in cells at ``level``. Bounds must
        align to the cells of the level below, and the patch must lie within
        the patches of that level (it may span several that touch).

        ``ranks`` are the ranks of the hierarchy's communicator that hold the
        patch: one rank or several, over which its fields are split. Without
        it, ``placement`` decides. Under MPI every rank adds the same patches
        in the same order.
        """
        if getattr(self, "_deferred_patches", None) is not None or getattr(
            self, "_deferred_fields", None
        ):
            self._materialize()
        self._fast_tag_cache = None
        if level < 1 or int(level) != level:
            raise ValueError("fine patch level must be a positive integer")
        level = int(level)
        normalized = _box(box, self.ndim)
        shape = self.level_shape(level)
        if any(hi > n for (_, hi), n in zip(normalized, shape, strict=True)):
            raise ValueError(
                f"patch {normalized} exceeds level-{level} domain shape {shape}"
            )
        ratio = self.level_ratio(level)
        if any(lo % r or hi % r for (lo, hi), r in zip(normalized, ratio, strict=True)):
            raise ValueError(
                f"level-{level} patch bounds must align to level-{level - 1} cells"
            )
        if any(_overlap(normalized, other) for other in self._near(level, normalized)):
            raise ValueError(
                f"patch {normalized} overlaps an existing level-{level} patch"
            )
        # every cell of the level below that the patch refines is in a patch there
        coarse = _coarsen_box(normalized, ratio)
        covered = sum(
            _shared_cells(coarse, parent) for parent in self._near(level - 1, coarse)
        )
        if covered != _shared_cells(coarse, coarse):
            raise ValueError(
                f"patch {normalized} is not contained in the level-{level - 1} patches"
            )
        patch = self._new_patch(level, normalized, ranks)
        self._schedules.clear()
        self._schedule_signatures.clear()
        self._default_halo.clear()
        self._default_restrict.clear()
        self._flats.clear()
        self._geometries.clear()
        self._fast_geometries.clear()
        self._fast_capable_flag = None
        self._placements.clear()
        self._patch_meta = None
        self._marker_nodes = None
        self._marker_cache.clear()
        self._locators = None
        self._fast_transfer_meta = None
        self._fast_transfer_owners = None
        self._fast_dist_meta = {}
        self._fast_base_meta = None
        self._fast_base_patches = None
        self._fast_base_single_ok = None
        self._fast_single_patches = False
        self._fast_tag_cache = None
        if patch.is_local:
            for name, spec in self._field_specs.items():
                patch._fields[name] = self._zeros(patch, spec)
        self._patches.append(patch)
        entry = self._boxes.get(level)
        if entry is None:
            entry = ([], BoxIndex())
            self._boxes[level] = entry
        boxes, index = entry
        if index is None:
            index = BoxIndex(boxes)
            self._boxes[level] = (boxes, index)
        boxes.append(normalized)
        index.add(normalized)
        return patch

    def _spec(self, name: FieldLike) -> dict[str, Any]:
        """The options of `allocate_field` of a field, given by name or storage."""
        from patchwork.mesh.schedules import field_spec

        return field_spec(self, name)

    def centering(self, name: FieldLike) -> str:
        """Where the values of field ``name`` sit: one of `CENTERINGS` (see `staggering`)."""
        return self._spec(name)["centering"]

    def num_components(self, name: FieldLike) -> int | None:
        """The components of field ``name``, or None for a scalar field without the axis."""
        return self._spec(name).get("num_components")

    def _needs_scalar(self, name: FieldLike, what: str) -> None:
        """Raise unless field ``name`` has one value per point, as ``what`` needs."""
        spec = self._field_specs.get(name) or self._spec(name)
        count = spec.get("num_components")
        if count is not None:
            raise NotImplementedError(
                f"{what} takes scalar fields, and field {name!r} has "
                f"num_components={count}"
            )

    def _shared_schedule(self, kind: str, key: Any, build: Any) -> Any:
        """A schedule shared by fields of one geometry, cleared like the rest."""
        full_key = (kind, key)
        signature = (
            self.periodic,
            self.base_shape,
            self.refinement_ratio,
            len(self._patches),
        )
        if (
            full_key in self._schedules
            and self._schedule_signatures.get(full_key) == signature
        ):
            return self._schedules[full_key]
        with sp.region("patchwork.build_schedule", tags=PROFILE_TAGS):
            found = build()
        self._schedules[full_key] = found
        self._schedule_signatures[full_key] = signature
        return found

    def _field_blocks(
        self, name: FieldLike
    ) -> dict[int, tuple[list[tuple[int, IndexBox]], bool]]:
        """`field_blocks`, kept for all fields of one centering, halo and split."""
        from patchwork.mesh.schedules import geometry_key

        return self._shared_schedule(
            "blocks", geometry_key(self, name), lambda: field_blocks(self, name)
        )

    def _schedule(self, kind: str, name: str, build: Any) -> Any:
        if name not in self._field_specs:
            raise KeyError(f"hierarchy has no field {name!r}")
        key = (kind, name)
        signature = (
            self.periodic,
            self.base_shape,
            self.refinement_ratio,
            len(self._patches),
        )
        if key in self._schedules and self._schedule_signatures.get(key) == signature:
            return self._schedules[key]
        with sp.region("patchwork.build_schedule", tags=PROFILE_TAGS):
            found = build(self, name)
        self._schedules[key] = found
        self._schedule_signatures[key] = signature
        return found

    def allocate_field(
        self,
        name: str,
        *,
        dtype: Any = float,
        halo: int = 1,
        split: Any = 0,
        centering: str = "cell",
        conservative: bool = False,
        num_components: int | None = None,
        units: str | None = None,
        long_name: str | None = None,
    ) -> None:
        """Allocate a named zero-filled field on every existing patch.

        A patch's arrays exist on the ranks that hold it. The default splits
        them over those ranks along the first axis (which then needs at least
        one cell per rank). Use ``split=None`` to replicate them instead. With
        ``centering="node"`` the values sit on the cell corners: a patch of
        ``(nx, ny)`` cells holds ``(nx + 1, ny + 1)`` of them, and patches that
        touch or nest share the nodes they have in common.

        A face- or edge-centered field (``"x-face"``, ``"y-edge"``, ...;
        `staggering`) is a node along some axes and a cell centre along the
        others: an ``x``-face of a patch of ``(nx, ny, nz)`` cells holds
        ``(nx + 1, ny, nz)`` values, an ``x``-edge ``(nx, ny + 1, nz + 1)``.
        Patches share the faces and edges on their common boundaries as they do
        the nodes. `exchange_halos`, `restrict` and `regrid` treat each axis by
        its kind: restriction takes the mean of the fine points over the cell
        axes and the coinciding fine point along the node axes (the mean value
        over a coarse face, the mean along a coarse edge), so with a vector
        potential on the edges the flux of its curl through a coarse face is
        the sum of the fine fluxes. They are Cartesian only.

        A ``conservative`` field is an amount per area, such as a density, whose
        integral (`integral`) `regrid` keeps: it is restricted
        before a regrid, and the cells of new patches are filled from the level
        below so that the fine cells of a coarse cell keep its mean. It must be
        cell-centered.

        With ``num_components`` every point holds that many values, on a last axis of the
        patch arrays that is never split and has no halo: a vector or a tensor whose
        components sit at the same points. Every operation treats each component as a
        scalar field of its own, and `exchange_halos` sends all of them in the messages of
        one. ``num_components=1`` gives an axis of length 1; without it there is none.

        ``units`` and ``long_name`` label the field in `to_xarray` and in the file of
        `save`; patchwork computes nothing with them.
        """
        if getattr(self, "_deferred_patches", None) is not None or getattr(
            self, "_deferred_fields", None
        ):
            self._materialize()
        self._fast_tag_cache = None
        if not name or name in self._field_specs:
            raise ValueError(f"field name must be non-empty and unique, got {name!r}")
        staggering(centering, self.ndim)  # checks it
        if self.cylindrical and centering not in ("cell", "node"):
            raise NotImplementedError(
                f"{centering}-centered fields are Cartesian only, not in r–z"
            )
        if conservative and centering != "cell":
            raise ValueError("a conservative field must be cell-centered")
        # loads the kernels of the halos now, so that the first exchange does not wait for them
        import patchwork.mesh.halos  # noqa: F401
        from patchwork.mesh.schedules import checked_components

        checked_components(num_components)
        spec = {
            "dtype": dtype,
            "halo": halo,
            "split": split,
            "centering": centering,
            "conservative": bool(conservative),
            "num_components": None if num_components is None else int(num_components),
            "units": units,
            "long_name": long_name,
        }
        arrays = {id(p): self._zeros(p, spec) for p in self._patches if p.is_local}
        self._field_specs[name] = spec
        if getattr(self, "_fast_fields_ok", True) and (
            centering != "cell" or conservative or np.dtype(dtype) != _FLOAT64
        ):
            self._fast_fields_ok = False
        for patch in self._patches:
            if patch.is_local:
                patch._fields[name] = arrays[id(patch)]
        if spec["halo"]:
            # build the flat storage and the default shared schedules now, so the
            # first exchange/restriction does not pay for loading or geometry
            from patchwork.mesh.halos import HaloExchange, Restriction
            from patchwork.mesh.schedules import _patch_meta, field_key, flat_field

            flat_field(self, name).stale_halos = False  # zeros everywhere
            _patch_meta(self)
            halo_key = (
                field_key(self, name),
                field_key(self, name),
                None,
                "bilinear",
            )
            halo_schedule = self._shared_schedule(
                "halo",
                halo_key,
                lambda: HaloExchange(self, name),
            )
            restrict_schedule = self._shared_schedule(
                "restrict",
                (field_key(self, name),),
                lambda: Restriction(self, name),
            )
            signature = (
                self.periodic,
                self.base_shape,
                self.refinement_ratio,
                len(self._patches),
            )
            self._default_halo[name] = (signature, halo_schedule)
            self._default_restrict[name] = (signature, restrict_schedule)

    def _halo_schedule(
        self,
        name: FieldLike,
        level: int | None,
        below: FieldLike | None,
        interpolation: str,
    ) -> Any:
        from patchwork.mesh.halos import HaloExchange
        from patchwork.mesh.schedules import field_key

        below_name = name if below is None else below
        key = (
            field_key(self, name),
            field_key(self, below_name),
            level,
            interpolation,
        )
        return self._shared_schedule(
            "halo",
            key,
            lambda: HaloExchange(
                self, name, level=level, below=below, interpolation=interpolation
            ),
        )

    def _restrict_schedule(self, name: FieldLike) -> Any:
        from patchwork.mesh.halos import Restriction
        from patchwork.mesh.schedules import field_key

        return self._shared_schedule(
            "restrict", (field_key(self, name),), lambda: Restriction(self, name)
        )

    @sp.profile(
        "patchwork.exchange_halos", tags=PROFILE_TAGS, work=rank_cells, work_unit="cell"
    )
    def exchange_halos(
        self,
        name: FieldLike,
        *,
        level: int | None = None,
        below: FieldLike | None = None,
        interpolation: str = "bilinear",
    ) -> None:
        """Fill the halo of every patch of field ``name`` from the rest of the hierarchy.

        From the patches of the same level the halo overlaps (across periodic
        faces too), else by interpolation of the level below, and
        between the ranks of each patch. Halo points outside the domain are
        left for the boundary conditions. Collective over ``comm``; the
        schedule is built at the first call and kept until a patch is added.
        The halo may be wider than a periodic axis (one layer of cells), but
        not than the blocks of a patch split over ranks. See `HaloExchange`.

        With ``level``, only the halos of the patches of that level are filled.
        With ``below``, the values interpolated from the level below are those
        of field ``below`` (of the same centering) instead: for a level that
        takes several time steps for one of the level below (subcycling), a
        field that holds the level below at the time in between.

        ``interpolation="quadratic"`` interpolates the level below with three
        points per axis (biquadratic in 2D, triquadratic in 3D) instead of two:
        the halo values are third order, so a second difference across a
        coarse-fine edge (the 5-point Laplacian of a node potential, its
        current) is first order instead of O(1). The patch's own points,
        among them the nodes it shares with the level below, keep their
        values. Each interpolation has its own schedule.

        A field with components (`allocate_field`) sends all of them in the messages of
        a scalar one; ``below`` must have as many.
        """
        if (
            isinstance(name, str)
            and level is None
            and below is None
            and interpolation == "bilinear"
        ):
            signature = (
                self.periodic,
                self.base_shape,
                self.refinement_ratio,
                len(self._patches),
            )
            cached = self._default_halo.get(name)
            if cached is not None and cached[0] == signature:
                schedule = cached[1]
            else:
                schedule = self._halo_schedule(name, None, None, "bilinear")
                self._default_halo[name] = (signature, schedule)
            schedule.execute(name=name, below=name)
            self.storage(name).stale_halos = False
            return
        if below is not None and self.centering(below) != self.centering(name):
            raise ValueError(
                f"field {below!r} is {self.centering(below)}-centered, "
                f"{name!r} is {self.centering(name)}-centered"
            )
        schedule = self._halo_schedule(name, level, below, interpolation)
        schedule.execute(name=name, below=name if below is None else below)
        if not (isinstance(name, str) and isinstance(below, (str, type(None)))):
            schedule.forget()  # it may be registered nowhere: do not keep its values
        if level is None and below is None:
            self.storage(name).stale_halos = False

    @sp.profile(
        "patchwork.restrict", tags=PROFILE_TAGS, work=rank_cells, work_unit="cell"
    )
    def restrict(self, name: FieldLike, *, level: int | None = None) -> None:
        """Give the points of field ``name`` under finer patches the fine values.

        The mean of the fine cells (cell-centered) or the coinciding fine node
        (node-centered), finest level first. With ``level``, only the points
        of that level under the next finer one (a level that has caught up
        with the finer ones when they subcycle). Collective over ``comm``;
        call `exchange_halos` after it for the halos. See
        `Restriction`.
        """
        self.storage(name).stale_halos = True
        if not isinstance(name, str):
            self._restrict_schedule(name).execute(level=level, name=name)
            return
        signature = (
            self.periodic,
            self.base_shape,
            self.refinement_ratio,
            len(self._patches),
        )
        cached = self._default_restrict.get(name)
        if cached is not None and cached[0] == signature:
            schedule = cached[1]
        else:
            schedule = self._restrict_schedule(name)
            self._default_restrict[name] = (signature, schedule)
        schedule.execute(level=level, name=name)

    def _add_patches(
        self,
        boxes: Mapping[int, Sequence[IndexBox]],
        cost: Mapping[Any, Any] | None = None,
    ) -> None:
        """Add the refined ``boxes`` of each level on the ranks ``placement`` gives them."""
        if self.placement in ("morton", "hilbert") or (
            self.placement == "balanced" and cost is not None
        ):
            from patchwork.mesh.regrid import box_costs, curve_ranks, knapsack_ranks

            weights, load = None, list(self.cells_on_rank)  # the base level
            if cost is not None:
                weights, load = box_costs(self, boxes, cost)
            size = self.comm.Get_size()
            if self.placement == "balanced":
                ranks = knapsack_ranks(boxes, size, load=load, weights=weights)
            else:
                ranks = curve_ranks(
                    boxes,
                    size,
                    curve=str(self.placement),
                    ratio=self.refinement_ratio,
                    load=load,
                    weights=weights,
                )
            for level in sorted(boxes):
                for box, rank in zip(boxes[level], ranks[level], strict=True):
                    self.add_patch(level, box, ranks=rank)
        else:
            for level in sorted(boxes):
                for box in sorted(boxes[level], key=lambda b: -_shared_cells(b, b)):
                    self.add_patch(level, box)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the hierarchy and its fields to one HDF5 file, for output or a restart.

        The file holds the patches with their levels and ranks, the geometry, every field
        without its halos, and ``attrs`` (rank 0's). `load` reads it. Collective: with an
        MPI-enabled build of h5py every rank writes its own blocks; with an ordinary one
        rank 0 writes the file and receives a few MB at a time. A file of
        this name is replaced once the new one is complete. An error raises on every rank,
        except where the other ranks cannot be reached: when one fails while all write with
        an MPI-enabled h5py (a full disk), or inside a gather (no memory), it prints its
        message and ends the job with ``comm.Abort``. Needs h5py (``patchwork-amr[hdf5]``).
        """
        from patchwork.mesh.output import save

        save(self, path)

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        comm: Any = None,
        placement: str | Callable[[int, IndexBox], Any] | None = None,
        map: Any = None,
        fields: str | Sequence[str] | None = None,
        fill_halos: bool = False,
    ) -> AMRHierarchy:
        """The hierarchy in a file written by `save`, on any number of ranks.

        Collective over ``comm``. On as many ranks as it was saved from, every patch is on
        the ranks it was on; on another number, the saved ``placement`` rule places the
        patches again, as does ``placement`` if it is given. A patch that is too narrow to
        split over all ranks (``placement="all"``) raises as it does in `allocate_field`:
        load it with ``placement="balanced"`` or another rule of one rank per patch. A placement function and
        a coordinate map that is not registered (`patchwork.maps.register_map`) are not in
        the file: pass them again as ``placement`` (not needed on one rank) and ``map``. ``fields`` are the fields to read, by default
        all of them. The halos are zero, as after `regrid`, unless ``fill_halos``.
        """
        from patchwork.mesh.output import load

        return load(
            cls,
            path,
            comm=comm,
            placement=placement,
            map=map,
            fields=fields,
            fill_halos=fill_halos,
        )

    def to_xarray(
        self,
        *,
        level: int | None = None,
        patch: Patch | None = None,
        fields: str | Sequence[str] | None = None,
        length_units: str | None = None,
        composite: bool = False,
        root: int | None = None,
    ) -> xr.Dataset | None:
        """The fields of one ``level``, or of one ``patch``, as an ``xarray.Dataset``.

        The dimensions are ``x, y, z`` (``r, z`` in r–z) for cell centres and ``x_node``,
        ... for nodes, so fields of any centering share one dataset. On a mapped hierarchy
        they are the logical ``xi, eta, zeta``, and the physical position of every point is
        in the coordinates ``x, y, z`` (``x_node``, ... ``x_x_face``, ... for the other
        centerings). The nodes are always there, also without a nodal field: they are the
        corners of the cells, for a picture or a file of the grid
        (``plasma_data.write_vtk``). Fields carry the ``units`` and ``long_name`` of `allocate_field`,
        lengths the ``length_units`` given here, and the dataset ``attrs``. The components
        of a field with ``num_components`` are its last dimension, ``component``
        (``component_2``, ``component_3``, ... where the fields differ in their number).

        A level is one array over the smallest box around its patches, NaN where it has no
        patch (integer fields become floats there); where patches share a node it has the
        value of the first of them in `patches`. With ``composite`` it covers the whole
        domain instead: where the level has no patch, each cell has the value of the finest
        coarser cell around it, as for a picture of the solution. That is for cell-centred
        fields, and the level itself needs no patches.

        Collective, like `gather`: with ``root`` the other ranks get ``None``. Needs xarray
        (``patchwork-amr[xarray]``).
        """
        from patchwork.mesh.output import to_xarray

        return to_xarray(
            self,
            level=level,
            patch=patch,
            fields=fields,
            length_units=length_units,
            composite=composite,
            root=root,
        )

    def show(self, field: str | None = None, **options: Any) -> Any:
        """Draw the cells of all patches in physical space, colored by ``field`` or by level.

        Coarse cells below a finer patch are left out. A 2D hierarchy is a Matplotlib
        figure, a 3D one a Plotly surface to rotate, a torus open for a quarter. A field on
        nodes, faces or edges is shown as its mean over each cell. The options are those of
        ``plasma_plots.mapped_domains.plot_mapped_domain``: ``component``, ``cmap``,
        ``clim``, ``cut`` (the logical ranges left out, ``None`` for nothing), ``grid`` (the
        most lines along an axis), ``title``, ``ax``, ``backend``. Returns its
        ``PlotResult``, to ``save``. Needs the ``plot`` extra. For a very large mesh write
        the patches with ``plasma_data.write_vtk``; `plot_patches` draws in logical
        coordinates, and a line plot in 1D.

        Collective, like `gather`: rank 0 draws.

        Examples:
        --------
        >>> mesh.show()
        >>> mesh.show("phi", cmap="RdBu_r").save("phi.html")
        """
        from patchwork._show import show  # noqa: PLC0415

        return show(self, field, **options)

    def corners(self) -> np.ndarray:
        """The lower and the upper corner of every patch, an ``(n, 2 ndim)`` array.

        The rows are ``x0, y0, x1, y1`` in 2D, in the order of `patches`, base patches
        included: the outlines of the patches, as ``plasma_plots`` draws them over a field
        (``overlays={"cells": mesh.corners()}``). The positions are those of
        `node_positions`, logical ones on a mapped hierarchy.
        """
        bounds = [patch.physical_bounds(self) for patch in self.patches]
        return np.array([[ends[i] for i in (0, 1) for ends in box] for box in bounds])

    def _unchanged_raw_boxes(
        self,
        boxes_patch: np.ndarray,
        levels_patch: np.ndarray,
        owners_patch: np.ndarray,
        npatches: int,
    ) -> bool:
        """Whether raw refined boxes and their owners match this hierarchy exactly."""
        meta = getattr(self, "_fast_transfer_meta", None)
        owners = getattr(self, "_fast_transfer_owners", None)
        if meta is None or owners is None:
            return False
        old_boxes, old_levels, count = meta
        if (
            count != npatches
            or len(old_levels) != len(levels_patch)
            or len(owners) != npatches
        ):
            return False
        return (
            boxes_patch.tobytes() == old_boxes.tobytes()
            and levels_patch.tobytes() == old_levels.tobytes()
            and owners_patch.tobytes() == owners.tobytes()
        )

    def _fast_move_2d(
        self,
        new: AMRHierarchy,
        fields: Sequence[str] | None,
    ) -> AMRHierarchy:
        """Move the fields of a fast-rebuilt hierarchy, then return it."""
        serial = self.comm.Get_size() == 1
        flat_field = _FLAT_FIELD
        halos = new._fast_halos
        names = [name for name in self._field_specs if fields is None or name in fields]
        if not names:
            return new
        try:
            global _FAST_TRANSFER_KERNEL
            from patchwork.mesh.transfer import transfer_ratios

            raw = _FAST_TRANSFER_KERNEL
            if raw is None:
                from patchwork.kernels.transfer_cells_2d import kernel

                raw = kernel
                _FAST_TRANSFER_KERNEL = raw
            if serial:
                old_boxes, old_levels = _grid_meta(self)
                boxes_meta, levels_meta, _ = new._fast_transfer_meta
                ratios = transfer_ratios(new, int(levels_meta.max(initial=0)))
                base_x, base_y = int(new.base_shape[0]), int(new.base_shape[1])
                old_halos = getattr(self, "_fast_halos", None)
                for name in names:
                    old_flat = flat_field(self, name)
                    new_flat = new._flats[name]
                    old_data, new_data = host_copies(old_flat.data, new_flat.data)
                    if old_halos is not None and name in old_halos:
                        halo = old_halos[name]
                    else:
                        halo = self.patches[0].field(name).layout.halo
                    tables = (
                        old_boxes,
                        old_levels,
                        old_flat.offsets,
                        int(halo[0]),
                        int(halo[1]),
                        boxes_meta,
                        levels_meta,
                        new_flat.offsets,
                        halos[name][0],
                        halos[name][1],
                        base_x,
                        base_y,
                        ratios,
                    )
                    if new_flat.components == 1:
                        raw(old_data, new_data, *tables)
                    else:
                        each_component(
                            old_data,
                            new_data,
                            new_flat.components,
                            lambda source, target, tables=tables: raw(
                                source, target, *tables
                            ),
                        )
                    to_target(new_data, new_flat.data)
            else:
                moved = _transfer_distributed_2d(self, new, names, raw)
                if not moved:
                    from patchwork.mesh.transfer import transfer

                    transfer(self, new, names)
        except Exception:  # noqa: BLE001 -- fall back to the general transfer
            from patchwork.mesh.transfer import transfer

            transfer(self, new, names)
        return new

    def _fast_rebuilt_2d_raw(
        self,
        new: AMRHierarchy,
        raw_boxes: Any,
        fields: Sequence[str] | None,
    ) -> AMRHierarchy:
        """Build a fast-rebuilt hierarchy from raw kernel boxes and place them."""
        size_comm = self.comm.Get_size()
        serial = size_comm == 1
        comm = self.comm
        rank_me = 0 if serial else self.comm.Get_rank()
        base_patches = getattr(self, "_fast_base_patches", None)
        if base_patches is None:
            base_patches = self.patches_at_level(0)
            self._fast_base_patches = base_patches
        base_meta = getattr(self, "_fast_base_meta", None)
        if base_meta is None:
            base_boxes_arr = np.array(
                [
                    (
                        patch.box[0][0],
                        patch.box[0][1],
                        patch.box[1][0],
                        patch.box[1][1],
                    )
                    for patch in base_patches
                ],
                dtype=np.int64,
            )
            base_owners_arr = np.array(
                [patch.ranks[0] for patch in base_patches], dtype=np.int64
            )
            base_meta = (base_boxes_arr, base_owners_arr)
            self._fast_base_meta = base_meta
        base_boxes_arr, base_owners_arr = base_meta
        counts = raw_boxes.counts
        npatches = len(base_patches) + sum(
            int(counts[level]) for level in range(1, raw_boxes.top + 1)
        )
        patch_storage = np.empty(6 * npatches, dtype=np.int64)
        boxes_patch = patch_storage[: 4 * npatches].reshape(npatches, 4)
        levels_patch = patch_storage[4 * npatches : 5 * npatches]
        owners_patch = patch_storage[5 * npatches : 6 * npatches]
        slot_comm = (
            [comm]
            if serial
            else [MPI.COMM_SELF if r == rank_me else None for r in range(size_comm)]
        )
        new._patches = []
        new._ordered = None
        new._deferred_patches = (
            "arrays",
            boxes_patch,
            levels_patch,
            owners_patch,
            tuple(slot_comm),
        )
        cache = new._layout_cache
        halos: dict[str, tuple[int, int]] = {}
        field_cache = getattr(self, "_fast_field_cache", None)
        if field_cache is None:
            field_cache = {}
        new._fast_field_cache = field_cache
        deferred: dict[str, Any] = {}
        checked_unchanged = False
        for name, spec in self._field_specs.items():
            new._field_specs[name] = dict(spec)
            entry = field_cache.get(name)
            if entry is None:
                split = spec["split"]
                halo = spec["halo"]
                split_key = (
                    split
                    if isinstance(split, (int, type(None), tuple))
                    else repr(split)
                )
                halo_key = halo if isinstance(halo, (int, tuple)) else repr(halo)
                spec_key = (split_key, halo_key, spec.get("num_components"))
                shape_cache = cache.get(spec_key)
                if shape_cache is None:
                    shape_cache = {}
                    cache[spec_key] = shape_cache
                template = cache.get(("template", spec_key))
                if template is None:
                    first_box = base_patches[0].box
                    first_shape = (
                        first_box[0][1] - first_box[0][0],
                        first_box[1][1] - first_box[1][0],
                    )
                    layout_comm = comm if serial else MPI.COMM_SELF
                    template = mpa.Layout(
                        first_shape,
                        comm=layout_comm,
                        split=split,
                        halo=halo,
                    )
                    cache[("template", spec_key)] = template
                hx, hy = int(template._halo[0]), int(template._halo[1])
                entry = (shape_cache, template, hx, hy)
                field_cache[name] = entry
            else:
                shape_cache, template, hx, hy = entry
            halos[name] = (hx, hy)
            (
                dist_boxes,
                dist_levels,
                dist_offsets,
                flat_offsets,
                chunk_array,
                starts_array,
                cell_counts,
            ) = _REBUILD_META(
                self,
                base_boxes_arr,
                base_owners_arr,
                raw_boxes,
                hx,
                hy,
                boxes_patch,
                levels_patch,
                owners_patch,
            )
            new._fast_transfer_owners = owners_patch
            if not checked_unchanged:
                checked_unchanged = True
                if (
                    fields is None
                    and new.placement == self.placement
                    and self._unchanged_raw_boxes(
                        boxes_patch, levels_patch, owners_patch, npatches
                    )
                ):
                    return self
            chunks = chunk_array
            starts = starts_array
            new._cells_on_rank = cell_counts.astype(np.float64).tolist()
            if serial:
                new._fast_transfer_meta = (boxes_patch, levels_patch, npatches)
            else:
                new._fast_dist_meta[name] = (
                    dist_boxes,
                    dist_levels,
                    dist_offsets,
                    chunks,
                    starts,
                )
            total_local = int(chunks[rank_me])
            old_flat = self._flats.get(name)
            if old_flat is not None and isinstance(old_flat.data, np.ndarray):
                module: Any = np
            else:
                module = xp
            values = max(total_local, 1) * int(spec.get("num_components") or 1)
            flat = module.zeros(values, dtype=spec["dtype"])
            new._flats[name] = _FLAT_CLASS(
                new, new._field_specs[name], flat, flat_offsets, name
            )
            deferred[name] = (shape_cache, template, hx, hy, flat_offsets)
        new._deferred_fields = deferred
        new._fast_halos = halos
        return self._fast_move_2d(new, fields)

    def _fast_rebuilt_2d(
        self,
        boxes: Mapping[int, Sequence[IndexBox]],
        placement: Any,
        cost: Mapping[Any, Any] | None,
        fill_halos: bool,
        fields: Sequence[str] | None,
    ) -> AMRHierarchy | None:
        """The compiled 2D cell-centered fast construction, or None to fall back.

        Allocates every field as one flat array already sliced into the patches
        (the layout of a shape is kept along the chain), and moves the fields with
        the compiled 2D cell transfer. With single-rank patches under MPI it
        moves the fields between the ranks and distributes the patches as
        ``placement="balanced"`` does.
        """
        size_comm = self.comm.Get_size()
        resolved = self.placement if placement is None else placement
        fast_ok = getattr(self, "_fast_rebuilt_geometry_ok", None)
        if fast_ok is None:
            fast_ok = not (
                self.ndim != 2
                or self.mapped
                or self.graded
                or self.cylindrical
                or any(self.periodic)
                or self.max_cells_per_rank is not None
                and size_comm > 1
            )
            self._fast_rebuilt_geometry_ok = fast_ok
        if (
            not fast_ok
            or fill_halos
            or cost is not None
            or resolved not in ("all", "balanced")
            or (size_comm > 1 and resolved != "balanced")
        ):
            return None
        fields_ok = getattr(self, "_fast_fields_ok", None)
        if fields_ok is None:
            fields_ok = True
            for spec in self._field_specs.values():
                if (
                    spec["centering"] != "cell"
                    or spec["conservative"]
                    or np.dtype(spec["dtype"]) != _FLOAT64
                ):
                    fields_ok = False
                    break
            self._fast_fields_ok = fields_ok
        if not fields_ok:
            return None
        serial = size_comm == 1
        base_patches = getattr(self, "_fast_base_patches", None)
        if base_patches is None:
            base_patches = self.patches_at_level(0)
            self._fast_base_patches = base_patches
        base_ok = getattr(self, "_fast_base_single_ok", None)
        if base_ok is None:
            base_ok = serial or all(len(patch.ranks) == 1 for patch in base_patches)
            self._fast_base_single_ok = base_ok
        if not base_ok:
            return None
        global _FLAT_CLASS, _FLAT_FIELD
        if _FLAT_FIELD is None:
            from patchwork.mesh.schedules import HierarchyStorage, flat_field

            _FLAT_CLASS = HierarchyStorage
            _FLAT_FIELD = flat_field
        HierarchyStorage = _FLAT_CLASS
        flat_field = _FLAT_FIELD
        if fields is not None:
            unknown = set(fields) - set(self._field_specs)
            if unknown:
                raise KeyError(f"hierarchy has no field {sorted(unknown)[0]!r}")
        new = AMRHierarchy.__new__(AMRHierarchy)
        new.base_shape = self.base_shape
        new.bounds = self.bounds
        new.axis_nodes = self.axis_nodes
        new._positions = {}
        new.refinement_ratio = self.refinement_ratio
        new.periodic = self.periodic
        new.geometry = self.geometry
        new.map = self.map
        new._inverse = self._inverse
        new.comm = self.comm
        new.placement = resolved
        new.max_cells_per_rank = self.max_cells_per_rank
        new._communicators = self._communicators
        new._schedules = {}
        new._schedule_signatures = {}
        new._default_halo = {}
        new._default_restrict = {}
        new._flats = {}
        new._geometries = {}
        new._fast_geometries = {}
        new._fast_capable_flag = None
        new._placements = {}
        new._point_layouts = {}
        new._patch_meta = None
        new._marker_nodes = None
        new._marker_cache = {}
        new._locators = None
        new._device_copies = xp.memory.DeviceCopies()
        new._field_specs = {}
        new._fast_fields_ok = True
        new.attrs = dict(self.attrs)
        new._full_domain_2d = getattr(self, "_full_domain_2d", None)
        new._fast_dist_meta = {}
        new._fast_single_patches = True
        new._fast_base_single_ok = True
        new._fast_tag_prepare = True
        new._fast_rebuilt_geometry_ok = True
        layout_cache = getattr(self, "_layout_cache", None)
        if layout_cache is None:
            layout_cache = {}
            self._layout_cache = layout_cache
        new._layout_cache = layout_cache
        if getattr(boxes, "is_raw_boxes", False):
            try:
                return self._fast_rebuilt_2d_raw(new, boxes, fields)
            except Exception:  # noqa: BLE001 -- fall back to the general rebuild
                return None
        comm = self.comm
        base_boxes = [patch.box for patch in base_patches]
        dist_order: list[int] = []
        owner_ids: list[int] = []
        local_indices: list[int] = []
        dist_dboxes: Any = None
        dist_dlevels: Any = None
        if serial:
            rank_me = 0
            slot_comm = [comm]
            records = [(box, 0, 0) for box in base_boxes]
            for level in sorted(boxes):
                records.extend((box, level, 0) for box in sorted(boxes[level]))
            total_cells = 0
            for box, _level, _owner in records:
                (x0, x1), (y0, y1) = box
                total_cells += (x1 - x0) * (y1 - y0)
            cells_on_rank = [float(total_cells)]
        else:
            rank_me = self.comm.Get_rank()
            slot_comm = [
                MPI.COMM_SELF if r == rank_me else None for r in range(size_comm)
            ]
            loads = [0.0] * size_comm
            records = []
            for patch in base_patches:
                ranks = patch.ranks
                owner = ranks[0]
                box = patch.box
                (x0, x1), (y0, y1) = box
                loads[owner] += (x1 - x0) * (y1 - y0)
                records.append((box, 0, owner))
            for level in sorted(boxes):
                level_boxes = boxes[level]
                ordered = sorted(
                    level_boxes,
                    key=lambda b: -((b[0][1] - b[0][0]) * (b[1][1] - b[1][0])),
                )
                local_records = []
                for box in ordered:
                    (x0, x1), (y0, y1) = box
                    cells = (x1 - x0) * (y1 - y0)
                    owner = loads.index(min(loads))
                    loads[owner] += cells
                    local_records.append((box, level, owner))
                local_records.sort()
                records.extend(local_records)
            cells_on_rank = loads
        new._patches = []
        new._ordered = None
        new._cells_on_rank = cells_on_rank
        new._deferred_patches = ("records", records, tuple(slot_comm))
        if serial:
            boxes_meta = np.array(
                [(b[0][0], b[0][1], b[1][0], b[1][1]) for b, _level, _owner in records],
                dtype=np.int64,
            )
            levels_meta = np.array(
                [level for _box, level, _owner in records], dtype=np.int64
            )
            new._fast_transfer_meta = (boxes_meta, levels_meta, len(records))
        else:
            owner_ids = [record[2] for record in records]
            dist_order = sorted(range(len(owner_ids)), key=owner_ids.__getitem__)
            dist_dboxes = np.array(
                [
                    (
                        records[i][0][0][0],
                        records[i][0][0][1],
                        records[i][0][1][0],
                        records[i][0][1][1],
                    )
                    for i in dist_order
                ],
                dtype=np.int64,
            )
            dist_dlevels = np.array([records[i][1] for i in dist_order], dtype=np.int64)
            local_indices = [
                number for number, owner in enumerate(owner_ids) if owner == rank_me
            ]
            new._fast_transfer_meta = None
        new._fast_transfer_owners = (
            np.zeros(len(records), dtype=np.int64)
            if serial
            else np.array([record[2] for record in records], dtype=np.int64)
        )
        # one flat array per field, split into each patch's storage without a copy;
        # the patch objects and array wrappers are made when they are first read
        cache = new._layout_cache
        halos: dict[str, tuple[int, int]] = {}
        field_cache = getattr(self, "_fast_field_cache", None)
        if field_cache is None:
            field_cache = {}
        new._fast_field_cache = field_cache
        n_patches = len(records)
        deferred: dict[str, Any] = {}
        for name, spec in self._field_specs.items():
            new._field_specs[name] = dict(spec)
            entry = field_cache.get(name)
            if entry is None:
                split = spec["split"]
                halo = spec["halo"]
                split_key = (
                    split
                    if isinstance(split, (int, type(None), tuple))
                    else repr(split)
                )
                halo_key = halo if isinstance(halo, (int, tuple)) else repr(halo)
                spec_key = (split_key, halo_key, spec.get("num_components"))
                shape_cache = cache.get(spec_key)
                if shape_cache is None:
                    shape_cache = {}
                    cache[spec_key] = shape_cache
                template = cache.get(("template", spec_key))
                if template is None:
                    layout_comm = comm if serial else MPI.COMM_SELF
                    first = records[0][0] if records else ((0, 1), (0, 1))
                    first_shape = (
                        first[0][1] - first[0][0],
                        first[1][1] - first[1][0],
                    )
                    template = mpa.Layout(
                        first_shape,
                        comm=layout_comm,
                        split=split,
                        halo=halo,
                    )
                    cache[("template", spec_key)] = template
                hx, hy = int(template._halo[0]), int(template._halo[1])
                entry = (shape_cache, template, hx, hy)
                field_cache[name] = entry
            else:
                shape_cache, template, hx, hy = entry
            halos[name] = (hx, hy)
            sizes = [
                (box[0][1] - box[0][0] + 2 * hx) * (box[1][1] - box[1][0] + 2 * hy)
                for box, _level, _owner in records
            ]
            offsets_list = [-1] * n_patches
            if serial:
                total = 0
                for number, size in enumerate(sizes):
                    offsets_list[number] = total
                    total += size
            else:
                owner_offsets = []
                chunks = [0] * size_comm
                running = 0
                for position in dist_order:
                    size = sizes[position]
                    owner_offsets.append(running)
                    running += size
                    chunks[owner_ids[position]] += size
                dist_offsets = np.array(owner_offsets, dtype=np.int64)
                starts = []
                running = 0
                for chunk in chunks:
                    starts.append(running)
                    running += chunk
                new._fast_dist_meta[name] = (
                    dist_dboxes,
                    dist_dlevels,
                    dist_offsets,
                    chunks,
                    starts,
                )
                total = 0
                for number in local_indices:
                    offsets_list[number] = total
                    total += sizes[number]
            old_flat = self._flats.get(name)
            if old_flat is not None and isinstance(old_flat.data, np.ndarray):
                module: Any = np
            else:
                module = xp
            values = max(total, 1) * int(spec.get("num_components") or 1)
            flat = module.zeros(values, dtype=spec["dtype"])
            new._flats[name] = HierarchyStorage(
                new,
                new._field_specs[name],
                flat,
                np.array(offsets_list, dtype=np.int64),
                name,
            )
            deferred[name] = (
                shape_cache,
                template,
                hx,
                hy,
                offsets_list,
            )
        new._deferred_fields = deferred
        new._fast_halos = halos
        return self._fast_move_2d(new, fields)

    def _rebuilt(
        self,
        boxes: Mapping[int, Sequence[IndexBox]],
        placement: Any,
        cost: Mapping[Any, Any] | None,
        fill_halos: bool,
        fields: Sequence[str] | None = None,
    ) -> AMRHierarchy:
        """A hierarchy with this base and the refined ``boxes``, with the fields moved over."""
        fast = self._fast_rebuilt_2d(boxes, placement, cost, fill_halos, fields)
        if fast is not None:
            return fast
        if getattr(boxes, "is_raw_boxes", False):
            boxes = boxes.to_mapping()  # type: ignore[attr-defined]
        from patchwork.mesh.transfer import transfer

        base = self.patches_at_level(0)
        new = AMRHierarchy.__new__(AMRHierarchy)
        new._communicators = self._communicators
        new.__init__(  # type: ignore[misc]
            self.base_shape,  # type: ignore[arg-type]
            self.bounds,  # type: ignore[arg-type]
            refinement_ratio=self.refinement_ratio,
            periodic=self.periodic,
            base_boxes=[patch.box for patch in base],
            base_ranks=[patch.ranks for patch in base],
            placement=self.placement if placement is None else placement,
            max_cells_per_rank=self.max_cells_per_rank,
            comm=self.comm,
            geometry=self.geometry,
            axis_nodes=self.axis_nodes,
            map=self.map,
        )
        new._inverse = self._inverse
        new.attrs = dict(self.attrs)
        new._add_patches(boxes, cost)
        moved = set(self._field_specs if fields is None else fields)
        unknown = moved - set(self._field_specs)
        if unknown:
            raise KeyError(f"hierarchy has no field {sorted(unknown)[0]!r}")
        for name, spec in self._field_specs.items():
            new.allocate_field(name, **spec)
            if name not in moved:
                continue  # allocated, zero
            if spec["conservative"]:
                self.restrict(name)
        names = [name for name in self._field_specs if name in moved]
        from patchwork.mesh.transfer import transfer_cells_2d

        if not transfer_cells_2d(self, new, names):
            transfer(self, new, names)
        if fill_halos:
            for name in new.field_names:
                new.exchange_halos(name)
        return new

    def _unchanged_boxes(
        self,
        boxes: Any,
        placement: Any,
        cost: Mapping[Any, Any] | None,
        fill_halos: bool,
        fields: Sequence[str] | None,
    ) -> bool:
        """Whether a regrid would rebuild the hierarchy with the patches it already has."""
        if (
            getattr(boxes, "is_raw_boxes", False)
            or fill_halos
            or cost is not None
            or fields is not None
            or (placement is not None and placement != self.placement)
            or any(
                spec["conservative"] or spec["centering"] != "cell"
                for spec in self._field_specs.values()
            )
        ):
            return False
        wanted: dict[int, list] = {}
        for level, level_boxes in boxes.items():
            if level_boxes:
                wanted[int(level)] = sorted(level_boxes)
        current: dict[int, list] = {}
        for patch in self.patches:
            if patch.level:
                current.setdefault(patch.level, []).append(patch.box)
        if set(wanted) != set(current):
            return False
        return all(sorted(current[level]) == wanted[level] for level in wanted)

    @sp.profile(
        "patchwork.mesh.regrid", tags=PROFILE_TAGS, work=rank_cells, work_unit="cell"
    )
    @method(
        equations={
            "grow": r"\tilde T_L = \mathrm{grow}_{b}\Big(T_L \cup \mathrm{coarsen}_r\big(\mathrm{grow}_{m}(\tilde T_{L+1})\big)\Big) \cap \Omega_L, \qquad L = L_\mathrm{max}, \dots, 0",
            "allowed": r"\mathcal{A}_L = \mathrm{shrink}_{m}\big(\textstyle\bigcup \text{new boxes of } L\big) \setminus \{\text{cells with forbidden fine cells}\}",
            "boxes": r"B_{L+1} = r \cdot \mathrm{cluster}\big(\tilde T_L \cap \mathcal{A}_L\big)",
            "transfer": r"u^\mathrm{new} = \begin{cases} u^\mathrm{old} & \text{on an old patch of the level} \\ \mathcal{I}(u^\mathrm{new}_{L-1}) & \text{else} \end{cases}",
        },
        assumptions=(
            r"$b$ = `buffer`, $m$ = `nesting` (cells of the level below; the domain's edge does not count as an edge)",
            r"$\mathcal{I}$ the bilinear (renormalised) interpolation, or for a conservative field the conservative fill after a restriction",
            "the base level is kept; levels above the last tagged one are dropped",
            "halos stay zero unless `fill_halos`",
        ),
        references=(
            "[Berger and Rigoutsos, IEEE Trans. Syst. Man Cybern. 21(5) (1991)](https://ieeexplore.ieee.org/document/120081/)",
        ),
        components=(
            "patchwork.mesh.regrid.cluster",
            "patchwork.mesh.transfer.conservative_from_below",
        ),
    )
    def regrid(
        self,
        tags: Mapping[int, Any],
        *,
        method: str = "cluster",
        block_size: int | None = None,
        efficiency: float = 0.7,
        buffer: int = 1,
        nesting: int = 1,
        max_patch_size: int | None = None,
        min_patch_size: int = 1,
        forbid: Any = None,
        placement: str | Callable[[int, IndexBox], Any] | None = None,
        cost: Mapping[Any, Any] | None = None,
        fill_halos: bool = False,
        fields: Sequence[str] | None = None,
    ) -> AMRHierarchy:
        """A new hierarchy with patches over the tagged cells, and the fields moved to it.

        ``tags`` maps a level to booleans of that level's shape
        (`level_shape`): the cells that need the next finer level. Make
        them with `gradient_tags`,
        `function_tags` or by hand; each rank may tag
        from the data it holds, and the tags are combined over the ranks.

        Level by level from the coarsest, the tagged cells, grown by
        ``buffer`` cells, are covered with boxes. ``method`` says how:

        - ``"cluster"`` (the default): by `cluster`, the Berger-Rigoutsos
          algorithm (at least ``efficiency`` of their cells tagged, at most
          ``max_patch_size`` cells of the new level long): few patches, fitted
          to the tags;
        - ``"quadtree"``: by `quadtree_boxes`, the blocks of a quadtree (an
          octree in 3D), square patches of ``block_size`` cells of their level,
          aligned so that the blocks of a level are the children of those of the
          level below: more patches, all of one size, and a block is added or
          removed without moving the others. ``block_size`` defaults to 16
          rounded up to a multiple of every refinement ratio, so any ratio
          works; if given, it must be such a multiple. ``efficiency`` and
          ``max_patch_size`` do not apply.

        A level also covers, with a margin, what the finer levels need, and
        each patch keeps ``nesting`` cells of the level below between itself
        and that level's edge (the edge of the domain excepted). The base level
        stays as it is. The levels above the last tagged one are dropped.

        Every field is moved: a point takes the value of an old patch of the
        same level that has it, else the bilinear interpolation of the new
        level below. A conservative field (see `allocate_field`) is first
        restricted on this hierarchy, and its new cells are filled so that the
        fine cells of a coarse cell keep its mean: its `integral` is the
        same before and after. Halos are not filled unless ``fill_halos``
        (then `exchange_halos` runs for every field of the new
        hierarchy). ``fields`` names the fields whose values are moved
        (default: all); the others are allocated on the new hierarchy and
        zero, which saves the transfer of a field that is computed again
        right after the regrid, such as a charge deposited from the markers
        or a potential solved for.

        ``min_patch_size`` is the shortest side a patch may have, in cells of
        its own level (rounded up to whole cells of the level below): a patch
        that would be narrower is widened where there is room, so that no
        patch is one cell wide. ``forbid`` keeps patches off places a code
        cannot handle, such as a periodic seam: a mapping from a level
        (1 and up) to booleans of that level's shape (`level_shape`),
        true where no patch of that level may cover a cell, or a function of
        the cell centres ``(x, y)`` of a level that returns such booleans and
        is used for every refined level. Tags that would need a forbidden cell
        are dropped, as are those that would need patches too close to it.

        New patches are placed by ``placement`` (default: this hierarchy's):
        the largest first with ``"balanced"``, or along a space-filling curve
        with ``"morton"`` or ``"hilbert"``. With these three, ``cost`` weighs
        the patches by more than their cells (`box_costs`): a mapping from a
        level to a per-cell cost of that level's shape, in units of one cell
        (the markers of `marker_counts` times what a marker costs against a
        cell), counted in the patch where the cell is a leaf, or a mapping from
        a patch ``(level, box)`` to a measured cost (``deposit(...,
        times=...)``). ``"balanced"`` with a cost is the greedy knapsack
        (`knapsack_ranks`): the most even, without locality. Collective over ``comm``; this hierarchy is left as
        it is, except for the restriction of conservative fields.

        The boxes are made on the host, also for fields on the GPU. For 2D cell-centered
        float64 fields on a Cartesian mesh that is not periodic the values are moved there
        too: each field is copied to the host once, and the new one back.
        """
        global \
            _COMBINE_TAGS, \
            _COMBINE_TAGS_WORDS, \
            _NEW_BOXES, \
            _NEW_BOXES_KERNEL, \
            _NEW_BOXES_RAW, \
            _REBUILD_META, \
            _QUADTREE_BOXES
        if _NEW_BOXES is None or _NEW_BOXES_KERNEL is None:
            from patchwork.mesh.regrid import (
                _combine_packed_words,
                _new_boxes_2d_kernel,
                _new_boxes_2d_raw,
                _rebuild_meta_2d,
                combine_tags,
                new_boxes,
                quadtree_boxes,
            )

            _COMBINE_TAGS = combine_tags
            _COMBINE_TAGS_WORDS = _combine_packed_words
            _NEW_BOXES = new_boxes
            _NEW_BOXES_KERNEL = _new_boxes_2d_kernel
            _NEW_BOXES_RAW = _new_boxes_2d_raw
            _REBUILD_META = _rebuild_meta_2d
            _QUADTREE_BOXES = quadtree_boxes
        combine_tags = _COMBINE_TAGS
        new_boxes = _NEW_BOXES
        quadtree_boxes = _QUADTREE_BOXES
        if method not in ("cluster", "quadtree"):
            raise ValueError(f"method must be 'cluster' or 'quadtree', got {method!r}")
        if cost is not None and (
            self.placement if placement is None else placement
        ) not in (
            "balanced",
            "morton",
            "hilbert",
        ):
            raise ValueError(
                "cost weighs the patches of placement 'balanced', 'morton' or 'hilbert'"
            )
        if method == "quadtree" and max_patch_size is not None:
            raise ValueError(
                "max_patch_size does not apply to method='quadtree': "
                "every patch is one block of block_size cells"
            )
        word_tags = None
        fast_cluster = False
        tag_offsets = getattr(tags, "offsets", None)
        tag_levels = len(tag_offsets) if tag_offsets is not None else 1
        largest_ratio = max(
            max(self.level_ratio(level)) for level in range(1, max(tag_levels, 1) + 1)
        )
        if (
            method == "cluster"
            and self.ndim == 2
            and min_patch_size == 1
            and forbid is None
            and buffer >= 0
            and nesting >= 0
            and (max_patch_size is None or max_patch_size >= largest_ratio)
            and not any(self.periodic)
            and 0.0 < efficiency <= 1.0
            and getattr(tags, "words", None) is not None
            and getattr(tags, "state", [0])[0] != 2
        ):
            full = getattr(self, "_full_domain_2d", None)
            if full is None:
                base_area = sum(
                    (patch.box[0][1] - patch.box[0][0])
                    * (patch.box[1][1] - patch.box[1][0])
                    for patch in self.patches_at_level(0)
                )
                full = base_area == self.base_shape[0] * self.base_shape[1]
                self._full_domain_2d = full
            if full:
                if self.comm.Get_size() > 1:
                    word_tags = _COMBINE_TAGS_WORDS(self, tags)
                    if word_tags is not None:
                        fast_cluster = True
                else:
                    fast_cluster = True
        combined = word_tags if word_tags is not None else combine_tags(self, tags)
        if method == "quadtree":
            boxes = quadtree_boxes(
                self,
                combined,
                block_size=block_size,
                buffer=buffer,
                nesting=nesting,
                min_patch_size=min_patch_size,
                forbid=forbid,
            )
        else:
            boxes = None
            if fast_cluster:
                boxes = _NEW_BOXES_RAW(
                    self,
                    combined,
                    efficiency=efficiency,
                    buffer=buffer,
                    nesting=nesting,
                    max_patch_size=max_patch_size,
                )
                if boxes is None:
                    boxes = _NEW_BOXES_KERNEL(
                        self,
                        combined,
                        efficiency=efficiency,
                        buffer=buffer,
                        nesting=nesting,
                        max_patch_size=max_patch_size,
                    )
            if boxes is None:
                if word_tags is not None:
                    combined = combine_tags(self, tags)
                boxes = new_boxes(
                    self,
                    combined,
                    efficiency=efficiency,
                    buffer=buffer,
                    nesting=nesting,
                    max_patch_size=max_patch_size,
                    min_patch_size=min_patch_size,
                    forbid=forbid,
                )
        if self._unchanged_boxes(boxes, placement, cost, fill_halos, fields):
            return self
        return self._rebuilt(boxes, placement, cost, fill_halos, fields)

    @sp.profile("patchwork.rebalance", tags=PROFILE_TAGS)
    def rebalance(
        self,
        cost: Mapping[Any, Any] | None = None,
        *,
        placement: str = "morton",
        fill_halos: bool = False,
    ) -> AMRHierarchy:
        """The same patches placed again by ``cost``; fields moved.

        Every refined patch goes to a rank along a space-filling curve
        (``placement`` ``"morton"`` or ``"hilbert"``, `curve_ranks`) or by the
        greedy knapsack (``"balanced"``, `knapsack_ranks`), weighed by its cells
        plus the ``cost`` of its leaf cells, or by measured costs per patch, as
        in `regrid` (`box_costs`; without ``cost`` by its cells). The base
        level stays where it is. Every field is copied to the patches' new
        ranks; send the markers after them with `migrate`. The new hierarchy
        places its regrids the same way. Collective over ``comm``.
        """
        if placement not in ("balanced", "morton", "hilbert"):
            raise ValueError(
                f"rebalance places by 'balanced', 'morton' or 'hilbert', got {placement!r}"
            )
        boxes = {
            level: [patch.box for patch in self.patches_at_level(level)]
            for level in range(1, self.max_level + 1)
        }
        if placement == "balanced" and cost is None:
            cost = {}  # by cells: the knapsack, not the order of add_patch
        return self._rebuilt(boxes, placement, cost, fill_halos)

    def integral(self, name: FieldLike) -> float | np.ndarray:
        """The integral of field ``name`` over the domain, from the finest values.

        Cell-centered: the sum of value times area (in r–z: times volume,
        `cell_volumes`) over the cells that no finer patch covers.
        Node-centered: the trapezoidal rule over those cells (Cartesian only).
        Collective over ``comm``; the same value on every rank. A field with
        ``num_components`` gives an array with the integral of each.
        """
        import numpy as np

        count = self.num_components(name)
        if self.centering(name) == "node":
            if self.cylindrical:
                raise NotImplementedError(
                    "the integral of a node-centered field in r–z is not implemented"
                )
            from patchwork.spaces.nodes import CompositeNodes

            nodes = CompositeNodes(self)
            values = xp.to_numpy(nodes.from_patches(name))
            if count is None:
                return float(nodes.volumes @ values)
            columns = (values[:, c].copy() for c in range(count))
            return np.array([float(nodes.volumes @ column) for column in columns])
        total = np.zeros(count or 1)
        for patch in self.local_patches:
            array = self._array(patch, name)
            # a replicated field (split=None): every rank of the patch holds it all
            if not array.layout.split and patch.comm.Get_rank() != 0:
                continue
            # this rank's block, in the patch's level indices
            block = tuple(
                (lo + b0, lo + b1)
                for (lo, _), (b0, b1) in zip(
                    patch.box, array.layout.index_bounds, strict=False
                )  # not the components
            )
            leaf = np.ones([hi - lo for lo, hi in block], dtype=bool)
            for finer in self.patches_at_level(patch.level + 1):
                under = _coarsen_box(finer.box, self.level_ratio(finer.level))
                lo = [max(a[0], b[0]) for a, b in zip(under, block, strict=True)]
                hi = [min(a[1], b[1]) for a, b in zip(under, block, strict=True)]
                if all(a < b for a, b in zip(lo, hi, strict=True)):
                    leaf[
                        tuple(
                            slice(a - first, b - first)
                            for a, b, (first, _) in zip(lo, hi, block, strict=True)
                        )
                    ] = False
            volumes = self.cell_volumes(
                patch.level, *np.ix_(*(np.arange(lo, hi) for lo, hi in block))
            )
            local = xp.to_numpy(array.local)
            for c in range(total.size):
                values = local if count is None else local[..., c]
                total[c] += float((values * volumes)[leaf].sum())
        total = self.comm.allreduce(total, op=MPI.SUM)
        return float(total[0]) if count is None else total

    def _locator(self) -> tuple[Any, ...]:
        """The tables of `locate`: which patch holds each cell, level by level.

        Every level's table covers the bounding box of its patches and holds the
        index into `patches` of the patch over each cell, -1 where there is
        none. Returns the arguments of the ``locate_points`` kernel that describe
        the hierarchy, always for three axes (a 1D or 2D hierarchy gets one cell
        along each missing axis): the domain's bounds and periodic axes, the spacing and cell count
        of the finest level, the span of a cell of each level on the finest one per axis,
        each table's lower corner and shape, where it starts in the flat array of
        all tables, and that array. Built at the first call, kept until a patch is
        added.
        """
        import numpy as np

        if self._locators is None:
            pad = 3 - self.ndim
            finest = self.max_level
            corners, shapes, flat = [], [], []
            for level in range(finest + 1):
                members = [
                    (number, patch)
                    for number, patch in enumerate(self.patches)
                    if patch.level == level
                ]
                low = [
                    min(patch.box[axis][0] for _, patch in members)
                    for axis in range(self.ndim)
                ]
                high = [
                    max(patch.box[axis][1] for _, patch in members)
                    for axis in range(self.ndim)
                ]
                table = np.full(
                    [b - a for a, b in zip(low, high, strict=True)], -1, dtype=np.int32
                )
                for number, patch in members:
                    table[
                        tuple(
                            slice(lo - first, hi - first)
                            for (lo, hi), first in zip(patch.box, low, strict=True)
                        )
                    ] = number
                corners.append(low + [0] * pad)
                shapes.append(list(table.shape) + [1] * pad)
                flat.append(table.reshape(-1))
            offsets = np.zeros(len(flat) + 1, dtype=np.int64)
            np.cumsum([table.size for table in flat], out=offsets[1:])
            self._locators = (
                np.asarray(list(self.lower_bound) + [0.0] * pad, dtype=float),
                np.asarray(list(self.upper_bound) + [1.0] * pad, dtype=float),
                np.asarray(list(self.periodic) + [False] * pad, dtype=np.int64),
                np.asarray(list(self.spacing(finest)) + [1.0] * pad, dtype=float),
                np.asarray(list(self.level_shape(finest)) + [1] * pad, dtype=np.int64),
                np.asarray(
                    [
                        list(self.level_scale(finest, level)) + [1] * pad
                        for level in range(finest + 1)
                    ],
                    dtype=np.int64,
                ),
                np.asarray(corners, dtype=np.int64),
                np.asarray(shapes, dtype=np.int64),
                offsets,
                np.concatenate(flat),
            )
        return self._locators

    def _cells(
        self, coordinates: Sequence[Any], logical: bool = False
    ) -> tuple[Any, tuple[Any, ...], tuple]:
        """Where flat arrays of points are: patch, cell and wrapped coordinates.

        ``coordinates`` holds one flat array per axis. Returns, for each point,
        the index of the finest patch that holds it (-1 outside the domain),
        its cell on the level of that patch (level indices, one array per
        axis), and the coordinates wrapped into the domain on periodic axes.
        One pass of the compiled ``locate_points`` kernel. On a graded axis the
        wrapped coordinates are logical (`to_logical`), as the kernels of the patch
        blocks (`node_grid`) take them; ``logical`` says the coordinates are so already.
        """
        from patchwork.kernels.locate_points import kernel as locate_points

        # CuPy points: the CUDA kernel, with the tables copied to the device once
        module = xp.get_array_module(*coordinates)
        on_gpu = any(map(xp.is_gpu, (*coordinates,)))
        size = coordinates[0].size
        points = module.zeros((3, size))
        if not logical:
            coordinates = self.logical_points(coordinates)
        for axis, values in enumerate(coordinates):
            points[axis] = values
        found = module.empty(size, dtype=np.int64)
        cell = module.empty((3, size), dtype=np.int64)
        wrapped = module.empty((3, size), dtype=float)
        locator = self._locator()
        if on_gpu:
            locator = self._device_copies.get("locator", locator)
        if size:  # the compiled kernel takes no empty arrays
            locate_points(points, *locator, found, cell, wrapped)
        return found, tuple(cell[: self.ndim]), tuple(wrapped[: self.ndim])

    def as_points(self, values: Any) -> Any:
        """Coordinates as a float64 array, or as float32 if they are and the mesh is mapped.

        `logical_points` knows a point of a wall by the rounding of its coordinates, which
        a conversion to double precision would hide.
        """
        module = xp.get_array_module(values)
        values = module.asarray(values)
        if self.mapped and values.dtype == np.float32:
            return values
        return module.asarray(values, dtype=float)

    def _points(self, coordinates: Sequence[Any]) -> tuple[tuple, tuple[int, ...]]:
        """Flat arrays of the coordinates of points, and their common shape."""
        if len(coordinates) != self.ndim:
            names = ", ".join("xyz"[: self.ndim])
            raise ValueError(
                f"a {self.ndim}D hierarchy takes {self.ndim} coordinate arrays "
                f"({names}), got {len(coordinates)}"
            )
        module = xp.get_array_module(*coordinates)
        arrays = [self.as_points(module.asarray(values)) for values in coordinates]
        shape = arrays[0].shape
        if any(array.shape != shape for array in arrays):
            raise ValueError(
                "x and y must have the same shape, got "
                + " and ".join(str(array.shape) for array in arrays)
            )
        return tuple(array.reshape(-1) for array in arrays), shape

    @sp.profile("patchwork.locate", tags=PROFILE_TAGS, work=markers, work_unit="point")
    def locate(self, *coordinates: Any, logical: bool = False) -> Any:
        """The finest patch that holds each point: its index in `patches`.

        ``locate(x)`` in 1D, ``locate(x, y)`` in 2D, ``locate(x, y, z)`` in 3D: arrays of the same shape
        (physical coordinates); the result has that shape and is -1 for a point
        outside the domain, such as one in the notch of an L. Cells are half
        open, so a point on the edge between two patches belongs to the one that
        starts there; the upper faces of the domain, though, belong to the last
        cell. On a periodic axis a point outside the domain is wrapped back into
        it first. Local to every rank (every rank holds the whole hierarchy); no
        communication.

        With ``logical`` the positions are in the hierarchy's logical coordinate (as in
        `CompositeNodes.deposit`), which skips the inversion of a map or graded axis.
        """
        arrays = [xp.get_array_module(*coordinates).asarray(c) for c in coordinates]
        size = arrays[0].size
        if size <= LOCATE_CHUNK or any(a.shape != (size,) for a in arrays):
            points, shape = self._points(coordinates)
            return self._cells(points, logical)[0].reshape(shape)
        # a part at a time: the float64 points, cells and wrapped coordinates of a part take
        # about 100 bytes per point, several times what the points themselves do
        module = xp.get_array_module(*arrays)
        found = module.empty(size, dtype=np.int64)
        for start in range(0, size, LOCATE_CHUNK):
            part = slice(start, start + LOCATE_CHUNK)
            points, _ = self._points([a[part] for a in arrays])
            found[part] = self._cells(points, logical)[0]
        return found

    def _key_tables(self) -> tuple[Any, ...]:
        """The tables of `cell_key`: one block map of the finest patch of every cell."""
        cached = self._marker_cache.get("cell_keys")
        if cached is not None:
            return cached
        finest = self.max_level
        level_cells = self.level_shape(finest)
        _check_cell_key_range(
            [int(level_cells[axis]) if axis < self.ndim else 1 for axis in range(3)],
            len(self.patches),
        )
        lower, upper, periodic, spacing, cells = self._locator()[:5]
        spacing = np.concatenate(
            [spacing, 1.0 / spacing]
        )  # the CUDA version multiplies
        edges = [int(cells[axis]) for axis in range(self.ndim)]
        spans = [self.level_scale(finest, patch.level) for patch in self.patches]
        for patch, spread in zip(self.patches, spans, strict=True):
            for (lo, hi), span in zip(patch.box, spread, strict=True):
                edges.extend((int(lo * span), int(hi * span)))
        common = 0
        for value in edges:
            common = math.gcd(common, value)
        shift = (common & -common).bit_length() - 1 if common > 0 else 0
        shape = tuple(
            max(int(cells[axis]) >> shift, 1) if axis < self.ndim else 1
            for axis in range(3)
        )
        key_map = np.full(shape, -1, dtype=np.int32)
        order = sorted(range(len(self.patches)), key=lambda n: self.patches[n].level)
        for number in order:
            patch = self.patches[number]
            box = tuple(
                slice(int(lo * span) >> shift, int(hi * span) >> shift)
                for (lo, hi), span in zip(patch.box, spans[number], strict=True)
            )
            key_map[box] = number
        result = (
            lower,
            upper,
            periodic,
            spacing,
            cells,
            int(shift),
            np.ascontiguousarray(key_map).reshape(-1),
        )
        self._marker_cache["cell_keys"] = result
        return result

    @sp.profile(
        "patchwork.cell_key", tags=PROFILE_TAGS, work=markers, work_unit="point"
    )
    def cell_key(self, *coordinates: Any) -> Any:
        """The patch-and-cell key of every point, for sorting markers.

        ``cell_key(x)`` in 1D, ``cell_key(x, y)`` in 2D, ``cell_key(x, y, z)`` in 3D:
        arrays of the same shape (physical coordinates), like `locate`. A point in the
        domain gets ``(((patch * cells[0] + fine[0]) * cells[1] + fine[1]) * cells[2]
        + fine[2])`` where ``patch`` is the finest patch that holds it (`locate`) and
        ``fine`` is its cell on the finest lattice after the periodic wrap; missing axes
        have one cell and contribute 0. A point outside the domain, in a gap or
        non-finite gets ``-1``. One compiled ``cell_keys`` kernel over all points (chunks
        of `LOCATE_CHUNK` if large), local to every rank, no communication.

        Parameters
        ----------
        *coordinates : array
            One array per axis of the hierarchy, all the same shape, in physical
            coordinates.

        Returns:
        -------
        array of int64
            The key of each point, in the shape of the coordinates.

        Raises:
        ------
        ValueError
            If the number of coordinate arrays is not the dimension of the hierarchy or
            their shapes differ.
        OverflowError
            If ``patches * cells[0] * cells[1] * cells[2]`` is above ``2**63``, so the
            packed keys would not fit in int64.
        """
        flat, shape = self._points(coordinates)
        module = xp.get_array_module(*flat)
        size = flat[0].size
        keys = module.empty(size, dtype=np.int64)
        from patchwork.kernels.cell_keys import kernel as cell_keys

        tables = self._key_tables()
        if size:
            if any(map(xp.is_gpu, flat)):
                tables = self._device_copies.get("cell_keys", tables)
            for start in range(0, size, LOCATE_CHUNK):
                stop = min(start + LOCATE_CHUNK, size)
                part = slice(start, stop)
                logical = self.logical_points(tuple(a[part] for a in flat))
                x = logical[0]
                y = logical[1] if self.ndim > 1 else x
                z = logical[2] if self.ndim > 2 else x
                cell_keys(x, y, z, self.ndim, *tables, keys[part])
        return keys.reshape(shape)

    def wrap(self, points: Any) -> None:
        """Move ``points`` ``(ndim, k)`` beyond a periodic face back into the domain, in place.

        Only the points outside the domain along a periodic axis are touched. The result is in
        ``[lower, upper)`` in the type of ``points``: a point just below ``lower`` whose
        remainder rounds to ``upper`` gets the largest number below ``upper``.
        """
        module = xp.get_array_module(points)
        for axis, ((lower, upper), periodic) in enumerate(
            zip(self.bounds, self.periodic, strict=True)
        ):
            if periodic:
                row = points[axis]
                first, end, last = _limits_in(lower, upper, row.dtype)
                out = module.flatnonzero((row < first) | (row >= end))
                if out.size:
                    # in float64, as `locate`: the two agree on the side of the seam
                    beyond = row[out].astype(float) - lower
                    inside = lower + module.mod(beyond, upper - lower)
                    # what rounds to a value outside goes to the one next to it, a NaN stays
                    row[out] = module.clip(inside, float(first), float(last))

    def wrapped(self, points: Any) -> Any:
        """``points`` ``(ndim, k)`` moved into the domain along its periodic axes.

        The array itself if no point is beyond a periodic face, else a wrapped
        copy (see `wrap`).
        """
        module = xp.get_array_module(points)
        for axis, ((lower, upper), periodic) in enumerate(
            zip(self.bounds, self.periodic, strict=True)
        ):
            row = points[axis]
            if not periodic:
                continue
            first, end, _ = _limits_in(lower, upper, row.dtype)
            if bool(((row < first) | (row >= end)).any()):
                # a copy in the type of the points (float64 for integers)
                kept = points.dtype in (np.float32, np.float64)
                points = module.array(points, dtype=points.dtype if kept else float)
                self.wrap(points)
                break
        return points

    def _owners(self, found: Any, cell: tuple[Any, ...], name: FieldLike) -> Any:
        """The rank that holds the block of field ``name`` where each marker's cell starts.

        Markers on the device get a device result; those of patches on several ranks
        are placed on the host.
        """
        blocks = self._field_blocks(name)
        patches = self.patches
        # a patch on one rank: that rank, for all its markers at once
        single = np.full(len(patches) + 1, -1, dtype=np.int64)
        for number, (members, replicated) in blocks.items():
            if len(members) == 1 and not replicated:
                single[number] = members[0][0]
        module = xp.get_array_module(found)
        on_gpu = xp.is_gpu(found)
        if on_gpu:
            single = module.asarray(single)
        result = single[found]  # -1 (outside the domain) picks the last entry
        several = module.flatnonzero((result < 0) & (found >= 0))
        if on_gpu and several.size:
            host = self._owners(
                xp.to_numpy(found), tuple(xp.to_numpy(c) for c in cell), name
            )
            return module.asarray(host)
        for number, part in _by_patch(found[several]):
            chosen = several[part]
            members, replicated = blocks[number]
            if replicated:
                raise ValueError(
                    f"field {name!r} is replicated (split=None) on the several ranks "
                    f"of the level-{patches[number].level} patch {patches[number].box}: "
                    "a point has no owner; allocate it with split=0"
                )
            local = [
                c[chosen] - lo
                for c, (lo, _) in zip(cell, patches[number].box, strict=True)
            ]
            for rank, bounds in members:
                inside = np.ones(chosen.size, dtype=bool)
                for values, (a0, a1) in zip(local, bounds, strict=True):
                    inside &= (values >= a0) & (values < a1)
                result[chosen[inside]] = rank
        return result

    def _split(
        self, arguments: tuple, name: FieldLike | None, extra: int, what: str
    ) -> tuple[tuple, tuple, FieldLike]:
        """``(coordinates, the next extra arguments, name)`` of a call by position.

        ``name`` is the last positional argument unless it is given by keyword.
        """
        if name is None:
            from patchwork.mesh.schedules import HierarchyStorage

            if not arguments or not isinstance(arguments[-1], (str, HierarchyStorage)):
                raise TypeError(f"{what} needs the name of a field")
            arguments, name = arguments[:-1], arguments[-1]
        if len(arguments) != self.ndim + extra:
            names = ", ".join([*"xy"[: self.ndim], *(["charge"] if extra else [])])
            raise TypeError(
                f"{what} of a {self.ndim}D hierarchy takes ({names}, name), got "
                f"{len(arguments)} arrays"
            )
        return arguments[: self.ndim], arguments[self.ndim :], name

    def _marker_key(self, kind: str, name: FieldLike) -> tuple:
        """The key of a marker table: the same for all fields of one geometry."""
        from patchwork.mesh.schedules import geometry_key

        return (kind, geometry_key(self, name))

    def _owner_tables(self, name: FieldLike) -> tuple[Any, ...] | None:
        """The fast owner-map inputs for field ``name``, or None for the general path.

        Returns ``(lower, upper, periodic, finest_spacing, finest_cells,
        block_shift, owner_map)``: the finest lattice's geometry (its spacings and
        then their inverses) and the owner
        rank of every block of ``2**block_shift`` finest cells (-1 where no
        patch or no block holds the cell). The blocks are as large as all patch
        and rank-block boundaries allow; patches of finer levels overwrite the
        coarser ones. None on mapped, cylindrical or graded hierarchies and when
        any patch field is replicated (which `owner` refuses).
        """
        key = self._marker_key("owner", name)
        cached = self._marker_cache.get(key)
        if cached is not None:
            return cached if cached != () else None
        if (
            self.mapped
            or self.cylindrical
            or any(nodes is not None for nodes in self.axis_nodes)
        ):
            self._marker_cache[key] = ()
            return None
        blocks = self._field_blocks(name)
        if any(replicated for _, replicated in blocks.values()):
            self._marker_cache[key] = ()
            return None
        lower, upper, periodic, spacing, cells = self._locator()[:5]
        spacing = np.concatenate(
            [spacing, 1.0 / spacing]
        )  # the CUDA version multiplies
        finest = self.max_level
        spans = [self.level_scale(finest, patch.level) for patch in self.patches]
        edges = [int(cells[axis]) for axis in range(self.ndim)]
        for number, patch in enumerate(self.patches):
            for (lo, hi), span in zip(patch.box, spans[number], strict=True):
                edges.extend((int(lo * span), int(hi * span)))
            for _, bounds in blocks[number][0]:
                for axis, (a0, a1) in enumerate(bounds):
                    lo, span = patch.box[axis][0], spans[number][axis]
                    size = patch.shape[axis]
                    a0 = max(0, min(size, a0))
                    a1 = max(0, min(size, a1))
                    edges.extend((int((lo + a0) * span), int((lo + a1) * span)))
        common = 0
        for value in edges:
            common = math.gcd(common, value)
        shift = (common & -common).bit_length() - 1 if common > 0 else 0
        shape = tuple(
            max(int(cells[axis]) >> shift, 1) if axis < self.ndim else 1
            for axis in range(3)
        )
        owner_map = np.full(shape, -1, dtype=np.int32)
        order = sorted(range(len(self.patches)), key=lambda n: self.patches[n].level)
        for number in order:
            patch = self.patches[number]
            for holder, bounds in blocks[number][0]:
                box = tuple(
                    slice(
                        int((lo + max(0, min(size, a0))) * span) >> shift,
                        int((lo + max(0, min(size, a1))) * span) >> shift,
                    )
                    for (lo, _), (a0, a1), size, span in zip(
                        patch.box, bounds, patch.shape, spans[number], strict=True
                    )
                )
                owner_map[box] = holder
        result = (
            lower,
            upper,
            periodic,
            spacing,
            cells,
            int(shift),
            np.ascontiguousarray(owner_map).reshape(-1),
        )
        self._marker_cache[key] = result
        return result

    def owner(
        self, *points: Any, name: FieldLike | None = None, logical: bool = False
    ) -> Any:
        """The rank that should hold each marker: -1 outside the domain.

        ``owner(x, name)`` in 1D, ``owner(x, y, name)`` in 2D. A marker belongs
        to the rank that holds the block of field ``name`` in which the lower
        (left) corner of its cell lies, in the finest patch that holds it (see
        `locate`). That block is the one `deposit` writes into: the
        other corners of the cell are in its halo, which `accumulate_halos`
        hands on. The same for a cell-centered and a node-centered field, since
        cell ``(i, j)`` starts at node ``(i, j)``. Collective the first time for
        a field (until a patch is added), as the ranks tell each other their
        blocks; the same result on every rank for the same points.

        With ``logical`` the positions are in the hierarchy's logical coordinate (as in
        `CompositeNodes.deposit`), which skips the inversion of a map or graded axis.
        """
        coordinates, _, name = self._split(points, name, 0, "owner")
        flat, shape = self._points(coordinates)
        tables = self._owner_tables(name)
        if tables is not None:
            from patchwork.kernels.owner_points import kernel as owner_points

            module = xp.get_array_module(*flat)
            size = flat[0].size
            owners = module.empty(size, dtype=np.int32)
            if size:
                if any(map(xp.is_gpu, flat)):
                    tables = self._device_copies.get(
                        self._marker_key("owner", name), tables
                    )
                for start in range(0, size, LOCATE_CHUNK):
                    stop = min(start + LOCATE_CHUNK, size)
                    part = slice(start, stop)
                    at = self.logical_points(tuple(a[part] for a in flat))
                    x = at[0]
                    y = at[1] if self.ndim > 1 else x
                    z = at[2] if self.ndim > 2 else x
                    owner_points(x, y, z, self.ndim, *tables, owners[part])
            return owners.reshape(shape)
        found, cell, _ = self._cells(flat, logical)
        return self._owners(found, cell, name).reshape(shape)

    def owner_mask(
        self, *points: Any, name: FieldLike | None = None, rank: int | None = None
    ) -> Any:
        """Which points have ``rank`` as their owner (see `owner`).

        ``owner_mask(x, y, name=...)`` returns a bool array of the shape of the
        points: True where ``owner(x, y, name=...) == rank``, False outside the
        domain or in a gap. ``rank`` defaults to this rank. The first call for a
        field is collective, as the rank blocks are gathered for `owner`; after
        that one compiled ``owner_masks`` kernel over all points gives the mask.
        Mapped, cylindrical and graded hierarchies fall back to `owner`.

        Parameters
        ----------
        *points : array
            One array per axis of the hierarchy, all the same shape, in physical
            coordinates.
        name : str or HierarchyStorage, optional
            Field whose blocks define the owner ranks; by default the last
            positional argument as in `owner`.
        rank : int, optional
            Rank to test for; default this rank.

        Returns:
        -------
        array of bool
            True where the owner of the point is ``rank``.

        Raises:
        ------
        TypeError
            If the number of coordinate arrays is not the dimension of the
            hierarchy.
        ValueError
            If the coordinate arrays do not have the same shape.
        """
        coordinates, _, name = self._split(points, name, 0, "owner_mask")
        wanted = int(self.comm.Get_rank()) if rank is None else int(rank)
        flat, shape = self._points(coordinates)
        tables = self._owner_tables(name)
        if tables is None:
            found = self.owner(*coordinates, name=name)
            return (found >= 0) & (found == wanted)
        from patchwork.kernels.owner_masks import kernel as owner_masks

        module = xp.get_array_module(*flat)
        size = flat[0].size
        owned = module.empty(size, dtype=bool)
        if size:
            if any(map(xp.is_gpu, flat)):
                tables = self._device_copies.get(
                    self._marker_key("owner_mask", name), tables
                )
            if self.mapped or any(nodes is not None for nodes in self.axis_nodes):
                for start in range(0, size, LOCATE_CHUNK):
                    stop = min(start + LOCATE_CHUNK, size)
                    part = slice(start, stop)
                    logical = self.logical_points(tuple(a[part] for a in flat))
                    x = logical[0]
                    y = logical[1] if self.ndim > 1 else x
                    z = logical[2] if self.ndim > 2 else x
                    owner_masks(x, y, z, self.ndim, *tables, wanted, owned[part])
            else:
                x = flat[0]
                y = flat[1] if self.ndim > 1 else x
                z = flat[2] if self.ndim > 2 else x
                owner_masks(x, y, z, self.ndim, *tables, wanted, owned)
        return owned.reshape(shape)

    @sp.profile(
        "patchwork.migrate", tags=PROFILE_TAGS, work=markers, work_unit="marker"
    )
    def migrate(
        self,
        *points_and_arrays: Any,
        name: FieldLike,
        outside: str = "error",
        logical: bool = False,
    ) -> tuple[Any, ...]:
        """Send markers to the ranks that hold their patches; returns what this rank gets.

        ``migrate(x, *arrays, name=...)`` in 1D, ``migrate(x, y, *arrays,
        name=...)`` in 2D: the positions of this rank's markers (1D arrays) and
        any other per-marker data, with one row per marker (velocities as
        ``v.T`` if they are stored ``(3, n)``). Each marker goes to
        `owner` of field ``name``, with `mpiarray.migrate`. Returns
        the positions and ``arrays`` of the markers now on this rank, as given:
        those that stayed and those that arrived, ordered by the rank they came
        from. Call it again on the hierarchy `regrid` returns to move the
        markers whose patch changed ranks.

        A marker outside the domain raises ``ValueError`` on every rank with
        ``outside="error"``, or is dropped with ``outside="drop"``. Collective.

        With ``logical`` the positions are in the hierarchy's logical coordinate (as in
        `CompositeNodes.deposit`), which skips the inversion of a map or graded axis.
        The positions returned are the ones given, logical or physical.
        """
        import numpy as np

        if outside not in ("error", "drop"):
            raise ValueError(f"outside must be 'error' or 'drop', got {outside!r}")
        coordinates = points_and_arrays[: self.ndim]
        arrays = points_and_arrays[self.ndim :]
        flat, shape = self._points(coordinates)
        if len(shape) != 1:
            raise ValueError("the positions must be one-dimensional")
        for array in arrays:
            if np.shape(array)[:1] != shape:
                raise ValueError(
                    f"an array of shape {np.shape(array)} does not have one row per "
                    f"marker ({shape[0]})"
                )
        found, cell, _ = self._cells(flat, logical)
        destinations = self._owners(found, cell, name)
        lost = destinations < 0
        total = int(self.comm.allreduce(int(lost.sum()), op=MPI.SUM))
        if total and outside == "error":
            raise ValueError(f"{total} markers are outside the domain")
        keep = ~lost
        received = mpa.migrate(
            destinations[keep],
            *(values[keep] for values in flat),
            *(np.asarray(array)[keep] for array in arrays),
            comm=self.comm,
        )
        return tuple(np.asarray(array) for array in received)

    def _point_matrix(self, flat: tuple) -> Any:
        """The coordinates as one ``(ndim, k)`` array, without a copy when possible.

        Contiguous on the host. On the device the rows may be further apart than their
        length, as those of a store with room for more markers are.
        """
        if xp.is_gpu(flat[0]):
            return _device_rows(flat)
        if flat and isinstance(flat[0].base, np.ndarray):
            base = flat[0].base
            width = flat[0].size
            start = base.ctypes.data
            itemsize = base.dtype.itemsize
            if (
                base.flags.c_contiguous
                and base.size == len(flat) * width
                and (
                    (base.ndim == 1)
                    or (base.ndim == 2 and base.shape == (len(flat), width))
                )
                and all(
                    array.base is base
                    and array.ndim == 1
                    and array.size == width
                    and array.dtype == base.dtype
                    and array.flags.c_contiguous
                    and array.ctypes.data == start + index * width * itemsize
                    for index, array in enumerate(flat)
                )
            ):
                return base if base.ndim == 2 else base.reshape(len(flat), width)
        return np.ascontiguousarray(
            np.stack([np.asarray(array, dtype=float) for array in flat])
        )

    def _marker_tables(self, name: str) -> tuple | None:
        """The leaf-cell maps of the fast single-rank deposit and gather of field ``name``.

        Returns ``(origin, spacing, cells, periodic, leaf_map, cell_corners,
        cell_lower, cell_span, cell_patch, flat)`` where ``cell_corners`` holds the
        corners' flat indices in the field's flat storage on this rank (the same
        arrays as ``CompositeNodes._deposit_maps``, with the corners pointing into
        `flat_field` instead of the composite node numbers). Cached until a patch
        is added; None unless one rank and a uniform Cartesian hierarchy.
        """
        if self.comm.Get_size() != 1 or self.mapped or self.graded or self.cylindrical:
            return None
        cached = self._marker_cache.get(name)
        if cached is not None:
            return cached
        from patchwork.mesh.schedules import flat_field
        from patchwork.spaces.nodes import CompositeNodes, _corner_offsets

        if self._marker_nodes is None:
            self._marker_nodes = CompositeNodes(self)
        nodes = self._marker_nodes
        flat = flat_field(self, name)
        ndim = self.ndim
        corners = np.empty((nodes.cell_lower.shape[0], 2**ndim), dtype=np.int64)
        offsets = _corner_offsets(ndim)
        for number, patch in enumerate(self.patches):
            chosen = nodes.cell_patch == number
            if not chosen.any():
                continue
            span = nodes.cell_span[chosen]
            box_lo = np.array([lo for lo, _ in patch.box], dtype=np.int64)
            local = nodes.cell_lower[chosen] // span[:, None] - box_lo[None, :]
            array = patch.field(name)
            storage = array.local_with_halos
            shape = storage.shape
            strides = np.array(
                [int(np.prod(shape[axis + 1 :])) for axis in range(ndim)],
                dtype=np.int64,
            )
            halo = np.asarray(array.layout.halo, dtype=np.int64)
            base = int(flat.offsets[number]) + (
                (local + halo[None, :]) * strides[None, :]
            ).sum(axis=1)
            for k, offset in enumerate(offsets):
                corners[chosen, k] = base + (offset * strides).sum()
        (
            origin,
            spacing,
            cells,
            periodic,
            leaf_map,
            _,
            cell_lower,
            cell_span,
            cell_patch,
        ) = nodes._deposit_maps(on_device=False)
        cell_span = np.ascontiguousarray(cell_span, dtype=np.int64)
        result = (
            origin,
            spacing,
            cells,
            periodic,
            np.ascontiguousarray(leaf_map, dtype=np.int64),
            corners,
            np.ascontiguousarray(cell_lower, dtype=np.int64),
            cell_span,
            np.ascontiguousarray(cell_patch, dtype=np.int64),
            flat,
            1.0 / cell_span,
        )
        self._marker_cache[name] = result
        return result

    def _deposit_tables(self, name: FieldLike) -> tuple | None:
        """The tables of the fused deposit of field ``name`` on many patches.

        Returns ``(origin, spacing, cells, periodic, block_shift, patch_map,
        patch_base, patch_strides, patch_shift, patch_inv_span, flat)``: the
        finest lattice's geometry, the local block each of its cells belongs to
        (``-1`` in a gap, ``-2`` on another rank), and for every local patch
        the base of its flat block (``patch_base + node * stride`` is the flat
        index of a node), its storage strides and its level's shift and inverse
        span. ``patch_map`` covers blocks of ``2**block_shift`` finest cells,
        as large as all patch and rank-block boundaries allow, so a marker's
        patch is one lookup; its cell and corner are computed in the kernel.
        None when the fast path does not apply: a refinement ratio that is not a power
        of two, the same along all axes of a level, too many local patches,
        another field dtype, or a replicated field over several ranks. Cached
        until a patch is added.
        """
        from patchwork.mesh.schedules import flat_field, point_layout

        flat = flat_field(self, name)
        if flat.data.dtype != np.float64:
            return None
        key = self._marker_key("deposit", name)
        cached = self._marker_cache.get(key)
        if cached is not None:
            return (*cached, flat) if cached != () else None
        finest = self.max_level
        level_spans = [self.level_scale(finest, k) for k in range(finest + 1)]
        if (
            not powers_of_two(self.level_ratio(k) for k in range(1, max(finest, 1) + 1))
            or self.comm.Get_size() > 1
            and any(replicated for _, replicated in self._field_blocks(name).values())
        ):
            self._marker_cache[key] = ()
            return None
        ndim = self.ndim
        rank = self.comm.Get_rank()
        blocks = None
        if self.comm.Get_size() > 1:
            blocks = self._field_blocks(name)
        local = [
            (number, patch)
            for number, patch in enumerate(self.patches)
            if patch.is_local
        ]
        if len(local) > np.iinfo(np.int32).max:
            self._marker_cache[key] = ()
            return None
        cells = np.asarray(self.level_shape(finest), dtype=np.int64)
        spans = {
            number: level_spans[patch.level][0]
            for number, patch in enumerate(self.patches)
        }
        # the map's blocks are as large as all patch and block boundaries allow
        edges = [int(n) for n in cells]
        for number, patch in enumerate(self.patches):
            span = spans[number]
            for lo, hi in patch.box:
                edges.extend((int(lo * span), int(hi * span)))
            if blocks is not None:
                for _, bounds in blocks[number][0]:
                    for axis, (a0, a1) in enumerate(bounds):
                        c0 = max(0, int(a0))
                        c1 = min(int(a1), patch.shape[axis])
                        lo = patch.box[axis][0]
                        edges.extend((int((lo + c0) * span), int((lo + c1) * span)))
        common = 0
        for value in edges:
            common = math.gcd(common, value)
        block_shift = (common & -common).bit_length() - 1 if common > 0 else 0
        map_shape = tuple(int(n) >> block_shift for n in cells)
        patch_map = np.full(map_shape, -1, dtype=np.int32)
        local_id = {number: lid for lid, (number, _) in enumerate(local)}
        patch_base = np.zeros(len(local), dtype=np.int64)
        patch_strides = np.zeros((len(local), ndim), dtype=np.int64)
        patch_shift = np.zeros(len(local), dtype=np.int32)
        patch_inv_span = np.zeros(len(local), dtype=float)
        for lid, (number, patch) in enumerate(local):
            layout = point_layout(self, name, patch)
            shape = layout.storage_shape
            patch_strides[lid] = [
                int(np.prod(shape[axis + 1 :])) for axis in range(ndim)
            ]
            halo = np.asarray(layout.halo, dtype=np.int64)
            first = np.asarray(
                [bounds[0] for bounds in layout.index_bounds], dtype=np.int64
            )
            box_lo = np.asarray([lo for lo, _ in patch.box], dtype=np.int64)
            origin_node = box_lo + first - halo
            patch_base[lid] = int(flat.offsets[number]) - int(
                (origin_node * patch_strides[lid]).sum()
            )
            shift = spans[number].bit_length() - 1
            patch_shift[lid] = shift
            patch_inv_span[lid] = 1.0 / float(1 << shift)
        for number, patch in enumerate(self.patches):
            span = spans[number]
            box = tuple(
                slice(int(lo * span) >> block_shift, int(hi * span) >> block_shift)
                for lo, hi in patch.box
            )
            patch_map[box] = -2
            if not patch.is_local:
                continue
            lid = local_id[number]
            if blocks is None:
                patch_map[box] = lid
                continue
            for holder, bounds in blocks[number][0]:
                if holder != rank:
                    continue
                inside = []
                for axis, (a0, a1) in enumerate(bounds):
                    cells_axis = patch.shape[axis]
                    c0 = max(0, int(a0))
                    c1 = min(int(a1), cells_axis)
                    lo = patch.box[axis][0]
                    inside.append(
                        slice(
                            int((lo + c0) * span) >> block_shift,
                            int((lo + c1) * span) >> block_shift,
                        )
                    )
                patch_map[tuple(inside)] = lid
        # the lower bounds, then the upper ones
        origin = np.asarray([*self.lower_bound, *self.upper_bound], dtype=float)
        # and the inverses after the spacings
        spacing = np.asarray(self.spacing(finest), dtype=float)
        spacing = np.concatenate([spacing, 1.0 / spacing])
        periodic = np.asarray(self.periodic, dtype=np.int64)
        result = (
            origin,
            spacing,
            cells,
            periodic,
            block_shift,
            patch_map.reshape(-1),
            patch_base,
            patch_strides,
            patch_shift,
            patch_inv_span,
        )
        # without the field: the tables serve all of its geometry
        self._marker_cache[key] = result
        return (*result, flat)

    def _spline_tables(self, name: FieldLike) -> tuple | None:
        """The host tables of the fused spline deposit and gather of field ``name``.

        Extends `_deposit_tables` with the per-patch blocks of `_patch_block` for degrees
        2 and 3: the flat index of each block's first node, the block's first node in the
        level's node indices and its number of nodes per axis (``patch_first`` and
        ``patch_count``, both ``(local patches, ndim)``). None when `_deposit_tables`
        does not apply. Cached until a patch is added.
        """
        tables = self._deposit_tables(name)
        if tables is None:
            return None
        (
            origin,
            spacing,
            cells,
            periodic,
            block_shift,
            patch_map,
            _,
            patch_strides,
            patch_shift,
            patch_inv_span,
            flat,
        ) = tables
        key = self._marker_key("spline", name)
        extra = self._marker_cache.get(key)
        if extra is None:
            ndim = self.ndim
            local = [
                (number, patch)
                for number, patch in enumerate(self.patches)
                if patch.is_local
            ]
            block_base = np.zeros(len(local), dtype=np.int64)
            patch_first = np.zeros((len(local), ndim), dtype=np.int64)
            patch_count = np.zeros((len(local), ndim), dtype=np.int64)
            for lid, (number, patch) in enumerate(local):
                array = self._array(patch, name)
                layout = array.layout
                shape = layout.storage_shape
                strides = np.array(
                    [int(np.prod(shape[axis + 1 :])) for axis in range(ndim)],
                    dtype=np.int64,
                )
                stored = np.array(
                    [
                        layout.index_bounds[axis][0] - layout.halo[axis]
                        for axis in range(ndim)
                    ],
                    dtype=np.int64,
                )
                lower = np.maximum(0, -stored)
                upper = np.minimum(
                    np.asarray(shape[:ndim], dtype=np.int64),
                    np.asarray(patch.node_shape, dtype=np.int64) - stored,
                )
                first = np.asarray([lo for lo, _ in patch.box], dtype=np.int64) + (
                    stored + lower
                )
                block_base[lid] = int(flat.offsets[number]) + int(
                    (lower * strides).sum()
                )
                patch_first[lid] = first
                patch_count[lid] = upper - lower
            extra = (block_base, patch_first, patch_count)
            self._marker_cache[key] = extra
        block_base, patch_first, patch_count = extra
        return (
            origin,
            spacing,
            cells,
            periodic,
            block_shift,
            patch_map,
            block_base,
            patch_strides,
            patch_shift,
            patch_inv_span,
            patch_first,
            patch_count,
            flat,
        )

    def _marker_pass(self, name: FieldLike, arrays: Sequence[Any]) -> tuple | None:
        """The tables of `_deposit_tables` on the side, host or device, of the markers.

        ``arrays`` are the marker arrays. None also when some of them, or the field,
        are not on the device while others are. The device copies are made once and
        dropped with the tables.
        """
        device = [xp.is_gpu(values) for values in arrays]
        if any(device) and not all(device):
            return None
        tables = self._deposit_tables(name)
        if tables is None or not any(device):
            return tables
        if not xp.is_gpu(tables[-1].data):
            return None
        key = self._marker_key("device", name)
        if key not in self._marker_cache:
            self._marker_cache[key] = tuple(
                xp.to_cupy(table) if isinstance(table, np.ndarray) else table
                for table in tables[:-1]
            )
        return (*self._marker_cache[key], tables[-1])

    def kernel_arguments(self, name: FieldLike, *markers: Any) -> tuple[Any, ...]:
        """The patches of this rank as the arguments of a compiled kernel of your own.

        ``(origin, spacing, cells, periodic, map_shift, patch_map, patch_base,
        patch_strides, patch_shift, patch_inv_span)``, in the order of ``MeshView`` in
        ``patchwork/kernels/patch_markers.hpp`` and of ``PatchworkMeshView`` in
        ``patch_markers.cuh``. A kernel builds that view of them and then finds, gathers and
        deposits one marker at a time, for example to push it between the two. They serve
        every field with the points of ``name``, whose values are ``storage(name).data``.
        Take them again after `add_patch` and `regrid`.

        Parameters
        ----------
        name : str or HierarchyStorage
            A node-centered float64 field with a halo.
        *markers : array
            The marker arrays of the kernel: with CuPy arrays the tables are on the device too.

        Returns:
        -------
        tuple
            Nine arrays and the integer ``map_shift``. Do not write into them: they are kept.

        Raises:
        ------
        ValueError
            If the kernels cannot run on this field: it is not node-centered, not float64 or has
            no halo, a refinement ratio is not a power of two or differs between the axes, a
            field is replicated on several ranks, or only some of the arrays are on the device.

        Notes:
        -----
        The positions are logical ones (`to_logical`) on a mapped or graded hierarchy. As with
        `interpolate` and `deposit`, call `exchange_halos` before a kernel that gathers and
        `accumulate_halos` after one that deposits, and keep each marker on its owner's rank.
        """
        spec = self._spec(name)
        if spec["centering"] != "node" or spec["halo"] < 1:
            raise ValueError(
                "kernel_arguments needs a node-centered field with a halo of at least one node"
            )
        tables = self._marker_pass(name, markers)
        if tables is None:
            raise ValueError(
                "the compiled marker kernels need a float64 field that is not replicated, "
                "refinement ratios that are powers of two and the same along all axes, and the "
                "markers and the field together on the host or on the device"
            )
        return tables[:-1]

    def _misplaced(self, status: Any) -> int:
        """The markers of all ranks that a kernel found on a wrong rank (collective).

        On one rank there are none, and the count is not read: that would wait for the
        device.
        """
        if self.comm.Get_size() == 1:
            return 0
        return self.comm.allreduce(int(status[0]), op=MPI.SUM)

    def _grid(self, patch: Patch, first: Sequence[int], shape: Sequence[int]) -> Any:
        """The `patchwork.BlockGrid` of ``shape`` nodes of ``patch`` from node ``first`` on."""
        from patchwork import BlockGrid

        spacing = self.spacing(patch.level)
        lower = tuple(
            self.lower_bound[axis] + spacing[axis] * (patch.box[axis][0] + first[axis])
            for axis in range(self.ndim)
        )
        return BlockGrid.from_geometry(lower, spacing, tuple(shape))

    def node_grid(self, patch: Patch) -> Any:
        """The nodes of ``patch`` as an `patchwork.BlockGrid`: all of them, no halo.

        The grid is in logical coordinates (`to_logical`): on a graded axis a kernel
        takes the markers' logical positions, and a gradient it computes is per unit
        of the logical coordinate (multiply by its derivative, `cell_sizes`).

        For compiled kernels that run on a patch's node array, such as a push
        that gathers each marker's field in its own patch. No axis is periodic:
        a patch holds every node, both images of a periodic seam too.
        """
        return self._grid(patch, (0,) * self.ndim, patch.node_shape)

    def _stored_block(self, patch: Patch, name: FieldLike) -> tuple[Any, Any]:
        """This rank's block of field ``name`` on ``patch``, halo included, and its grid.

        The grid is an `patchwork.BlockGrid` of the stored nodes (the first one is
        the first halo node), so patchwork's weightings run on the block as on a field's.
        """
        array = self._array(patch, name)
        layout = array.layout
        storage = array.local_with_halos
        first = [
            layout.index_bounds[axis][0] - layout.halo[axis]
            for axis in range(self.ndim)
        ]
        return storage, self._grid(patch, first, storage.shape)

    def _patch_block(
        self, patch: Patch, name: FieldLike, degree: int
    ) -> tuple[Any, Any]:
        """The stored block of `_stored_block` without its halo nodes outside ``patch``.

        A stencil wider than the cell (B-spline degree 2 and up) reaches past the
        cell's corners, and at a patch edge past the patch, where `accumulate_halos`
        drops what a halo holds. On this block the weightings fold such a stencil
        onto the patch's edge nodes, as at a bounded wall, so no charge is lost. For
        degree 1 the whole stored block, as the corners are always in the patch.
        """
        storage, grid = self._stored_block(patch, name)
        if degree == 1:
            return storage, grid
        layout = self._array(patch, name).layout
        first = [
            layout.index_bounds[axis][0] - layout.halo[axis]
            for axis in range(self.ndim)
        ]
        lower = [max(0, -f) for f in first]
        upper = [
            min(storage.shape[axis], patch.node_shape[axis] - first[axis])
            for axis in range(self.ndim)
        ]
        if lower == [0] * self.ndim and upper == list(storage.shape):
            return storage, grid
        block = storage[
            tuple(slice(lo, hi) for lo, hi in zip(lower, upper, strict=True))
        ]
        start = [f + lo for f, lo in zip(first, lower, strict=True)]
        return block, self._grid(patch, start, block.shape)

    def _linear_corners(
        self, found: Any, cell: tuple[Any, ...], wrapped: Any, name: FieldLike
    ) -> tuple[Any, list[tuple[Any, Any]], list[tuple[int, int, Any]], int]:
        """The cloud-in-cell corners of all markers at once, in one buffer of the blocks.

        Every marker in the domain reads or writes the ``2**ndim`` corners of its cell in
        the stored block of its patch (`_stored_block`), with the weights of patchwork's
        linear kernels: ``(1 - f)`` and ``f`` per axis, ``f`` the marker's place in its
        cell. The blocks of the patches with markers are laid end to end in one flat
        buffer. Returns the markers in the domain, ``(flat index, weight)`` per corner,
        ``(patch number, offset, storage)`` per block, and the buffer's size.
        Markers on the device give device arrays (the per-patch tables are copied).
        """
        module = xp.get_array_module(found)
        on_gpu = xp.is_gpu(found)
        inside = module.flatnonzero(found >= 0)
        numbers = _patches_with_markers(found[inside], len(self.patches))
        patches = self.patches
        ndim = self.ndim
        blocks = []
        offset = 0
        first = np.zeros((len(patches), ndim), dtype=np.int64)
        start = np.zeros(len(patches), dtype=np.int64)
        strides = np.zeros((len(patches), ndim), dtype=np.int64)
        spacing = np.ones((len(patches), ndim))
        for number in numbers.tolist():
            patch = patches[number]
            array = self._array(patch, name)
            layout = array.layout
            storage = array.local_with_halos
            blocks.append((number, offset, storage))
            start[number] = offset
            first[number] = [
                lo + b0 - h
                for (lo, _), (b0, _), h in zip(
                    patch.box, layout.index_bounds, layout.halo, strict=True
                )
            ]
            stride = 1
            for axis in range(ndim - 1, -1, -1):
                strides[number, axis] = stride
                stride *= storage.shape[axis]
            spacing[number] = self.spacing(patch.level)
            offset += storage.size
        owner = found[inside]
        origin = np.asarray(self.lower_bound, dtype=float)
        # the flat index of each marker's lower corner, and the steps to the others
        base = start - np.einsum("pa,pa->p", first, strides)
        inverse = 1.0 / spacing
        if on_gpu:
            base, strides, inverse = (
                module.asarray(a) for a in (base, strides, inverse)
            )
        flat = base[owner]
        steps, fraction = [], []
        for axis in range(ndim):
            index = cell[axis][inside]
            step = strides[owner, axis]
            flat += index * step
            steps.append(step)
            fraction.append(
                (wrapped[axis][inside] - origin[axis]) * inverse[owner, axis] - index
            )
        corners = []
        for corner in itertools.product((0, 1), repeat=ndim):
            where = flat.copy()
            weight = module.ones(inside.size)
            for axis, up in enumerate(corner):
                if up:
                    where += steps[axis]
                    weight *= fraction[axis]
                else:
                    weight *= 1.0 - fraction[axis]
            corners.append((where, weight))
        return inside, corners, blocks, offset

    def _block_markers(
        self, found: Any, wrapped: Any, name: FieldLike, degree: int
    ) -> tuple[Any, Any, Any, Any, Any, list[tuple[int, int, Any]], int]:
        """The markers of all patches, placed in one flat buffer of their patches' blocks.

        The stored blocks (`_stored_block`) of the patches with markers lie end to end
        in one buffer. A marker's stencil is on the block of `_patch_block`: the stored
        block for degree 1, without the halo nodes outside the patch for higher degrees
        (where patchwork's ``spline_cell`` folds a stencil onto the edge nodes). Returns
        the markers in the domain; per marker and axis its position in nodes from the
        first node of that block, the block's nodes and the buffer stride; per marker the
        buffer index of the block's first node; ``(patch number, offset, storage)`` per
        block; and the buffer's size: the arguments of the ``scatter_blocks`` and
        ``gather_blocks`` kernels. Markers on the device give device arrays.
        """
        patches = self.patches
        ndim = self.ndim
        module = xp.get_array_module(found)
        on_gpu = xp.is_gpu(found)
        inside = module.flatnonzero(found >= 0)
        all_inside = inside.size == found.size
        numbers = _patches_with_markers(
            found if all_inside else found[inside], len(patches)
        )
        blocks = []
        offset = 0
        # axis-major per-patch tables: a marker's row is then one `take` into a
        # (ndim, markers) array, the contiguous layout the kernels read
        first = np.empty((ndim, len(patches)), dtype=np.int64)  # level index
        count = np.ones((ndim, len(patches)), dtype=np.int64)
        strides = np.zeros((ndim, len(patches)), dtype=np.int64)
        start = np.zeros(len(patches), dtype=np.int64)
        scale = np.ones((ndim, len(patches)))
        for number in numbers.tolist():
            patch = patches[number]
            array = self._array(patch, name)
            layout = array.layout
            storage = array.local_with_halos
            blocks.append((number, offset, storage))
            stride = 1
            for axis in range(ndim - 1, -1, -1):
                strides[axis, number] = stride
                stride *= storage.shape[axis]
            begin = offset
            for axis in range(ndim):
                stored = layout.index_bounds[axis][0] - layout.halo[axis]
                lower, upper = 0, storage.shape[axis]
                if degree > 1:  # the block of `_patch_block`
                    lower = max(0, -stored)
                    upper = min(upper, patch.node_shape[axis] - stored)
                first[axis, number] = patch.box[axis][0] + stored + lower
                count[axis, number] = upper - lower
                begin += lower * strides[axis, number]
            start[number] = begin
            scale[:, number] = 1.0 / np.asarray(self.spacing(patch.level), dtype=float)
            offset += storage.size
        owner = found if all_inside else found[inside]
        origin = np.asarray(self.lower_bound, dtype=float)
        if on_gpu:
            first, count, strides, start, scale = (
                module.asarray(a) for a in (first, count, strides, start, scale)
            )
        scale_m = module.take(scale, owner, axis=1)
        first_m = module.take(first, owner, axis=1)
        rel = module.empty((ndim, inside.size))
        for axis in range(ndim):
            row = rel[axis]
            source = wrapped[axis] if all_inside else wrapped[axis][inside]
            module.subtract(source, origin[axis], out=row)
            module.multiply(row, scale_m[axis], out=row)
            module.subtract(row, first_m[axis], out=row)
        return (
            inside,
            rel,
            module.take(count, owner, axis=1),
            module.take(strides, owner, axis=1),
            start[owner],
            blocks,
            offset,
        )

    def _shape(self, name: FieldLike, splines: Any, what: str) -> Any:
        """The `patchwork.Splines` of ``splines`` (a degree or one), checked against the halo."""
        from patchwork import splines as resolve

        shape = resolve(splines)
        halo = self._spec(name)["halo"]
        if halo < shape.halo:
            raise ValueError(
                f"{what} with splines of degree {shape.degree} needs a halo of at least "
                f"{shape.halo} node{'s' if shape.halo > 1 else ''}, field {name!r} has {halo}"
            )
        return shape

    def _deposit(
        self,
        coordinates: tuple,
        charge: Any,
        name: FieldLike,
        reset: bool,
        splines: Any,
        times: dict | None,
        logical: bool,
    ) -> None:
        """`deposit` on a scalar field."""
        spec = self._spec(name)
        if spec["centering"] != "node":
            raise ValueError("deposit is for node-centered fields")
        if spec["halo"] < 1:
            raise ValueError("deposit needs a halo of at least one node")
        shape = self._shape(name, splines, "deposit")
        flat, _ = self._points(coordinates)
        size = flat[0].size
        module = xp.get_array_module(*flat, charge)
        charge = module.asarray(charge, dtype=float).reshape(-1)
        if charge.size != size:
            raise ValueError(f"{size} points but {charge.size} charges")
        if (
            times is None
            and _built_in(shape)
            and shape.degree == 1
            and np.dtype(spec["dtype"]) == np.dtype(float)
        ):
            tables = self._marker_pass(name, (*flat, charge))
            if tables is not None:
                from patchwork.kernels.scatter_patches_1d import (
                    kernel as scatter_patches_1d,
                )
                from patchwork.kernels.scatter_patches_2d import (
                    kernel as scatter_patches_2d,
                )
                from patchwork.kernels.scatter_patches_3d import (
                    kernel as scatter_patches_3d,
                )

                (
                    origin,
                    spacing,
                    cells,
                    periodic,
                    block_shift,
                    patch_map,
                    patch_base,
                    patch_strides,
                    patch_shift,
                    patch_inv_span,
                    flat_data,
                ) = tables
                scatter_patches = (
                    scatter_patches_1d,
                    scatter_patches_2d,
                    scatter_patches_3d,
                )[self.ndim - 1]
                if reset:
                    flat_data.data[...] = 0.0
                status = module.zeros(1, dtype=np.int64)
                if size:
                    if (self.graded or self.mapped) and not logical:
                        points = self._point_matrix(self.logical_points(tuple(flat)))
                    else:
                        points = self._point_matrix(flat)
                    values = module.ascontiguousarray(charge)
                    scatter_patches(
                        points,
                        values,
                        origin,
                        spacing,
                        cells,
                        periodic,
                        block_shift,
                        patch_map,
                        patch_base,
                        patch_strides,
                        patch_shift,
                        patch_inv_span,
                        flat_data.data,
                        status,
                    )
                if self._misplaced(status):
                    raise ValueError(
                        "markers must be on the rank that owns them "
                        "(see owner and migrate)"
                    )
                return
        if (
            times is None
            and _built_in(shape)
            and shape.degree in (2, 3)
            and np.dtype(spec["dtype"]) == np.dtype(float)
            and not any(xp.is_gpu(values) for values in (*flat, charge))
        ):
            tables = self._spline_tables(name)
            if tables is not None and not xp.is_gpu(tables[-1].data):
                from patchwork.kernels.scatter_patches_spline_1d import (
                    kernel as scatter_patches_spline_1d,
                )
                from patchwork.kernels.scatter_patches_spline_2d import (
                    kernel as scatter_patches_spline_2d,
                )
                from patchwork.kernels.scatter_patches_spline_3d import (
                    kernel as scatter_patches_spline_3d,
                )

                (
                    origin,
                    spacing,
                    cells,
                    periodic,
                    block_shift,
                    patch_map,
                    block_base,
                    patch_strides,
                    patch_shift,
                    patch_inv_span,
                    patch_first,
                    patch_count,
                    flat_data,
                ) = tables
                scatter_patches_spline = (
                    scatter_patches_spline_1d,
                    scatter_patches_spline_2d,
                    scatter_patches_spline_3d,
                )[self.ndim - 1]
                if reset:
                    flat_data.data[...] = 0.0
                status = module.zeros(1, dtype=np.int64)
                if size:
                    if (self.graded or self.mapped) and not logical:
                        points = self._point_matrix(self.logical_points(tuple(flat)))
                    else:
                        points = self._point_matrix(flat)
                    values = module.ascontiguousarray(charge)
                    scatter_patches_spline(
                        points,
                        values,
                        origin,
                        spacing,
                        cells,
                        periodic,
                        block_shift,
                        patch_map,
                        block_base,
                        patch_strides,
                        patch_shift,
                        patch_inv_span,
                        patch_first,
                        patch_count,
                        shape.degree,
                        flat_data.data,
                        status,
                    )
                if self._misplaced(status):
                    raise ValueError(
                        "markers must be on the rank that owns them "
                        "(see owner and migrate)"
                    )
                return
        found, cell, wrapped = self._cells(flat, logical)
        if self.comm.Get_size() > 1:
            wrong = (found >= 0) & (
                self._owners(found, cell, name) != self.comm.Get_rank()
            )
            if self.comm.allreduce(int(wrong.sum()), op=MPI.SUM):
                raise ValueError(
                    "markers must be on the rank that owns them (see owner and migrate)"
                )
        if reset:
            for patch in self.local_patches:
                self._array(patch, name).local_with_halos[...] = 0.0
        patches = self.patches
        if _built_in(shape) and shape.degree == 1:  # all patches in one pass
            begin = time.perf_counter()
            inside, corners, blocks, total = self._linear_corners(
                found, cell, wrapped, name
            )
            charges = charge[inside]
            buffer = module.zeros(total)
            for flat, weight in corners:
                buffer += module.bincount(
                    flat, weights=charges * weight, minlength=total
                )
            for _, offset, storage in blocks:
                storage += buffer[offset : offset + storage.size].reshape(storage.shape)
            if times is not None:
                _share_time(times, patches, found[inside], time.perf_counter() - begin)
            return
        if _built_in(shape):  # all patches in one compiled call
            from patchwork.kernels.scatter_blocks import kernel as scatter_blocks

            begin = time.perf_counter()
            inside, rel, count, stride, base, blocks, total = self._block_markers(
                found, wrapped, name, shape.degree
            )
            buffer = module.zeros(total)
            if inside.size:  # Pyccel's slices refuse empty arrays
                values = charge if inside.size == size else charge[inside]
                scatter_blocks(
                    rel,
                    count,
                    stride,
                    base,
                    module.ascontiguousarray(values),
                    shape.degree,
                    buffer,
                )
            for _, offset, storage in blocks:
                storage += buffer[offset : offset + storage.size].reshape(storage.shape)
            if times is not None:
                _share_time(times, patches, found[inside], time.perf_counter() - begin)
            return
        for number, chosen in _by_patch(found):
            start = time.perf_counter()
            storage, grid = self._patch_block(patches[number], name, shape.degree)
            positions = module.stack([w[chosen] for w in wrapped])
            # the kernels take the nodes component-last: a view with one component
            shape.nodes.scatter_block(
                positions, charge[chosen], storage[..., None], grid
            )
            if times is not None:
                key = (patches[number].level, patches[number].box)
                times[key] = times.get(key, 0.0) + time.perf_counter() - start

    @sp.profile(
        "patchwork.deposit", tags=PROFILE_TAGS, work=markers, work_unit="marker"
    )
    @method(
        equations={
            "cloud_in_cell": r"q_{00} = q(1-\xi)(1-\eta), \quad q_{10} = q\,\xi(1-\eta), \quad q_{01} = q(1-\xi)\,\eta, \quad q_{11} = q\,\xi\eta, \qquad \xi = \frac{x - x_i}{h_x}, \ \eta = \frac{y - y_j}{h_y}",
            "line": r"q_0 = q(1-\xi), \qquad q_1 = q\,\xi",
            "splines": r"q_{\mathbf k} = q \prod_d B_p(r_d - k_d), \qquad r_d = \frac{x_d - x_{d,0}}{h_d} \quad (\text{degree } p; \ p = 1 \text{ above})",
            "gather": r"E(\mathbf{x}) = \sum_{\text{corners } c} w_c(\mathbf{x})\,E_c \quad (\text{the transpose: } \texttt{interpolate})",
        },
        assumptions=(
            "each marker in the finest patch that holds it; the values are charges, not a density",
            "a marker gathers the field of its own patch, which may jump at a coarse-fine edge",
            "the halos and the copies of shared nodes are summed afterwards (`accumulate_halos`)",
            "from degree 2 on a stencil folds onto the edge nodes of the marker's patch where it would reach past them (at coarse-fine edges, walls and periodic seams alike): the charge is kept, the shape there is not the spline's",
        ),
        components=(
            "patchwork.mesh.accumulate.Accumulation",
            "patchwork.fields.splines.Splines",
        ),
    )
    def deposit(
        self,
        *arguments: Any,
        name: FieldLike | None = None,
        reset: bool = True,
        splines: Any = 1,
        times: dict | None = None,
        logical: bool = False,
    ) -> None:
        """Deposit the charge of markers on the node-centered field ``name``, patch by patch.

        ``deposit(x, charge, name)`` in 1D, ``deposit(x, y, charge, name)`` in
        2D. Each marker spreads its ``charge`` over the corners of its cell (two
        in 1D, four in 2D), in the finest patch that holds it, with linear or
        bilinear (cloud-in-cell) weights: the same weights as
        `CompositeNodes.deposit`,
        whose transposed interpolation the field gather is, and of
        `interpolate`. With patchwork's built-in splines the markers of all patches are
        deposited at once into a buffer of the blocks: the cloud-in-cell weights
        by one ``scatter_patches_*`` compiled call of patchwork (no Python loop
        over the patches or markers; the exact charge is kept), degrees 2 and 3
        in one compiled call (``scatter_patches_spline_*`` on the host and
        ``scatter_blocks`` on the device, with patchwork's ``spline_cell``);
        another shape runs its own kernels patch by patch. The
        values are charges, not a density. The markers must be on the ranks that
        `owner` gives (use `migrate`), so that the corners fall in
        the block or its halo, and the field needs a halo of at least one node.
        The corners in the halo, and the nodes that several patches share, are
        not yet where the composite mesh wants them: follow with
        `accumulate_halos`. With ``reset`` the field is zeroed first,
        halos included. Collective (the check of the owners).

        ``splines`` is the B-spline degree of the shape (1, the cloud-in-cell weights
        above, 2 or 3), or an `patchwork.Splines`: the marker spreads its charge
        over ``(p + 1)`` nodes per axis, and the field needs a halo of at least
        ``patchwork.fields.splines(p).halo`` nodes (2 from degree 2 on). Where the
        stencil would reach past the edge of the marker's patch it folds onto the
        patch's edge nodes, so the total is kept; such charge stays on the patch.

        ``times``, a dict, collects the seconds spent on the markers of every
        patch, added to the value of its ``(level, box)``: costs measured on
        this rank, for `regrid` and `rebalance` (sum them over the ranks first).

        Markers and charges on the device (CuPy, with the fields allocated on the
        CuPy backend) are deposited there, by the CUDA versions of the same kernels. On one
        rank the call does not wait for the device.

        On a mapped hierarchy the weights are the ones of the logical cell. A charge is
        the same number in both coordinates, so the map's Jacobian does not enter: it
        does in the density, the charge over the mapped `CompositeNodes.volumes`.
        With ``logical`` the positions are in the hierarchy's logical coordinate (as in
        `CompositeNodes.deposit`), which skips the inversion of a map or graded axis.

        A field with ``num_components`` takes ``charge`` of shape ``(components, n)``, as
        `patchwork.Field` does: each row is deposited as on a scalar field.
        """
        coordinates, (charge,), name = self._split(arguments, name, 1, "deposit")
        field = self.storage(name)
        field.stale_halos = True
        options = (reset, splines, times, logical)
        count = self.num_components(name)
        if count is None:
            self._deposit(coordinates, charge, name, *options)
            field.open_deposit = True
            return
        module = xp.get_array_module(charge)
        size = module.asarray(coordinates[0]).size
        rows = module.asarray(charge, dtype=float)
        if rows.shape[:1] != (count,) and count == 1:
            rows = rows[None]
        if rows.shape[:1] != (count,) or rows.size != count * size:
            raise ValueError(
                f"the field has {count} components: the charges of {size} points must "
                f"have shape ({count}, {size}), got {rows.shape}"
            )
        for c in range(count):
            part = field.like(num_components=None) if reset else field.component(c)
            self._deposit(coordinates, rows[c], part, *options)
            field.set_component(c, part)
        field.open_deposit = True

    def _interpolate(
        self,
        coordinates: tuple,
        name: FieldLike,
        splines: Any,
        times: dict | None,
        logical: bool,
    ) -> Any:
        """`interpolate` of a scalar field."""
        if self.centering(name) != "node":
            raise ValueError("interpolate is for node-centered fields")
        weights = self._shape(name, splines, "interpolate")
        flat, shape = self._points(coordinates)
        module = xp.get_array_module(*flat)
        if (
            times is None
            and _built_in(weights)
            and weights.degree == 1
            and np.dtype(self._spec(name)["dtype"]) == np.dtype(float)
        ):
            tables = self._marker_pass(name, flat)
            if tables is not None:
                from patchwork.kernels.gather_patches_1d import (
                    kernel as gather_patches_1d,
                )
                from patchwork.kernels.gather_patches_2d import (
                    kernel as gather_patches_2d,
                )
                from patchwork.kernels.gather_patches_3d import (
                    kernel as gather_patches_3d,
                )

                (
                    origin,
                    spacing,
                    cells,
                    periodic,
                    block_shift,
                    patch_map,
                    patch_base,
                    patch_strides,
                    patch_shift,
                    patch_inv_span,
                    flat_data,
                ) = tables
                gather_patches = (
                    gather_patches_1d,
                    gather_patches_2d,
                    gather_patches_3d,
                )[self.ndim - 1]
                size = flat[0].size
                # the kernel writes every entry, zeros included
                values = module.empty(size)
                status = module.zeros(1, dtype=np.int64)
                if size:
                    if (self.graded or self.mapped) and not logical:
                        points = self._point_matrix(self.logical_points(tuple(flat)))
                    else:
                        points = self._point_matrix(flat)
                    gather_patches(
                        points,
                        origin,
                        spacing,
                        cells,
                        periodic,
                        block_shift,
                        patch_map,
                        patch_base,
                        patch_strides,
                        patch_shift,
                        patch_inv_span,
                        flat_data.data,
                        values,
                        status,
                    )
                if self._misplaced(status):
                    raise ValueError(
                        "markers must be on the rank that owns them "
                        "(see owner and migrate)"
                    )
                return values.reshape(shape)
        if (
            times is None
            and _built_in(weights)
            and weights.degree in (2, 3)
            and np.dtype(self._spec(name)["dtype"]) == np.dtype(float)
            and not any(xp.is_gpu(values) for values in flat)
        ):
            tables = self._spline_tables(name)
            if tables is not None and not xp.is_gpu(tables[-1].data):
                from patchwork.kernels.gather_patches_spline_1d import (
                    kernel as gather_patches_spline_1d,
                )
                from patchwork.kernels.gather_patches_spline_2d import (
                    kernel as gather_patches_spline_2d,
                )
                from patchwork.kernels.gather_patches_spline_3d import (
                    kernel as gather_patches_spline_3d,
                )

                (
                    origin,
                    spacing,
                    cells,
                    periodic,
                    block_shift,
                    patch_map,
                    block_base,
                    patch_strides,
                    patch_shift,
                    patch_inv_span,
                    patch_first,
                    patch_count,
                    flat_data,
                ) = tables
                gather_patches_spline = (
                    gather_patches_spline_1d,
                    gather_patches_spline_2d,
                    gather_patches_spline_3d,
                )[self.ndim - 1]
                size = flat[0].size
                values = module.empty(size)
                status = module.zeros(1, dtype=np.int64)
                if size:
                    if (self.graded or self.mapped) and not logical:
                        points = self._point_matrix(self.logical_points(tuple(flat)))
                    else:
                        points = self._point_matrix(flat)
                    gather_patches_spline(
                        points,
                        origin,
                        spacing,
                        cells,
                        periodic,
                        block_shift,
                        patch_map,
                        block_base,
                        patch_strides,
                        patch_shift,
                        patch_inv_span,
                        patch_first,
                        patch_count,
                        weights.degree,
                        flat_data.data,
                        values,
                        status,
                    )
                if self._misplaced(status):
                    raise ValueError(
                        "markers must be on the rank that owns them "
                        "(see owner and migrate)"
                    )
                return values.reshape(shape)
        found, cell, wrapped = self._cells(flat, logical)
        if self.comm.Get_size() > 1:
            wrong = (found >= 0) & (
                self._owners(found, cell, name) != self.comm.Get_rank()
            )
            if self.comm.allreduce(int(wrong.sum()), op=MPI.SUM):
                raise ValueError(
                    "markers must be on the rank that owns them (see owner and migrate)"
                )
        values = module.zeros(flat[0].size)
        patches = self.patches
        if _built_in(weights) and weights.degree == 1:  # all patches in one pass
            begin = time.perf_counter()
            inside, corners, blocks, total = self._linear_corners(
                found, cell, wrapped, name
            )
            buffer = module.empty(total)
            for _, offset, storage in blocks:
                buffer[offset : offset + storage.size] = storage.reshape(-1)
            gathered = module.zeros(inside.size)
            for where, weight in corners:
                gathered += weight * buffer[where]
            values[inside] = gathered
            if times is not None:
                _share_time(times, patches, found[inside], time.perf_counter() - begin)
            return values.reshape(shape)
        if _built_in(weights):  # all patches in one compiled call
            from patchwork.kernels.gather_blocks import kernel as gather_blocks

            begin = time.perf_counter()
            inside, rel, count, stride, base, blocks, total = self._block_markers(
                found, wrapped, name, weights.degree
            )
            buffer = module.empty(total)
            for _, offset, storage in blocks:
                buffer[offset : offset + storage.size] = storage.reshape(-1)
            if inside.size == flat[0].size:
                values = module.empty(inside.size)
                gathered = values
            else:
                gathered = module.zeros(inside.size)
            if inside.size:  # Pyccel's slices refuse empty arrays
                gather_blocks(
                    rel, count, stride, base, weights.degree, buffer, gathered
                )
            if gathered is not values:
                values[inside] = gathered
            if times is not None:
                _share_time(times, patches, found[inside], time.perf_counter() - begin)
            return values.reshape(shape)
        for number, chosen in _by_patch(found):
            start = time.perf_counter()
            storage, grid = self._patch_block(patches[number], name, weights.degree)
            positions = module.stack([w[chosen] for w in wrapped])
            result = module.zeros((1, chosen.size))
            weights.nodes.gather_block(positions, storage[..., None], result, grid)
            values[chosen] = result[0]
            if times is not None:
                key = (patches[number].level, patches[number].box)
                times[key] = times.get(key, 0.0) + time.perf_counter() - start
        return values.reshape(shape)

    @sp.profile(
        "patchwork.interpolate", tags=PROFILE_TAGS, work=markers, work_unit="marker"
    )
    def interpolate(
        self,
        *arguments: Any,
        name: FieldLike | None = None,
        splines: Any = 1,
        times: dict | None = None,
        logical: bool = False,
    ) -> Any:
        """Interpolate the node-centered field ``name`` at markers, each in its own patch.

        ``interpolate(x, name)`` in 1D, ``interpolate(x, y, name)`` in 2D. Each marker
        reads the corners of its cell in the finest patch that holds it, with the
        linear or bilinear weights of `deposit`, of which this is the transpose:
        for a field computed patch by patch, such as an electric field that jumps at a
        coarse-fine edge, every marker sees the field of its own patch. With
        patchwork's built-in splines and a float64 field the markers of all patches
        are gathered at once by one compiled call of the ``gather_patches_*``
        (degree 1) or ``gather_patches_spline_*`` (degrees 2 and 3 on the host)
        kernels (a finest-lattice patch map and the blocks' flat node arrays), with
        no Python loop over the patches or markers. The markers
        must be on the ranks that `owner` gives (use `migrate`) and the
        halos filled (`exchange_halos`), since a cell's upper corners may be in
        the halo. A marker outside the domain gets zero. Returns an array of the shape
        of ``x``. Collective (the check of the owners).

        ``splines`` is the B-spline degree of the weights (1, 2 or 3) or an
        `patchwork.Splines`, as for `deposit`, whose transpose this is for the same
        degree, the fold at the patch edges included.

        ``times`` collects the seconds spent per patch, as in `deposit`. Markers on
        the device are interpolated there, by the CUDA versions of the same kernels.

        On a mapped hierarchy the value at the logical point is returned, the transpose
        of `deposit`. That is right for a scalar and for the physical (Cartesian)
        components of a vector; components along the logical axes are not transformed.
        With ``logical`` the positions are in the hierarchy's logical coordinate (as in
        `CompositeNodes.deposit`), which skips the inversion of a map or graded axis.

        A field with ``num_components`` gives an array ``(components, *x.shape)``.
        """
        coordinates, _, name = self._split(arguments, name, 0, "interpolate")
        options = (splines, times, logical)
        count = self.num_components(name)
        if count is None:
            return self._interpolate(coordinates, name, *options)
        field = self.storage(name)
        parts = [
            self._interpolate(coordinates, field.component(c), *options)
            for c in range(count)
        ]
        return xp.get_array_module(*parts).stack(parts)

    @sp.profile(
        "patchwork.accumulate_halos",
        tags=PROFILE_TAGS,
        work=rank_cells,
        work_unit="cell",
    )
    def accumulate_halos(self, name: FieldLike) -> None:
        """Bring deposited charge to the composite nodes: the scatter-add after `deposit`.

        For a node-centered field, in two steps. First each patch adds the halos of its
        blocks into the neighbouring blocks (mpiarray's ``accumulate_halos``; at the edges
        of the patch they are dropped). Then the charge of every copy of a node goes to
        one: the node is held by every patch that has it as a corner, and by the two
        copies of a node on a periodic seam (the upper one, at the end of the axis, is
        the owner there); the owner copy is that of the finest patch
        that holds it, the one `CompositeNodes.from_patches` reads, and the last of the patches of
        that level in the order of `patches`. The other copies end up zero. So the
        total is kept, and ``from_patches`` returns what
        `CompositeNodes.deposit` gives for
        the same markers, to round-off.

        This is the whole of the scatter-add of a bilinear deposit: a marker's cell is in
        one patch, so its corners are nodes of that patch and no halo reaches over a
        coarse-fine edge. A deposit of a higher B-spline degree folds its stencil at the
        patch edges for the same reason, so it too leaves nothing in the dropped halos
        (but `CompositeNodes.deposit` has no such degree to compare with). (The charge on a hanging node is passed to its coarse neighbours
        by `NodalPoisson.solve`.) Cell-centered
        fields are not supported. Collective; the schedule is built at the first call and
        kept until a patch is added.
        """
        if self.centering(name) != "node":
            raise NotImplementedError(
                "accumulate_halos is for node-centered fields (the scatter-add of a deposit)"
            )
        from patchwork.mesh.accumulate import Accumulation

        field = self.storage(name)
        field.stale_halos, field.open_deposit = True, False
        if not isinstance(name, str) and name.name is not None:
            name = name.name
        if isinstance(name, str):
            self._schedule("accumulate", name, Accumulation).execute()
            return
        from patchwork.mesh.schedules import field_key

        self._shared_schedule(
            "accumulate", field_key(self, name), lambda: Accumulation(self, name)
        ).execute(name)

    def __iter__(self) -> Iterator[Patch]:
        """Iterate through patches in level order."""
        return iter(self.patches)
