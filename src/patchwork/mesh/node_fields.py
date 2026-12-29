"""What a node field on a hierarchy needs besides its halos: single nodes, volumes, differences.

A node that several patches share, or that lies on a periodic seam, is stored once in each
of them. `NodeCopies` finds the copies: one of them is the node's *owner*, that of the
finest patch (the last of its level in `AMRHierarchy.patches`, the upper one on a seam),
the copy that `AMRHierarchy.accumulate_halos` adds a deposit to and
`patchwork.CompositeNodes.from_patches` reads. A reduction takes the owners only, and
`NodeCopies.spread` gives their values to the other copies. `node_volumes` are the volumes
that a linear deposit collects, `NodeGradient` the central differences.

All are built once per hierarchy and layout of a field, and kept with its schedules. They
serve `HierarchyStorage`, the values of a `patchwork.Field` on a hierarchy.
"""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING, Any, NamedTuple

import cunumpy as xp
import mpiarray as mpa
import numpy as np
from cunumpy.threads import openmp_threads
from methodcard import method

from patchwork.kernels.csr_apply import kernel as csr_apply
from patchwork.mesh.schedules import (
    HierarchyStorage,
    component_rows,
    field_key,
    geometry_key,
    point_layout,
)

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import AMRHierarchy

__all__ = ["NodeCopies", "NodeGradient", "node_copies", "node_gradient", "node_volumes"]


class _OwnNodes(NamedTuple):
    """The nodes of the patches that a rank holds, halos left out, in the order they are stored."""

    #: the number of the patch
    patch: np.ndarray
    #: the index of the node on the lattice of the patch's level, one array per axis
    lattice: list[np.ndarray]
    #: the number of the point in the rank's flat array
    point: np.ndarray
    #: how far apart two neighbours along each axis are in the flat array
    stride: list[np.ndarray]


def _own_nodes(field: HierarchyStorage) -> _OwnNodes:
    """The own nodes of ``field`` on this rank, all patches at once."""
    mesh = field.mesh
    ndim = mesh.ndim
    held = [(n, p) for n, p in enumerate(mesh.patches) if p.is_local]
    layouts = [point_layout(mesh, field, patch) for _, patch in held]
    numbers = np.array([n for n, _ in held], dtype=np.int64)
    # per patch and axis: the first node on the level's lattice, the nodes, the halo
    first = np.array(
        [
            [lo + b0 for (lo, _), (b0, _) in zip(p.box, a.index_bounds, strict=True)]
            for (_, p), a in zip(held, layouts, strict=True)
        ],
        dtype=np.int64,
    ).reshape(-1, ndim)
    shape = np.array([a.local_shape for a in layouts], dtype=np.int64).reshape(-1, ndim)
    halo = np.array([a.halo for a in layouts], dtype=np.int64).reshape(-1, ndim)
    stored = shape + 2 * halo
    strides = np.ones_like(stored)
    for axis in range(ndim - 2, -1, -1):
        strides[:, axis] = strides[:, axis + 1] * stored[:, axis + 1]
    sizes = np.prod(shape, axis=1).astype(np.intp)
    which = np.repeat(np.arange(len(held)), sizes)
    rest = np.arange(which.size) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    point = field.offsets[numbers][which]
    index = [rest] * ndim
    for axis in range(ndim - 1, -1, -1):
        extent = shape[which, axis]
        at = rest % extent
        rest = rest // extent
        index[axis] = first[which, axis] + at
        point = point + (at + halo[which, axis]) * strides[which, axis]
    return _OwnNodes(
        numbers[which], index, point, [strides[which, a] for a in range(ndim)]
    )


class NodeCopies:
    """The copies of every node of a field on a hierarchy, and which one is the owner.

    Built collectively: the ranks meet at a rank chosen by the node's number, which finds
    the owner among the copies they name, so that no rank holds all nodes. It serves every
    field with the same centering, halo and split.

    Attributes:
        owned: The points of this rank that are owners, as numbers in its flat array.
        num_nodes: The distinct nodes on all ranks.
    """

    def _sent(self, ranks: np.ndarray, *columns: np.ndarray) -> list[np.ndarray]:
        """The rows sent to this rank, row ``i`` going to ``ranks[i]``. Collective."""
        with xp.use_backend("numpy"):
            found = mpa.migrate(ranks, *columns, comm=self._comm)
        return [np.asarray(column) for column in found]

    def __init__(self, field: HierarchyStorage) -> None:
        """Find the owner of every node this rank stores. Collective."""
        mesh = field.mesh
        comm = self._comm = mesh.comm
        nodes = _own_nodes(field)
        patches = mesh.patches
        ndim = mesh.ndim
        # the number of every node on the finest lattice, which wraps on a periodic axis
        finest = mesh.max_level
        span = np.array(
            [mesh.level_scale(finest, p.level) for p in patches], dtype=np.int64
        ).reshape(-1, ndim)
        lattice = mesh.level_shape(finest)
        if prod(int(n) + 1 for n in lattice) > np.iinfo(np.int64).max:
            raise ValueError(
                f"the finest level has too many nodes to number: {lattice}"
            )
        key = np.zeros(nodes.point.size, dtype=np.int64)
        for axis, (cells, wraps) in enumerate(zip(lattice, mesh.periodic, strict=True)):
            at = nodes.lattice[axis] * span[nodes.patch, axis]
            key = key * (int(cells) + 1) + (at % cells if wraps else at)
        # the points of a rank are in the order of the patches, C order in a patch: the
        # last copy on the rank comes before the others, as it does among the ranks
        keys, last, group = np.unique(key[::-1], return_index=True, return_inverse=True)
        last = key.size - 1 - last
        first_here = nodes.point[last]
        nearest = first_here[group.reshape(-1)[::-1]]
        copies = np.flatnonzero(nearest != nodes.point)
        self._to, self._from = nodes.point[copies], nearest[copies]
        self.owned = np.sort(first_here)
        self._remote: tuple[np.ndarray, ...] | None = None
        self._plans: dict[Any, Any] = {}
        self._device: dict[str, Any] = {}
        self.num_nodes = int(self.owned.size)
        if comm.Get_size() == 1:
            return
        # the place of a copy in the order of all copies: patch by patch, then C order
        boxes = np.array([p.box for p in patches], dtype=np.int64).reshape(-1, ndim, 2)
        shapes = boxes[:, :, 1] - boxes[:, :, 0] + 1
        ends = np.cumsum(np.prod(shapes, axis=1))
        patch = nodes.patch[last]
        order = np.zeros(last.size, dtype=np.int64)
        for axis in range(ndim):
            at = nodes.lattice[axis][last] - boxes[patch, axis, 0]
            order = order * shapes[patch, axis] + at
        order += ends[patch] - np.prod(shapes, axis=1)[patch]
        rank, size = comm.Get_rank(), comm.Get_size()
        keys, order, ranks, points = self._sent(
            keys % size,
            keys,
            order,
            np.full(keys.size, rank, dtype=np.int64),
            first_here,
        )
        rows = np.lexsort((ranks, -order, keys))
        keys, ranks, points = keys[rows], ranks[rows], points[rows]
        head = np.ones(keys.size, dtype=bool)
        head[1:] = keys[1:] != keys[:-1]
        owner = np.flatnonzero(head)[np.cumsum(head) - 1]
        moved = np.flatnonzero(~head)
        row = (keys[moved], ranks[owner[moved]], points[owner[moved]], ranks[moved])
        row = (*row, points[moved])  # node, from (rank, point), to (rank, point)
        both = np.concatenate((row[1], row[3]))
        keys, *row = self._sent(both, *(np.concatenate((c, c)) for c in row))
        rows = np.lexsort((row[2], keys))  # the same order on both ranks of a row
        self._remote = tuple(column[rows] for column in row)
        *_, target_rank, target = self._remote
        copies = target[target_rank == rank]
        self.owned = np.setdiff1d(self.owned, copies, assume_unique=True)
        self.num_nodes = int(comm.allreduce(int(self.owned.size)))

    def _plan(self, components: int) -> Any:
        """The plan that sends the owners' values to the copies on other ranks. Collective."""
        key = (components, xp.get_backend())
        if key not in self._plans:
            assert self._remote is not None
            source_rank, source, target_rank, target = self._remote
            source, target, source_rank, target_rank = component_rows(
                components, (source, target), (source_rank, target_rank)
            )
            zeros = np.zeros_like(source)
            self._plans[key] = mpa.IndexPlan(
                source_rank, zeros, source, target_rank, zeros, target, comm=self._comm
            )  # fmt: skip
        return self._plans[key]

    def _indices(self, name: str, like: Any) -> Any:
        """One of the index arrays, on the side of the array ``like``."""
        index = getattr(self, name)
        if not xp.is_gpu(like):
            return index
        if name not in self._device:
            self._device[name] = xp.to_cupy(index)
        return self._device[name]

    def spread(self, field: HierarchyStorage) -> None:
        """Give every copy of a node the value of its owner; the halos stay. Collective."""
        data = field.data
        if self._remote is not None:
            with xp.use_backend("cupy" if xp.is_gpu(data) else "numpy"):
                self._plan(field.components).execute([data], [data])
        if self._to.size:
            values = data if field.components == 1 else field.values
            values[self._indices("_to", data)] = values[self._indices("_from", data)]

    def keep_owners(self, field: HierarchyStorage) -> None:
        """Set everything but the owners to zero, the halos too: ready for a deposit."""
        owned = self._indices("owned", field.data)
        values = field.values
        kept = values[owned]
        values[...] = 0
        values[owned] = kept

    def owners(self, field: HierarchyStorage, component: int) -> Any:
        """The values of one component on the nodes that this rank owns, each once."""
        return field.values[self._indices("owned", field.data), component]


def node_copies(field: HierarchyStorage) -> NodeCopies:
    """The `NodeCopies` for the layout of ``field``, kept until a patch is added. Collective."""
    mesh = field.mesh
    if field.spec["split"] is None and any(len(p.ranks) > 1 for p in mesh.patches):
        raise ValueError(
            "the patches of this field are replicated (split=None) on several ranks, so "
            "its nodes have no owner: allocate it with split=0"
        )
    return mesh._shared_schedule(
        "node copies", geometry_key(mesh, field), lambda: NodeCopies(field)
    )


@method(
    equations={
        "volume": r"V_p = \sum_{\text{leaf cells } K \ni p} \int_K W_p\,\mathrm dV, \qquad \int_K W_p\,\mathrm dV = \frac{|K|}{2^d} \ \text{(Cartesian, mapped)}",
        "ring": r"\int_K W_p\,\mathrm dV = 2\pi\,h_r \left(\frac{r_K}{2} \mp \frac{h_r}{12}\right) \frac{h_z}{2} \quad \text{(r–z, } p \text{ at the lower or upper radius of } K,\ r_K \text{ its mid-radius)}",
        "total": r"\sum_p V_p = |\Omega|, \qquad \sum_p V_p\,\frac{q_p}{V_p} = \sum_i q_i",
    },
    assumptions=(
        "$W_p$ the linear weights of `AMRHierarchy.deposit`; a node on a coarse-fine edge that hangs collects from the fine cells only",
        "so the density of a uniform cloud of markers is uniform, also at the axis, at walls and at coarse-fine edges",
    ),
)
def node_volumes(field: HierarchyStorage) -> HierarchyStorage:
    """The volume that each node collects in a linear deposit: one float64 component.

    Those of `patchwork.CompositeNodes.volumes`, without numbering the nodes on every rank;
    in r–z the volumes of the rings. Every copy of a node has the whole volume, the halos
    are filled, with one where no patch lies. Collective; kept until a patch is
    added, so do not write into it.
    """
    mesh = field.mesh
    key = geometry_key(mesh, field)

    def build() -> HierarchyStorage:
        ndim = mesh.ndim
        nodes = _own_nodes(field)
        levels = np.array([p.level for p in mesh.patches])[nodes.patch]
        boxes = np.array([p.box for p in mesh.patches]).reshape(-1, ndim, 2)[
            nodes.patch
        ]
        total = np.zeros(nodes.point.size)
        # the cells around the nodes, one corner after the other
        for corner in range(2**ndim):
            above = [corner >> axis & 1 for axis in range(ndim)]
            cell = [i - 1 + up for i, up in zip(nodes.lattice, above, strict=True)]
            inside = np.ones(total.size, dtype=bool)
            for axis, i in enumerate(cell):
                inside &= (i >= boxes[:, axis, 0]) & (i < boxes[:, axis, 1])
            for level in range(mesh.max_level + 1):
                at = np.flatnonzero(inside & (levels == level))
                if not at.size:
                    continue
                chosen = [i[at] for i in cell]
                centres = [
                    lo + (i + 0.5) * h
                    for (lo, _), i, h in zip(
                        mesh.bounds, chosen, mesh.spacing(level), strict=True
                    )
                ]
                leaf = mesh.locate(*centres, logical=True) == nodes.patch[at]
                at, chosen = at[leaf], [i[leaf] for i in chosen]
                share = np.array(mesh.cell_volumes(level, *chosen)) / 2**ndim
                if mesh.cylindrical:  # W_p weighs the outer half of the ring more
                    width = mesh.cell_sizes(level, 0, chosen[0])
                    share *= 1.0 + (-1.0 if above[0] else 1.0) * width / (
                        6.0 * mesh._mid_radius(level, chosen[0])
                    )
                total[at] += share
        found = field.like(num_components=None, dtype=float)
        found.data[xp.asarray(nodes.point)] = xp.asarray(total)
        mesh.accumulate_halos(found)  # the parts of all patches, on the owner
        node_copies(found).spread(found)
        found.fill_halos()
        found.data[found.data == 0.0] = 1.0  # else 0 / 0 there in a density
        return found

    return mesh._shared_schedule("node volumes", key, build)


@method(
    equations={
        "central": r"(\partial_d u)_p = \frac{u_{p+} - u_{p-}}{h_+ + h_-} \ (h_+ = h_-), \qquad \frac{h_-}{h_+(h_+ + h_-)}\,(u_{p+} - u_p) + \frac{h_+}{h_-(h_+ + h_-)}\,(u_p - u_{p-}) \ \text{(graded axis)}",
        "ends": r"(\partial_d u)_p = \pm \frac{u_{p\pm} - u_p}{h_\pm} \quad \text{where nothing lies on the other side (a wall)}",
    },
    order=2,
    assumptions=(
        "the neighbours in the halo of a patch come from the patches of its level, or by quadratic interpolation from the level below (third order, so the difference across a coarse-fine edge stays second order)",
        "every node takes the difference of its finest patch, first order at the ends of a bounded axis, as on a uniform grid",
        r"in r–z the components are $(\partial_r u, \partial_z u)$; not for mapped hierarchies",
    ),
)
class NodeGradient:
    """The gradient of a scalar node field, as one sparse matrix for all patches of a rank.

    The matrix has a row per stored point and axis with the two (three on a graded axis)
    neighbours of the difference, so `apply` is a halo exchange, one compiled
    ``csr_apply`` and `NodeCopies.spread`. The rows of the halo points are empty.
    """

    @staticmethod
    def _widths(
        mesh: AMRHierarchy, axis: int, levels: np.ndarray, index: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The distances of nodes to the next ones of their level below and above."""
        if mesh.axis_nodes[axis] is None:
            width = np.array([mesh.spacing(n)[axis] for n in range(mesh.max_level + 1)])
            return width[levels], width[levels]
        below, above = np.empty(index.size), np.empty(index.size)
        for level in range(mesh.max_level + 1):
            at = levels == level
            size = np.diff(mesh.node_positions(level, axis))
            before = index[at] - 1
            if mesh.periodic[axis]:
                before = before % size.size
            # beyond a wall there is no node, and its width is not used
            below[at] = size[np.clip(before, 0, None)]
            after = index[at] % size.size if mesh.periodic[axis] else index[at]
            above[at] = size[np.clip(after, None, size.size - 1)]
        return below, above

    def __init__(self, work: HierarchyStorage) -> None:
        """Set up the differences for scalar fields like ``work``. Collective."""
        mesh = work.mesh
        ndim = mesh.ndim
        nodes = _own_nodes(work)
        # a halo point that no patch fills: an exchange leaves it, or what comes from it,
        # not a number
        probe = work.like(num_components=None, dtype=float)
        probe.data[...] = np.nan
        probe.data[xp.asarray(nodes.point)] = 0.0
        mesh.exchange_halos(probe, interpolation="quadratic")
        filled = np.isfinite(xp.to_numpy(probe.data))
        levels = np.array([p.level for p in mesh.patches])[nodes.patch]
        points, dtype = nodes.point, work.data.dtype
        columns = np.empty((ndim, points.size, 3), dtype=np.int64)
        values = np.zeros((ndim, points.size, 3))
        for axis in range(ndim):
            low, high = points - nodes.stride[axis], points + nodes.stride[axis]
            below, above = self._widths(mesh, axis, levels, nodes.lattice[axis])
            has_low, has_high = filled[low], filled[high]
            both = has_low & has_high
            # the weights of the two one-sided differences
            left = np.where(both, above / (below + above), has_low) / below
            right = np.where(both, below / (below + above), has_high) / above
            columns[axis] = np.stack((low, points, high), axis=-1)
            values[axis] = np.stack((-left, left - right, right), axis=-1)
        rows = points[None, :] * ndim + np.arange(ndim)[:, None]
        # in the order of the rows: the points are sorted
        columns = columns.transpose(1, 0, 2).reshape(-1)
        values = values.transpose(1, 0, 2).reshape(-1)
        used = values != 0.0
        counts = np.zeros(work.points * ndim + 1, dtype=np.int64)
        counts[rows.T.reshape(-1) + 1] = used.reshape(-1, 3).sum(axis=1)
        index = np.int32 if work.points * ndim * 3 < 2**31 else np.int64
        self._pointers = xp.asarray(np.cumsum(counts).astype(index))
        self._columns = xp.asarray(columns[used].astype(index))
        self._values = xp.asarray(values[used].astype(dtype))

    def apply(self, work: HierarchyStorage) -> HierarchyStorage:
        """The gradient of ``work``, whose halos it fills. Collective."""
        mesh = work.mesh
        mesh.exchange_halos(work, interpolation="quadratic")
        result = work.like(num_components=mesh.ndim if mesh.ndim > 1 else None)
        if self._columns.size:  # the kernel takes no empty arrays
            threads = openmp_threads() or 1
            matrix = (self._pointers, self._columns, self._values)
            csr_apply(*matrix, 0.0, 1.0, threads, work.data, result.data)
        node_copies(result).spread(result)
        result.stale_halos = True
        return result


def node_gradient(field: HierarchyStorage) -> HierarchyStorage:
    """The gradient of a scalar ``field``: a component per axis, see `NodeGradient`. Collective."""
    mesh = field.mesh
    if mesh.mapped:
        raise NotImplementedError(
            "the gradient of a field on a mapped hierarchy is not implemented: the "
            "differences along the logical axes are not its physical components"
        )
    if field.spec["halo"] < 1:
        raise ValueError("the gradient needs a field with a halo of at least one node")
    dtype = field.data.dtype
    if dtype.kind == "c":
        raise NotImplementedError("the gradient on a hierarchy takes real fields only")
    if dtype.kind != "f":
        dtype = np.dtype(float)
    work = field.like(field.values.astype(dtype), num_components=None)  # a copy
    build = mesh._shared_schedule(
        "gradient",
        (field_key(mesh, work), xp.get_backend()),
        lambda: NodeGradient(work),
    )
    return build.apply(work)
