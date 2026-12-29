"""Scatter-add of a node-centered deposit: every node's charge goes to one copy.

A particle code deposits the charge of its markers patch by patch (see
`AMRHierarchy.deposit`). The result is not
yet the charge of the composite mesh (`CompositeNodes`), for two
reasons:

1. a marker near the edge of a rank's block deposits into the halo of the block, and
2. a node of the composite mesh is held by several patches (the nodes of the cell
   corners that touch or nest, and the two copies of a node on a periodic seam), and
   each copy only has the charge of the markers whose cell is in its own patch.

`Accumulation` fixes both. The halos are added into the neighbouring blocks with
mpiarray's ``accumulate_halos``. Then the charge of every copy of a node is moved to the
owner copy: the one in the finest patch that holds the node (the last one in
`AMRHierarchy.patches` among the patches of that level), which is the copy
`CompositeNodes.from_patches` reads.
The other copies end up zero, so the sum over all copies is kept. Copies whose owner is on
the same rank are added in the rank's flat field; the others travel in one exchange, on the
host with `mpiarray.migrate`, on the GPU with an `mpiarray.IndexPlan` that sends values only.

The owner copy of every node is found with one table on the finest lattice of the whole
domain (one integer per lattice node, painted patch by patch from the coarsest).
"""

from __future__ import annotations

from contextlib import nullcontext
from itertools import product
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import mpiarray as mpa
import numpy as np
from maybempi import MPI
from methodcard import method

from patchwork.mesh.schedules import (
    _patch_meta,
    component_rows,
    field_spec,
    flat_field,
    placement,
    point_layout,
)

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import AMRHierarchy
    from patchwork.mesh.schedules import FieldLike, HierarchyStorage


def _remote_rows(count: int, width: int) -> Any:
    """The ``(count, width)`` float64 remote-row buffer, or a clear MemoryError."""
    try:
        return np.empty((count, width), dtype=np.float64)
    except MemoryError as exc:
        raise MemoryError(
            f"accumulation needs {count} remote rows of {width} float64 values "
            f"({count * width * 8} bytes)"
        ) from exc


@method(
    equations={
        "halos": r"q_p \mathrel{+}= \sum_{\text{neighbouring blocks } b} q_p^{\mathrm{halo}(b)} \quad \text{(within a patch; dropped at its edges)}",
        "owner": r"q_p^{\mathrm{owner}} = \sum_{\text{copies } c \text{ of node } p} q_p^{c}, \qquad q_p^{c} = 0 \ \ (c \ne \mathrm{owner})",
    },
    assumptions=(
        "the owner copy is in the finest patch that holds the node (the last of that level in `patches`), the upper copy on a periodic seam",
        "the sum over all copies is kept; the result equals `CompositeNodes.deposit` to round-off",
        "node-centered fields only",
    ),
)
class Accumulation:
    """Add the halos of node field ``name`` and move every node's charge to its owner copy.

    Built collectively (the ranks tell each other which block they hold), executed as
    often as needed, on any field of the same points, type and number of components.
    Collective over the hierarchy's communicator, as is `execute`. The components of a
    node move together, in one message.
    """

    def _owner_table(self, boxes: np.ndarray, span: np.ndarray) -> np.ndarray:
        """The patch that owns every node of the finest lattice, -1 where there is no node.

        ``span`` holds the lattice cells per cell of each patch, along every axis.
        """
        hierarchy = self._hierarchy
        periodic = hierarchy.periodic
        lattice = hierarchy.level_shape(hierarchy.max_level)
        table = np.full(
            [n if wrap else n + 1 for n, wrap in zip(lattice, periodic, strict=True)],
            -1,
            dtype=np.int32,
        )
        ends = (boxes * span[:, :, None]).tolist()
        # coarse to fine, so that the finest patch paints last
        for number, (box, steps) in enumerate(zip(ends, span.tolist(), strict=True)):
            axes = []
            for (lo, hi), step, n, wrap in zip(
                box, steps, lattice, periodic, strict=True
            ):
                if wrap and hi == n:  # the last node of the axis is the first
                    axes.append((slice(lo, hi, step), slice(0, 1)))
                else:
                    axes.append((slice(lo, hi + 1, step),))
            for part in product(*axes):
                table[part] = number
        return table

    def _locate(
        self, owner: np.ndarray, node: tuple[np.ndarray, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        """The ranks that hold nodes of patches, and the nodes' indices in the flat field there.

        The indices are 0 where the rank is another one.
        """
        halo, shapes = self._placement.halo, self._placement.shapes
        index = np.zeros(owner.size, dtype=np.int64)
        for axis, at in enumerate(node):  # in the storage box of the whole patch
            index = index * (shapes[owner, axis] + 2 * halo) + at + halo
        _, rank, flat = self._placement.locate(owner, index, write=False)
        return rank, flat

    def _find_moves(self, name: FieldLike) -> None:
        """The nodes of this rank's blocks whose charge moves, in the order of the patches.

        For all patches at once: the index of each in the rank's flat field
        (`_sources`), its owner patch and node there (`_owner`, `_node`), and the rank
        that holds it (`_ranks`).
        """
        hierarchy, ndim = self._hierarchy, self._hierarchy.ndim
        finest = hierarchy.max_level
        periodic = hierarchy.periodic
        lattice = hierarchy.level_shape(finest)
        _, boxes, levels, *_ = _patch_meta(hierarchy)
        boxes = boxes[:, :ndim]
        lower, extent = boxes[:, :, 0], boxes[:, :, 1] - boxes[:, :, 0]
        span = np.array([hierarchy.level_scale(finest, n) for n in range(finest + 1)])[
            levels
        ]
        cells = np.array([hierarchy.level_shape(n) for n in range(finest + 1)])[levels]
        table = self._owner_table(boxes, span)
        self._placement = placement(hierarchy, name)
        halo, offsets = self._placement.halo, self._placement.offsets

        # the blocks this rank holds: whole patches, but for those on several ranks
        local = np.flatnonzero(offsets >= 0)
        first = np.zeros((local.size, ndim), dtype=np.int64)
        shape = extent[local] + 1
        shared = [number for number in self._placement.shared if offsets[number] >= 0]
        for number in shared:
            layout = point_layout(hierarchy, name, hierarchy.patches[number])
            bounds = np.array(layout.index_bounds, dtype=np.int64)
            k = np.searchsorted(local, number)
            first[k], shape[k] = bounds[:, 0], bounds[:, 1] - bounds[:, 0]
        counts = np.prod(shape, axis=1).astype(np.intp)  # np.repeat: intp
        which = np.repeat(np.arange(local.size), counts)
        rest = np.arange(which.size) - np.repeat(np.cumsum(counts) - counts, counts)
        number = local[which]
        flat = offsets[number]
        stride = np.ones(local.size, dtype=np.int64)
        node = [rest] * ndim  # in the patch's indices
        for axis in range(ndim - 1, -1, -1):
            length = shape[which, axis]
            above = rest // length
            within = rest - above * length
            node[axis] = first[which, axis] + within
            flat += (within + halo) * stride[which]
            stride = stride * (shape[:, axis] + 2 * halo)
            rest = above

        key = []
        for axis in range(ndim):
            value = (lower[number, axis] + node[axis]) * span[:, axis][number]
            key.append(value % lattice[axis] if periodic[axis] else value)
        owner = table[tuple(key)].astype(np.int64)
        if (owner < 0).any():
            raise RuntimeError("a node of a patch is not a node of the composite mesh")
        target = []
        for axis in range(ndim):
            at = key[axis] // span[:, axis][owner]
            if periodic[axis]:
                # a node on the seam has two copies in a patch that spans it, at
                # the start and at the end of the axis: the upper one is the owner
                # (the one CompositeNodes.from_patches reads, the last it writes)
                above = at + cells[owner, axis]
                inside = above <= lower[owner, axis] + extent[owner, axis]
                at = np.where(inside, above, at)
                at = np.where(at < lower[owner, axis], at + cells[owner, axis], at)
            target.append(at - lower[owner, axis])
        if any(
            ((at < 0) | (at > extent[owner, axis])).any()
            for axis, at in enumerate(target)
        ):
            raise RuntimeError("the owner copy of a node is outside its patch")
        moving = owner != number
        for axis in range(ndim):
            moving |= target[axis] != node[axis]
        self._sources = flat[moving]
        self._owner = owner[moving]
        self._node = tuple(at[moving] for at in target)
        for patch in self._placement.shared:
            replicated = self._placement.blocks[patch][0][1]
            if replicated and (self._owner == patch).any():
                raise ValueError(
                    f"field {self._name or name!r} is replicated (split=None) on the several ranks "
                    f"of a patch: allocate it with split=0 to accumulate"
                )
        self._ranks, self._targets = self._locate(self._owner, self._node)
        if hierarchy.comm.Get_size() == 1:
            halos = np.ones(flat_field(hierarchy, name).points, dtype=bool)
            halos[flat] = False
            self._halo_index = np.flatnonzero(halos).astype(np.intp)

    def __init__(self, hierarchy: AMRHierarchy, name: FieldLike) -> None:
        """Find, for every node a rank holds, where its charge goes."""
        spec = field_spec(hierarchy, name)
        if spec["centering"] != "node":
            raise NotImplementedError("the scatter-add is for node-centered fields")
        self._hierarchy = hierarchy
        # an unregistered field is not kept: `execute` needs one then
        self._name = name if isinstance(name, str) else name.name
        self._components = int(spec.get("num_components") or 1)
        self._on_gpu: bool | None = None
        self._halo_index: Any = None
        self._distributed_plan: tuple[Any, ...] | None = None
        self._device_plan: tuple[Any, Any] | None = None
        self._find_moves(name)

    def _values(self, field: HierarchyStorage) -> Any:
        """The values of ``field``, with a row per point if it has several components."""
        if self._components == 1:
            return field.data
        return field.data.reshape(-1, self._components)

    def _gpu_plan(self) -> tuple[Any, Any]:
        """The plan that adds the moving nodes to their owners, and their flat indices.

        Collective: the owners' ranks get the patch and the node of every value
        they will receive once, here, so a step sends only the values.
        """
        if self._device_plan is None:
            comm = self._hierarchy.comm
            rank = comm.Get_rank()
            source, destination = self._sources, self._ranks
            owner, node = self._owner, self._node
            here = destination == rank
            sent = np.flatnonzero(~here)
            sender, order, received_owner, *received_node = (
                xp.to_numpy(column)
                for column in mpa.migrate(
                    destination[sent],
                    np.full(sent.size, rank, dtype=np.int64),
                    np.arange(sent.size, dtype=np.int64),
                    owner[sent],
                    *(at[sent] for at in node),
                    comm=comm,
                )
            )
            # the rows between two ranks must be in the sender's order on both
            rows = np.lexsort((order, sender))
            sender = sender[rows]
            target_here = self._targets[here]
            target_received = self._locate(
                received_owner[rows], tuple(at[rows] for at in received_node)
            )[1]
            kept = np.full(target_here.size, rank, dtype=np.int64)
            sending = np.full(sent.size, rank, dtype=np.int64)
            receiving = np.full(sender.size, rank, dtype=np.int64)
            # an index on the other rank is not known here, nor read: 0
            source_index = np.concatenate(
                [source[here], source[sent], np.zeros_like(target_received)]
            )
            target_index = np.concatenate(
                [target_here, np.zeros_like(sent), target_received]
            )
            source_index, target_index, source_rank, target_rank = component_rows(
                self._components,
                (source_index, target_index),
                (
                    np.concatenate([kept, sending, sender]),
                    np.concatenate([kept, destination[sent], receiving]),
                ),
            )
            zeros = np.zeros_like(source_index)
            plan = mpa.IndexPlan(
                source_rank,
                zeros,
                source_index,
                target_rank,
                zeros,
                target_index,
                mode="add",
                comm=comm,
            )
            self._device_plan = (plan, xp.asarray(source.astype(np.intp)))
        return self._device_plan

    def _execute_device(self, field: HierarchyStorage) -> None:
        """Add the copies on the device; only the values for other ranks go to MPI."""
        plan, sources = self._gpu_plan()
        plan.execute([field.data], [field.data])
        # an owner copy never moves, so no value that was added is emptied here
        if sources.size:
            self._values(field)[sources] = 0.0

    def _execute_serial(self, field: HierarchyStorage) -> None:
        """`execute` on one rank: every patch is one block, nothing to send.

        The halos of a block that is a whole patch are dropped (as mpiarray's
        ``accumulate_halos`` does at the edges of a patch), and the charge of the
        copies goes straight into the owner copies. All in the flat field, without a
        loop over the patches.
        """
        data = self._values(field)
        if self._halo_index.size:
            data[self._halo_index] = 0.0
        if self._on_gpu:
            self._execute_device(field)
        elif self._sources.size:
            values = data[self._sources]
            data[self._sources] = 0.0
            np.add.at(data, self._targets, values)

    def _distributed_plan_cpu(self) -> tuple[Any, ...]:
        """Flat indices of the local moves and packed neighbour rows of the others.

        Local copies move directly in the host flat field (``flat_field``), and only
        copies whose owner is on another rank are packed into rows of ``(owner
        patch, node indices..., charges...)``. The neighbour graph is symmetric and
        built once from the destinations the ranks report, so a step exchanges
        nothing with ranks that share no moving node. There is no fixed marker cap:
        the temporary remote buffer is ``(remote, ndim + 1 + components)`` float64 per
        rank, and an allocation failure raises `MemoryError` rather than dropping rows.
        """
        if self._distributed_plan is None:
            rank = self._hierarchy.comm.Get_rank()
            here = self._ranks == rank
            sent = np.flatnonzero(~here)
            width = self._hierarchy.ndim + 1 + self._components
            rows = _remote_rows(sent.size, width)
            rows[:, 0] = self._owner[sent]
            for axis, at in enumerate(self._node):
                rows[:, 1 + axis] = at[sent]
            ranks = self._ranks[sent]
            local_peers = set(np.unique(ranks).tolist())
            everyone = self._hierarchy.comm.allgather(tuple(sorted(local_peers)))
            peers = {rank}
            for other, theirs in enumerate(everyone):
                if other in local_peers or rank in theirs:
                    peers.add(other)
            self._distributed_plan = (
                self._sources[here],
                self._targets[here],
                self._sources[sent],
                rows,
                ranks,
                tuple(sorted(peers)),
                any(everyone),
            )
        return self._distributed_plan

    def _execute_distributed_host(self, field: HierarchyStorage) -> None:
        """Add the copies on the host: local moves in the flat field, remote by neighbours."""
        (
            sources,
            destinations,
            remote_sources,
            rows,
            ranks,
            neighbours,
            has_remote,
        ) = self._distributed_plan_cpu()
        data, components = self._values(field), self._components
        local_values = data[sources]
        remote_values = (
            np.asarray(data[remote_sources], dtype=np.float64)
            if remote_sources.size
            else None
        )
        if sources.size:
            data[sources] = 0.0
        if remote_values is not None:
            rows[:, -components:] = remote_values.reshape(-1, components)
            data[remote_sources] = 0.0
        if sources.size:
            np.add.at(data, destinations, local_values)
        if not has_remote:
            return
        received = mpa.migrate(
            ranks, rows, comm=self._hierarchy.comm, neighbours=neighbours
        )
        received_rows = np.asarray(received[0])
        if not received_rows.size:
            return
        owner, *node = np.rint(received_rows[:, :-components]).astype(np.int64).T
        values = received_rows[:, -components:]
        np.add.at(
            data,
            self._locate(owner, tuple(node))[1],
            values if data.ndim > 1 else values[:, 0],
        )

    def _execute(self, field: HierarchyStorage) -> None:
        if self._hierarchy.comm.Get_size() == 1:
            self._execute_serial(field)
            return
        pending = [
            field.array(patch).accumulate_halos(wait=False)
            for patch in self._hierarchy.local_patches
        ]
        for handle in pending:
            if handle is not None:
                handle.wait()
        if self._on_gpu:
            self._execute_device(field)
            return
        self._execute_distributed_host(field)

    def execute(self, name: FieldLike | None = None) -> None:
        """Add the halos and move the charge. Collective over the hierarchy's communicator."""
        name = self._name if name is None else name
        if name is None:
            raise ValueError(
                "the schedule was built for an unregistered field: pass the field to add up"
            )
        field = flat_field(self._hierarchy, name)
        if self._on_gpu is None:
            # where the fields are; a rank without patches does as the others
            on_gpu = field.points > 0 and xp.is_gpu(field.data)
            if self._hierarchy.comm.Get_size() > 1:
                on_gpu = self._hierarchy.comm.allreduce(on_gpu, op=MPI.LOR)
            self._on_gpu = bool(on_gpu)
        backend = "cupy" if self._on_gpu else "numpy"
        # mpiarray makes its indices and buffers with the active backend
        with nullcontext() if xp.get_backend() == backend else xp.use_backend(backend):
            if self._on_gpu and self._halo_index is not None:
                self._halo_index = xp.asarray(self._halo_index)
            self._execute(field)
