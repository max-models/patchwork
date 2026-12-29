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

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import AMRHierarchy


def _remote_rows(count: int, ndim: int) -> Any:
    """The ``(count, ndim + 2)`` float64 remote-row buffer, or a clear MemoryError."""
    width = ndim + 2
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
    often as needed. Collective over the hierarchy's communicator, as is `execute`.
    """

    def _backend(self) -> Any:
        """The backend of the fields: mpiarray makes its indices and buffers with the active one."""
        backend = "cupy" if self._on_gpu else "numpy"
        if xp.get_backend() == backend:
            return nullcontext()
        return xp.use_backend(backend)

    def _owner_table(self, boxes: np.ndarray, span: np.ndarray) -> np.ndarray:
        """The patch that owns every node of the finest lattice, -1 where there is no node."""
        hierarchy = self._hierarchy
        periodic = hierarchy.periodic
        lattice = hierarchy.level_shape(hierarchy.max_level)
        table = np.full(
            [n if wrap else n + 1 for n, wrap in zip(lattice, periodic, strict=True)],
            -1,
            dtype=np.int32,
        )
        ends = (boxes * span[:, None, None]).tolist()
        # coarse to fine, so that the finest patch paints last
        for number, (box, step) in enumerate(zip(ends, span.tolist(), strict=True)):
            axes = []
            for (lo, hi), n, wrap in zip(box, lattice, periodic, strict=True):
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

    def _find_moves(self) -> None:
        """The nodes of this rank's blocks whose charge moves, in the order of the patches.

        For all patches at once: the index of each in the rank's flat field
        (`_sources`), its owner patch and node there (`_owner`, `_node`), and the rank
        that holds it (`_ranks`).
        """
        from patchwork.mesh.schedules import _patch_meta, flat_field, placement

        hierarchy, ndim = self._hierarchy, self._hierarchy.ndim
        ratio, finest = hierarchy.refinement_ratio, hierarchy.max_level
        periodic = hierarchy.periodic
        lattice = hierarchy.level_shape(finest)
        _, boxes, levels, *_ = _patch_meta(hierarchy)
        boxes = boxes[:, :ndim]
        lower, extent = boxes[:, :, 0], boxes[:, :, 1] - boxes[:, :, 0]
        span = ratio ** (finest - levels)
        cells = np.array([hierarchy.level_shape(n) for n in range(finest + 1)])[levels]
        table = self._owner_table(boxes, span)
        self._data = flat_field(hierarchy, self._name).data
        self._placement = placement(hierarchy, self._name)
        halo, offsets = self._placement.halo, self._placement.offsets

        # the blocks this rank holds: whole patches, but for those on several ranks
        local = np.flatnonzero(offsets >= 0)
        first = np.zeros((local.size, ndim), dtype=np.int64)
        shape = extent[local] + 1
        shared = [number for number in self._placement.shared if offsets[number] >= 0]
        for number in shared:
            layout = hierarchy.patches[number].field(self._name).layout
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
            value = (lower[number, axis] + node[axis]) * span[number]
            key.append(value % lattice[axis] if periodic[axis] else value)
        owner = table[tuple(key)].astype(np.int64)
        if (owner < 0).any():
            raise RuntimeError("a node of a patch is not a node of the composite mesh")
        target = []
        for axis in range(ndim):
            at = key[axis] // span[owner]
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
                    f"field {self._name!r} is replicated (split=None) on the several ranks "
                    f"of a patch: allocate it with split=0 to accumulate"
                )
        self._ranks, self._targets = self._locate(self._owner, self._node)
        if hierarchy.comm.Get_size() == 1:
            halos = np.ones(self._data.size, dtype=bool)
            halos[flat] = False
            self._halo_index = xp.asarray(np.flatnonzero(halos).astype(np.intp))

    def __init__(self, hierarchy: AMRHierarchy, name: str) -> None:
        """Find, for every node a rank holds, where its charge goes."""
        if hierarchy._field_specs[name]["centering"] != "node":
            raise NotImplementedError("the scatter-add is for node-centered fields")
        self._hierarchy = hierarchy
        self._name = name
        # where the fields are; a rank without patches does as the others
        on_gpu = any(
            xp.is_gpu(patch.field(name).local_with_halos)
            for patch in hierarchy.local_patches
        )
        if hierarchy.comm.Get_size() > 1:
            on_gpu = hierarchy.comm.allreduce(on_gpu, op=MPI.LOR)
        self._on_gpu = bool(on_gpu)
        self._halo_index: Any = None
        self._distributed_plan: tuple[Any, ...] | None = None
        self._device_plan: tuple[Any, Any] | None = None
        with self._backend():
            self._find_moves()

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
            zeros = np.zeros_like(source_index)
            plan = mpa.IndexPlan(
                np.concatenate([kept, sending, sender]),
                zeros,
                source_index,
                np.concatenate([kept, destination[sent], receiving]),
                zeros,
                target_index,
                mode="add",
                comm=comm,
            )
            self._device_plan = (plan, xp.asarray(source.astype(np.intp)))
        return self._device_plan

    def _execute_device(self) -> None:
        """Add the copies on the device; only the values for other ranks go to MPI."""
        plan, sources = self._gpu_plan()
        plan.execute([self._data], [self._data])
        # an owner copy never moves, so no value that was added is emptied here
        if sources.size:
            self._data[sources] = 0.0

    def _execute_serial(self) -> None:
        """`execute` on one rank: every patch is one block, nothing to send.

        The halos of a block that is a whole patch are dropped (as mpiarray's
        ``accumulate_halos`` does at the edges of a patch), and the charge of the
        copies goes straight into the owner copies. All in the flat field, without a
        loop over the patches.
        """
        data = self._data
        if self._halo_index.size:
            data[self._halo_index] = 0.0
        if self._on_gpu:
            self._execute_device()
        elif self._sources.size:
            values = data[self._sources]
            data[self._sources] = 0.0
            np.add.at(data, self._targets, values)

    def _distributed_plan_cpu(self) -> tuple[Any, ...]:
        """Flat indices of the local moves and packed neighbour rows of the others.

        Local copies move directly in the host flat field (``flat_field``), and only
        copies whose owner is on another rank are packed into rows of ``(owner
        patch, node indices..., charge)``. The neighbour graph is symmetric and
        built once from the destinations the ranks report, so a step exchanges
        nothing with ranks that share no moving node. There is no fixed marker cap:
        the temporary remote buffer is ``(remote, ndim + 2)`` float64 per rank, and
        an allocation failure raises `MemoryError` rather than dropping rows.
        """
        if self._distributed_plan is None:
            rank = self._hierarchy.comm.Get_rank()
            here = self._ranks == rank
            sent = np.flatnonzero(~here)
            rows = _remote_rows(sent.size, self._hierarchy.ndim)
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
                self._data,
                self._sources[here],
                self._targets[here],
                self._sources[sent],
                rows,
                ranks,
                tuple(sorted(peers)),
                any(everyone),
            )
        return self._distributed_plan

    def _execute_distributed_host(self) -> None:
        """Add the copies on the host: local moves in the flat field, remote by neighbours."""
        (
            data,
            sources,
            destinations,
            remote_sources,
            rows,
            ranks,
            neighbours,
            has_remote,
        ) = self._distributed_plan_cpu()
        local_values = data[sources]
        remote_values = (
            np.asarray(data[remote_sources], dtype=np.float64)
            if remote_sources.size
            else None
        )
        if sources.size:
            data[sources] = 0.0
        if remote_sources.size:
            rows[:, -1] = remote_values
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
        owner, *node = np.rint(received_rows[:, :-1]).astype(np.int64).T
        np.add.at(data, self._locate(owner, tuple(node))[1], received_rows[:, -1])

    def _execute(self) -> None:
        if self._hierarchy.comm.Get_size() == 1:
            self._execute_serial()
            return
        pending = [
            patch.field(self._name).accumulate_halos(wait=False)
            for patch in self._hierarchy.local_patches
        ]
        for handle in pending:
            if handle is not None:
                handle.wait()
        if self._on_gpu:
            self._execute_device()
            return
        self._execute_distributed_host()

    def execute(self) -> None:
        """Add the halos and move the charge. Collective over the hierarchy's communicator."""
        with self._backend():
            self._execute()
