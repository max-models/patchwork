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

from typing import TYPE_CHECKING, Any

import cunumpy as xp
import mpiarray as mpa
import numpy as np
from maybempi import MPI
from methodcard import method

from patchwork.mesh.schedules import (
    component_rows,
    field_spec,
    flat_field,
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

    def __init__(self, hierarchy: AMRHierarchy, name: FieldLike) -> None:
        """Find, for every node a rank holds, where its charge goes."""
        spec = field_spec(hierarchy, name)
        if spec["centering"] != "node":
            raise NotImplementedError("the scatter-add is for node-centered fields")
        self._hierarchy = hierarchy
        # an unregistered field is not kept: `execute` needs one then
        self._name = name if isinstance(name, str) else name.name
        self._components = int(spec.get("num_components") or 1)
        # the same for every field of this geometry
        self._offsets = flat_field(hierarchy, name).offsets
        finest = hierarchy.max_level
        periodic = hierarchy.periodic
        lattice = np.asarray(hierarchy.level_shape(finest), dtype=np.int64)
        patches = hierarchy.patches
        ndim = hierarchy.ndim

        table = np.full(
            tuple(
                int(n) if wrap else int(n) + 1
                for n, wrap in zip(lattice, periodic, strict=True)
            ),
            -1,
            dtype=np.int32,
        )
        span = np.array(
            [hierarchy.level_scale(finest, patch.level) for patch in patches]
        )
        lower = np.array([[lo for lo, _ in patch.box] for patch in patches])
        sizes = np.array([hierarchy.level_shape(patch.level) for patch in patches])
        extent = np.array([[hi - lo for lo, hi in patch.box] for patch in patches])
        for number, patch in enumerate(
            patches
        ):  # coarse to fine: the finest paints last
            axes = []
            for axis, (lo, hi) in enumerate(patch.box):
                index = np.arange(lo, hi + 1) * span[number, axis]
                axes.append(index % lattice[axis] if periodic[axis] else index)
            table[np.ix_(*axes)] = number

        from patchwork.mesh.hierarchy import _by_patch

        blocks = hierarchy._field_blocks(name)
        # the rank of every patch held by one rank (-1 for several)
        single = np.full(len(patches), -1, dtype=np.int64)
        for number in range(len(patches)):
            members, replicated = blocks[number]
            if len(members) == 1 and not replicated:
                single[number] = members[0][0]
        # per local patch: the storage of the nodes that move, and where each goes;
        # the nodes of all local patches at once, then split by patch
        self._moves: list[dict[str, Any]] = []
        local = [(n, p) for n, p in enumerate(patches) if p.is_local]
        layouts = [point_layout(hierarchy, name, patch) for _, patch in local]
        if local:
            numbers = np.array([n for n, _ in local], dtype=np.int64)
            first = np.array(
                [[b0 for b0, _ in a.index_bounds] for a in layouts],
                dtype=np.int64,
            ).reshape(len(local), ndim)
            shape = np.array(
                [[b1 - b0 for b0, b1 in a.index_bounds] for a in layouts],
                dtype=np.int64,
            ).reshape(len(local), ndim)
            sizes_local = np.prod(shape, axis=1).astype(np.intp)  # np.repeat: intp
            which = np.repeat(np.arange(len(local)), sizes_local)  # local patch
            rest = np.arange(which.size) - np.repeat(
                np.cumsum(sizes_local) - sizes_local, sizes_local
            )
            node = [np.empty(0, dtype=np.int64)] * ndim  # in the patch's indices
            for axis in range(ndim - 1, -1, -1):
                span_axis = shape[which, axis]
                node[axis] = first[which, axis] + rest % span_axis
                rest = rest // span_axis
            number = numbers[which]
            key = []
            for axis in range(ndim):
                value = (lower[number, axis] + node[axis]) * span[number, axis]
                key.append(value % lattice[axis] if periodic[axis] else value)
            owner = table[tuple(key)].astype(np.int64)
            if (owner < 0).any():
                raise RuntimeError(
                    "a node of a patch is not a node of the composite mesh"
                )
            target = []
            for axis in range(ndim):
                at = key[axis] // span[owner, axis]
                if periodic[axis]:
                    # a node on the seam has two copies in a patch that spans it, at
                    # the start and at the end of the axis: the upper one is the owner
                    # (the one CompositeNodes.from_patches reads, the last it writes)
                    above = at + sizes[owner, axis]
                    inside = above <= lower[owner, axis] + extent[owner, axis]
                    at = np.where(inside, above, at)
                    at = np.where(at < lower[owner, axis], at + sizes[owner, axis], at)
                target.append(at - lower[owner, axis])
            if any(
                ((target[axis] < 0) | (target[axis] > extent[owner, axis])).any()
                for axis in range(ndim)
            ):
                raise RuntimeError("the owner copy of a node is outside its patch")
            moving = owner != number
            for axis in range(ndim):
                moving |= target[axis] != node[axis]
            chosen_all = np.flatnonzero(moving)
            owners_all = owner[chosen_all]
            # an owner on one rank: that rank; else the rank whose block has the node
            destination_all = single[owners_all]
            several = np.flatnonzero(destination_all < 0)
            for held, part in _by_patch(owners_all[several]):
                chosen = several[part]
                members, replicated = blocks[held]
                if replicated:
                    raise ValueError(
                        f"field {name!r} is replicated (split=None) on the several ranks "
                        f"of a patch: allocate it with split=0 to accumulate"
                    )
                for rank, bounds in members:
                    inside = np.ones(chosen.size, dtype=bool)
                    for axis, (a0, a1) in enumerate(bounds):
                        values = target[axis][chosen_all[chosen]]
                        inside &= (values >= a0) & (values < a1)
                    destination_all[chosen[inside]] = rank
            bounds_of = np.searchsorted(which[chosen_all], np.arange(len(local) + 1))
            for k, ((patch_number, _), layout) in enumerate(
                zip(local, layouts, strict=True)
            ):
                part = chosen_all[bounds_of[k] : bounds_of[k + 1]]
                halo = layout.halo
                self._moves.append(
                    {
                        "patch": patch_number,
                        "shape": layout.storage_shape,
                        "storage": tuple(
                            node[axis][part] - first[k, axis] + halo[axis]
                            for axis in range(ndim)
                        ),
                        "destination": destination_all[bounds_of[k] : bounds_of[k + 1]],
                        "owner": owner[part],
                        "node": tuple(target[axis][part] for axis in range(ndim)),
                    }
                )
        # where the received charge goes: the block of every local patch, as the
        # offset from a node's index in the patch to its place in the storage
        self._local: dict[int, tuple[mpa.Layout, tuple[int, ...]]] = {}
        for (number, _), layout in zip(local, layouts, strict=True):
            offset = tuple(
                h - b0
                for (b0, _), h in zip(layout.index_bounds, layout.halo, strict=True)
            )
            self._local[number] = (layout, offset)
        self._on_gpu: bool | None = None
        self._halo_index: Any = None
        self._flat_plan: tuple[Any, Any] | None = None
        self._distributed_plan: tuple[Any, ...] | None = None
        self._device_plan: tuple[Any, Any] | None = None

    def _values(self, field: HierarchyStorage) -> Any:
        """The values of ``field``, with a row per point if it has several components."""
        if self._components == 1:
            return field.data
        return field.data.reshape(-1, self._components)

    def _drop_halos(self, field: HierarchyStorage) -> None:
        """Empty the halo of every local patch."""
        for patch in self._hierarchy.local_patches:
            array = field.array(patch)
            storage = array.local_with_halos
            for axis, width in enumerate(array.layout.halo):
                if width:
                    before = (slice(None),) * axis
                    storage[(*before, slice(0, width))] = 0.0
                    storage[(*before, slice(storage.shape[axis] - width, None))] = 0.0

    def _flat_plan_cpu(self) -> tuple[Any, Any]:
        """The source, owner and halo flat indices of the serial accumulate (one rank)."""
        if self._flat_plan is None:
            sources, destinations = [], []
            for move in self._moves:
                sources.append(
                    np.ravel_multi_index(move["storage"], move["shape"])
                    + int(self._offsets[move["patch"]])
                )
                owner = move["owner"]
                dest_move = np.empty(owner.size, dtype=np.int64)
                for held in np.unique(owner):
                    chosen = owner == held
                    layout, offset = self._local[int(held)]
                    where = tuple(
                        node[chosen] + o
                        for node, o in zip(move["node"], offset, strict=True)
                    )
                    dest_move[chosen] = np.ravel_multi_index(
                        where, layout.storage_shape
                    ) + int(self._offsets[int(held)])
                destinations.append(dest_move)
            src = np.concatenate(sources) if sources else np.empty(0, dtype=np.int64)
            dest = (
                np.concatenate(destinations)
                if destinations
                else np.empty(0, dtype=np.int64)
            )
            self._flat_plan = (src, dest)
        return self._flat_plan

    def _execute_serial_flat(self, field: HierarchyStorage) -> None:
        """The serial accumulate on the flat field of one rank, in three array passes.

        The sources, their owner copies and the halo cells are flat indices in
        `patchwork.mesh.schedules.flat_field`, so the copies move without a
        Python loop over the nodes.
        """
        src, dest = self._flat_plan_cpu()
        if not src.size:
            return
        data = self._values(field)
        values = data[src]
        data[src] = 0.0
        np.add.at(data, dest, values)

    def _drop_halos_device(self, field: HierarchyStorage) -> None:
        """Empty the halos of all local patches in one assignment to the flat field."""
        data = self._values(field)
        if self._halo_index is None:
            inside = np.zeros(data.shape[0], dtype=bool)
            for number, (layout, _) in self._local.items():
                shape = layout.storage_shape
                block = np.zeros(shape, dtype=bool)
                block[
                    tuple(
                        slice(width, size - width)
                        for width, size in zip(layout.halo, shape, strict=True)
                    )
                ] = True
                start = int(self._offsets[number])
                inside[start : start + block.size] = block.reshape(-1)
            self._halo_index = xp.asarray(np.flatnonzero(~inside).astype(np.intp))
        if self._halo_index.size:
            data[self._halo_index] = 0.0

    def _flat_targets(self, owner: np.ndarray, node: tuple[np.ndarray, ...]) -> Any:
        """The indices in this rank's flat field of nodes of patches it holds."""
        flat = np.empty(owner.size, dtype=np.int64)
        for held in np.unique(owner):
            chosen = owner == held
            layout, offset = self._local[int(held)]
            where = tuple(at[chosen] + o for at, o in zip(node, offset, strict=True))
            flat[chosen] = np.ravel_multi_index(where, layout.storage_shape) + int(
                self._offsets[int(held)]
            )
        return flat

    def _gpu_plan(self) -> tuple[Any, Any]:
        """The plan that adds the moving nodes to their owners, and their flat indices.

        Collective: the owners' ranks get the patch and the node of every value
        they will receive once, here, so a step sends only the values.
        """
        if self._device_plan is None:
            comm, ndim = self._hierarchy.comm, self._hierarchy.ndim
            rank = comm.Get_rank()
            empty = np.empty(0, dtype=np.int64)
            source = np.concatenate(
                [empty]
                + [
                    np.ravel_multi_index(move["storage"], move["shape"])
                    + int(self._offsets[move["patch"]])
                    for move in self._moves
                ]
            )
            destination = np.concatenate(
                [empty] + [move["destination"] for move in self._moves]
            )
            owner = np.concatenate([empty] + [move["owner"] for move in self._moves])
            node = tuple(
                np.concatenate([empty] + [move["node"][axis] for move in self._moves])
                for axis in range(ndim)
            )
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
            target_here = self._flat_targets(
                owner[here], tuple(at[here] for at in node)
            )
            target_received = self._flat_targets(
                received_owner[rows], tuple(at[rows] for at in received_node)
            )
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
        copies goes straight into the owner copies, along paths found at the first
        call.
        """
        if self._on_gpu:
            self._drop_halos_device(field)
            self._execute_device(field)
            return
        self._drop_halos(field)
        self._execute_serial_flat(field)

    def _distributed_plan_cpu(self) -> tuple[Any, ...]:
        """Flat indices of the local moves and packed neighbour rows of the others.

        Local copies move directly in the host flat field (``flat_field``), and only
        copies whose owner is on another rank are packed into rows of ``(owner
        patch, node indices..., charges...)``. The neighbour graph is symmetric and
        built once from the destinations the ranks report, so a step exchanges
        nothing with ranks that share no moving node. There is no fixed marker cap:
        the temporary remote buffer is ``(remote, ndim + 1 + components)`` float64 per rank, and
        an allocation failure raises `MemoryError` rather than dropping rows.
        """
        if self._distributed_plan is None:
            rank = self._hierarchy.comm.Get_rank()
            ndim = self._hierarchy.ndim
            width = ndim + 1 + self._components
            local_src: list[Any] = []
            local_dst: list[Any] = []
            remote_src: list[Any] = []
            remote_rows: list[Any] = []
            remote_ranks: list[Any] = []
            for move in self._moves:
                source = np.ravel_multi_index(move["storage"], move["shape"]) + int(
                    self._offsets[move["patch"]]
                )
                owner = move["owner"]
                local = move["destination"] == rank
                if bool(local.any()):
                    destination = np.empty(int(local.sum()), dtype=np.int64)
                    local_owner = owner[local]
                    for held in np.unique(local_owner):
                        chosen = local_owner == held
                        layout, offset = self._local[int(held)]
                        where = tuple(
                            node[local][chosen] + o
                            for node, o in zip(move["node"], offset, strict=True)
                        )
                        destination[chosen] = np.ravel_multi_index(
                            where, layout.storage_shape
                        ) + int(self._offsets[int(held)])
                    local_src.append(source[local])
                    local_dst.append(destination)
                remote = ~local
                if bool(remote.any()):
                    remote_src.append(source[remote])
                    rows = _remote_rows(int(remote.sum()), width)
                    rows[:, 0] = owner[remote]
                    for axis in range(ndim):
                        rows[:, 1 + axis] = move["node"][axis][remote]
                    remote_rows.append(rows)
                    remote_ranks.append(move["destination"][remote])
            empty = np.empty(0, dtype=np.int64)
            sources = np.concatenate(local_src) if local_src else empty
            destinations = np.concatenate(local_dst) if local_dst else empty
            sources_remote = np.concatenate(remote_src) if remote_src else empty
            ranks = np.concatenate(remote_ranks) if remote_ranks else empty
            if remote_rows:
                count = sum(int(part.shape[0]) for part in remote_rows)
                try:
                    rows = np.concatenate(remote_rows, axis=0)
                except MemoryError as exc:
                    raise MemoryError(
                        f"accumulation needs {count} remote rows of {width} float64 "
                        f"values ({count * width * 8} bytes)"
                    ) from exc
            else:
                rows = _remote_rows(0, width)
            local_peers = set(np.unique(ranks).tolist())
            local_peers.discard(rank)
            everyone = self._hierarchy.comm.allgather(tuple(sorted(local_peers)))
            peers = {rank}
            for other, theirs in enumerate(everyone):
                if other in local_peers or rank in theirs:
                    peers.add(other)
            self._distributed_plan = (
                sources,
                destinations,
                sources_remote,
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
        data = self._values(field)
        local_values = data[sources]
        remote_values = (
            np.asarray(data[remote_sources], dtype=np.float64)
            if remote_sources.size
            else None
        )
        if sources.size:
            data[sources] = 0.0
        if remote_values is not None:
            rows[:, -self._components :] = remote_values.reshape(-1, self._components)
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
        ndim = self._hierarchy.ndim
        owner = np.rint(received_rows[:, 0]).astype(np.int64)
        nodes = [
            np.rint(received_rows[:, 1 + axis]).astype(np.int64) for axis in range(ndim)
        ]
        values = received_rows[:, -self._components :]
        for held in np.unique(owner):
            chosen = owner == held
            layout, offset = self._local[int(held)]
            where = tuple(
                node[chosen] + o for node, o in zip(nodes, offset, strict=True)
            )
            flat = np.ravel_multi_index(where, layout.storage_shape)
            np.add.at(
                data,
                flat + int(self._offsets[int(held)]),
                values[chosen] if data.ndim > 1 else values[chosen, 0],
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
        if xp.get_backend() == backend:
            self._execute(field)
        else:  # mpiarray makes its indices and buffers with the active backend
            with xp.use_backend(backend):
                self._execute(field)
