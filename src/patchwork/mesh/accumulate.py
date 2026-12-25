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
The other copies end up zero, so the sum over all copies is kept. The transport is one
``Alltoallv`` (`mpiarray.migrate`) over the hierarchy's communicator.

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

    def __init__(self, hierarchy: AMRHierarchy, name: str) -> None:
        """Find, for every node a rank holds, where its charge goes."""
        spec = hierarchy._field_specs[name]
        if spec["centering"] != "node":
            raise NotImplementedError("the scatter-add is for node-centered fields")
        self._hierarchy = hierarchy
        self._name = name
        ratio = hierarchy.refinement_ratio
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
        span = np.array([ratio ** (finest - patch.level) for patch in patches])
        lower = np.array([[lo for lo, _ in patch.box] for patch in patches])
        sizes = np.array([hierarchy.level_shape(patch.level) for patch in patches])
        extent = np.array([[hi - lo for lo, hi in patch.box] for patch in patches])
        for number, patch in enumerate(
            patches
        ):  # coarse to fine: the finest paints last
            axes = []
            for axis, (lo, hi) in enumerate(patch.box):
                index = np.arange(lo, hi + 1) * span[number]
                axes.append(index % lattice[axis] if periodic[axis] else index)
            table[np.ix_(*axes)] = number

        from patchwork.mesh.hierarchy import _by_patch, _gather_blocks

        blocks = hierarchy._schedule("blocks", name, _gather_blocks)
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
        arrays = [patch.field(name) for _, patch in local]
        if local:
            numbers = np.array([n for n, _ in local], dtype=np.int64)
            first = np.array(
                [[b0 for b0, _ in a.layout.index_bounds] for a in arrays],
                dtype=np.int64,
            ).reshape(len(local), ndim)
            shape = np.array(
                [[b1 - b0 for b0, b1 in a.layout.index_bounds] for a in arrays],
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
                value = (lower[number, axis] + node[axis]) * span[number]
                key.append(value % lattice[axis] if periodic[axis] else value)
            owner = table[tuple(key)].astype(np.int64)
            if (owner < 0).any():
                raise RuntimeError(
                    "a node of a patch is not a node of the composite mesh"
                )
            target = []
            for axis in range(ndim):
                at = key[axis] // span[owner]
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
            for k, ((patch_number, _), array) in enumerate(
                zip(local, arrays, strict=True)
            ):
                part = chosen_all[bounds_of[k] : bounds_of[k + 1]]
                halo = array.layout.halo
                self._moves.append(
                    {
                        "patch": patch_number,
                        "array": array,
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
        self._local: dict[int, tuple[Any, tuple[int, ...]]] = {}
        for number, patch in enumerate(patches):
            if patch.is_local:
                array = patch.field(name)
                layout = array.layout
                offset = tuple(
                    h - b0
                    for (b0, _), h in zip(layout.index_bounds, layout.halo, strict=True)
                )
                self._local[number] = (array, offset)
        self._serial: tuple[list, list, list] | None = None
        self._flat_plan: tuple[Any, Any, Any] | None = None
        self._distributed_plan: tuple[Any, ...] | None = None
        self._distributed_gpu: bool | None = None
        self._copies = xp.memory.DeviceCopies()

    def _serial_plan(self) -> tuple[list, list, list]:
        """The halo frames, the copies that move and their owners, for one rank."""
        halos = []
        for patch in self._hierarchy.local_patches:
            array = patch.field(self._name)
            storage = array.local_with_halos
            halo = array.layout.halo
            frame = []
            for axis, width in enumerate(halo):
                if width:
                    before = (slice(None),) * axis
                    frame.append((*before, slice(0, width)))
                    frame.append((*before, slice(storage.shape[axis] - width, None)))
            halos.append((array, frame))
        moves, owners, nodes = [], [], []
        for move in self._moves:
            array = move["array"]
            shape = array.local_with_halos.shape
            flat = np.ravel_multi_index(move["storage"], shape)
            moves.append((array, flat))
            owners.append(move["owner"])
            nodes.append(move["node"])
        targets = []
        if moves:
            owner = np.concatenate(owners)
            node = [
                np.concatenate([at[axis] for at in nodes])
                for axis in range(self._hierarchy.ndim)
            ]
            for held in np.unique(owner):
                array, offset = self._local[int(held)]
                chosen = np.flatnonzero(owner == held)
                where = tuple(
                    values[chosen] + o for values, o in zip(node, offset, strict=True)
                )
                # the distinct nodes, and which of them each copy adds to
                flat = np.ravel_multi_index(where, array.local_with_halos.shape)
                unique, inverse = np.unique(flat, return_inverse=True)
                targets.append((array, unique, inverse.reshape(-1), chosen))
        return halos, moves, targets

    def _flat_plan_cpu(self) -> tuple[Any, Any, Any]:
        """The source, owner and halo flat indices of the serial accumulate (one rank)."""
        if self._flat_plan is None:
            from patchwork.mesh.schedules import flat_field

            flat = flat_field(self._hierarchy, self._name)
            sources, destinations = [], []
            for move in self._moves:
                array = move["array"]
                shape = array.local_with_halos.shape
                sources.append(
                    np.ravel_multi_index(move["storage"], shape)
                    + int(flat.offsets[move["patch"]])
                )
                owner = move["owner"]
                dest_move = np.empty(owner.size, dtype=np.int64)
                for held in np.unique(owner):
                    chosen = owner == held
                    oarray, offset = self._local[int(held)]
                    shape_o = oarray.local_with_halos.shape
                    where = tuple(
                        node[chosen] + o
                        for node, o in zip(move["node"], offset, strict=True)
                    )
                    dest_move[chosen] = np.ravel_multi_index(where, shape_o) + int(
                        flat.offsets[int(held)]
                    )
                destinations.append(dest_move)
            src = np.concatenate(sources) if sources else np.empty(0, dtype=np.int64)
            dest = (
                np.concatenate(destinations)
                if destinations
                else np.empty(0, dtype=np.int64)
            )
            self._flat_plan = (flat.data, src, dest)
        return self._flat_plan

    def _execute_serial_flat(self) -> None:
        """The serial accumulate on the flat field of one rank, in three array passes.

        The sources, their owner copies and the halo cells are flat indices in
        `patchwork.mesh.schedules.flat_field`, so the copies move without a
        Python loop over the nodes.
        """
        data, src, dest = self._flat_plan_cpu()
        if not src.size:
            return
        values = data[src]
        data[src] = 0.0
        np.add.at(data, dest, values)

    def _execute_serial(self) -> None:
        """`execute` on one rank: every patch is one block, nothing to send.

        The halos of a block that is a whole patch are dropped (as mpiarray's
        ``accumulate_halos`` does at the edges of a patch), and the charge of the
        copies goes straight into the owner copies, along paths found at the first
        call.
        """
        if self._serial is None:
            self._serial = self._serial_plan()
        halos, moves, targets = self._serial
        module, on_gpu = np, False
        for array, frame in halos:
            storage = array.local_with_halos
            module = xp.get_array_module(storage)
            on_gpu = xp.is_gpu(storage)
            for part in frame:
                storage[part] = 0.0
        if not on_gpu:
            self._execute_serial_flat()
            return
        moves, targets = self._copies.get("serial", (tuple(moves), tuple(targets)))
        charges = []
        for array, where in moves:
            flat = array.local_with_halos.reshape(-1)
            charges.append(flat[where])
            flat[where] = 0.0  # the copy is emptied before the sum is made
        charge = module.concatenate(charges) if charges else module.empty(0)
        for array, unique, inverse, chosen in targets:
            sums = module.bincount(
                inverse, weights=charge[chosen], minlength=unique.size
            )
            array.local_with_halos.reshape(-1)[unique] += sums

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
            from patchwork.mesh.schedules import flat_field

            flat = flat_field(self._hierarchy, self._name)
            rank = self._hierarchy.comm.Get_rank()
            ndim = self._hierarchy.ndim
            local_src: list[Any] = []
            local_dst: list[Any] = []
            remote_src: list[Any] = []
            remote_rows: list[Any] = []
            remote_ranks: list[Any] = []
            for move in self._moves:
                array = move["array"]
                shape = array.local_with_halos.shape
                source = np.ravel_multi_index(move["storage"], shape) + int(
                    flat.offsets[move["patch"]]
                )
                owner = move["owner"]
                local = move["destination"] == rank
                if bool(local.any()):
                    destination = np.empty(int(local.sum()), dtype=np.int64)
                    local_owner = owner[local]
                    for held in np.unique(local_owner):
                        chosen = local_owner == held
                        oarray, offset = self._local[int(held)]
                        where = tuple(
                            node[local][chosen] + o
                            for node, o in zip(move["node"], offset, strict=True)
                        )
                        destination[chosen] = np.ravel_multi_index(
                            where, oarray.local_with_halos.shape
                        ) + int(flat.offsets[int(held)])
                    local_src.append(source[local])
                    local_dst.append(destination)
                remote = ~local
                if bool(remote.any()):
                    remote_src.append(source[remote])
                    rows = _remote_rows(int(remote.sum()), ndim)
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
                    width = ndim + 2
                    raise MemoryError(
                        f"accumulation needs {count} remote rows of {width} float64 "
                        f"values ({count * width * 8} bytes)"
                    ) from exc
            else:
                rows = _remote_rows(0, ndim)
            local_peers = set(np.unique(ranks).tolist())
            local_peers.discard(rank)
            everyone = self._hierarchy.comm.allgather(tuple(sorted(local_peers)))
            peers = {rank}
            for other, theirs in enumerate(everyone):
                if other in local_peers or rank in theirs:
                    peers.add(other)
            self._distributed_plan = (
                flat.data,
                sources,
                destinations,
                sources_remote,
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
        ndim = self._hierarchy.ndim
        owner = np.rint(received_rows[:, 0]).astype(np.int64)
        nodes = [
            np.rint(received_rows[:, 1 + axis]).astype(np.int64) for axis in range(ndim)
        ]
        values = received_rows[:, -1]
        for held in np.unique(owner):
            chosen = owner == held
            array, offset = self._local[int(held)]
            storage = array.local_with_halos
            where = tuple(
                node[chosen] + o for node, o in zip(nodes, offset, strict=True)
            )
            np.add.at(storage, where, values[chosen])

    def _execute_distributed_generic(self) -> None:
        """Add the copies on any backend through mpiarray's row migrate."""
        ndim = self._hierarchy.ndim
        destination, patch_number, charge = [], [], []
        nodes: list[list[Any]] = [[] for _ in range(ndim)]
        for move in self._moves:
            storage = move["array"].local_with_halos
            # the charge travels through the host (mpiarray's migrate takes NumPy)
            charge.append(xp.to_numpy(storage[move["storage"]]).astype(np.float64))
            storage[move["storage"]] = 0.0  # the copy is emptied before the sum is made
            destination.append(move["destination"])
            patch_number.append(move["owner"])
            for axis in range(ndim):
                nodes[axis].append(move["node"][axis])

        def joined(parts: list[Any], dtype: Any) -> Any:
            return np.concatenate(parts) if parts else np.empty(0, dtype=dtype)

        received = mpa.migrate(
            joined(destination, np.int64),
            joined(patch_number, np.int64),
            *(joined(parts, np.int64) for parts in nodes),
            joined(charge, np.float64),
            comm=self._hierarchy.comm,
        )
        number, *index, values = (xp.to_numpy(part) for part in received)
        for held in np.unique(number):
            array, offset = self._local[int(held)]
            chosen = number == held
            storage = array.local_with_halos
            if not xp.is_gpu(storage):
                np.add.at(
                    storage,
                    tuple(
                        values_[chosen] + o
                        for values_, o in zip(index, offset, strict=True)
                    ),
                    values[chosen],
                )
                continue
            flat = np.ravel_multi_index(
                tuple(
                    values_[chosen] + o
                    for values_, o in zip(index, offset, strict=True)
                ),
                storage.shape,
            )
            unique, inverse = np.unique(flat, return_inverse=True)
            sums = np.bincount(inverse.reshape(-1), weights=values[chosen])
            storage.reshape(-1)[xp.to_cupy(unique)] += xp.to_cupy(sums)

    def execute(self) -> None:
        """Add the halos and move the charge. Collective over the hierarchy's communicator."""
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
        if self._distributed_gpu is None:
            local_gpu = xp.get_backend() == "cupy" or any(
                xp.is_gpu(patch.field(self._name).local_with_halos)
                for patch in self._hierarchy.local_patches
            )
            self._distributed_gpu = bool(
                self._hierarchy.comm.allreduce(int(local_gpu), op=MPI.MAX)
            )
        if self._distributed_gpu:
            self._execute_distributed_generic()
            return
        self._execute_distributed_host()
