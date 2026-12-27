r"""Values of a space between the ranks that own them and the ranks that need them.

In a distributed solve every rank holds the rows of the entities it owns,
``owned``: the nodes (edges, faces) that do not hang whose owner rank
(`CompositeNodes.node_ranks`, `CompositeEdges.edge_ranks`,
`CompositeFaces.face_ranks`: the lowest of the ranks of the leaf cells around
it) is the rank. The transports work on values of those entities without
gathering a vector of all of them on any rank:

- `Fetch`: the values at any entities a rank names, from their owners. A
  hanging entity is the combination of the entities it hangs from (the rows of
  the constraint ``T``), so a fetch reproduces the composite field exactly,
  also next to a coarse–fine edge.
- `OwnedDeposit` (nodes): the transpose. Each rank deposits its own point
  charges on the nodes, hands the charge of the hanging nodes to the nodes they
  hang from (``T^T``) and sends what it put on every node to the node's owner,
  where the ranks' parts are added: the charge of all ranks on the owned
  nodes, which is what the owner's rows of the solve need.
- `RankSum`: values a rank has on any entities it names, hanging ones included
  (the deposits of its own markers or currents on the entities of its cells),
  summed over every rank that names the entity and handed back to each of
  them; or, with the hanging entities' share given to their parents
  (``T^T``), summed on the owners of ``owned``.

All are mpiarray `IndexPlan` objects (`HostExchange`) built once per mesh. The
requests of the ranks are exchanged once when a plan is built; afterwards every
call is one ``Alltoallv`` of the entries that cross ranks. The hierarchy's boxes
stay on every rank. `CompositeNodes` numbers all nodes on every rank; the nodes of a
distributed solver (`patchwork.spaces.distributed_nodes.DistributedNodes`) are those
of the rank's own patches and their halos, and `Fetch` and `RankSum` ask the other
ranks for the owners' part of the constraint.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np
import scipy.sparse as sparse
from methodcard import method
from mpiarray import IndexPlan

if TYPE_CHECKING:
    from collections.abc import Iterator

    from patchwork.spaces.distributed_nodes import DistributedNodes
    from patchwork.spaces.nodes import CompositeNodes


@contextmanager
def raised_on_all(comm: Any, what: str) -> Iterator[None]:
    """Raise on every rank if the block raises on one; the block does not communicate.

    Each rank does its own part, with the caller's functions or arguments: an error on
    some of them must not leave the others waiting. Collective.
    """
    error: Exception | None = None
    try:
        yield
    except Exception as problem:  # noqa: BLE001 - raised again below, on all ranks
        error = problem
    if comm.Get_size() > 1:
        texts = comm.allgather(None if error is None else repr(error))
        if error is None and any(text is not None for text in texts):
            rank = next(k for k, text in enumerate(texts) if text is not None)
            raise RuntimeError(f"rank {rank} could not {what}: {texts[rank]}")
    if error is not None:
        raise error


class HostExchange:
    """An `mpiarray.IndexPlan` from one host vector per rank to another.

    The plan packs on cunumpy's active backend, which may be CuPy, while the
    values of a distributed solve are on the host: a call hands it arrays of
    that backend and brings the result back. With ``add`` the values that reach
    one entry are added, on the host: every value travels to a place of its own,
    since the plan's ``"add"`` mode needs ``add.at``, which cunumpy's CuPy
    namespace does not have.
    """

    def __init__(
        self,
        source_rank: np.ndarray,
        source_index: np.ndarray,
        target_rank: np.ndarray,
        target_index: np.ndarray,
        size: int,
        comm: Any,
        *,
        add: bool = False,
    ) -> None:
        """Build the plan from its rows, for ``size`` entries here. Collective."""
        self._size = self._places = int(size)
        self._entries: np.ndarray | None = None
        if add:
            here = target_rank == comm.Get_rank()
            self._entries = target_index[here]
            self._places = self._entries.size
            target_index = target_index.copy()
            target_index[here] = np.arange(self._places)
        zeros = np.zeros(source_rank.size, dtype=np.int64)
        self._plan = IndexPlan(
            source_rank, zeros, source_index, target_rank, zeros, target_index,
            comm=comm,
        )  # fmt: skip

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """The entries of this rank from the ranks' host ``values``. Collective."""
        target = xp.zeros(self._places, dtype=float)
        self._plan.execute([xp.asarray(np.ascontiguousarray(values))], [target])
        moved = xp.to_numpy(target)
        if self._entries is None:
            return moved
        total = np.bincount(self._entries, weights=moved, minlength=self._size)
        return total.astype(float, copy=False)  # integers if nothing arrives


class _View:
    """What the transports need of a space whose entities are numbered on every rank."""

    def __init__(
        self, kind: str, count: int, ranks: np.ndarray, comm: Any, space: Any
    ) -> None:
        """The ``count`` entities of ``space`` and the rank that owns each."""
        self.kind, self.count, self.ranks = kind, count, ranks
        self.comm, self.space = comm, space
        self.hanging = space.hanging
        self._held_places: np.ndarray | None = None

    @property
    def owned(self) -> int:
        """How many of the `owned` entities are this rank's."""
        return owned(self.space).size

    @property
    def held(self) -> int:
        """How many entities have this rank as their owner, hanging ones included."""
        return int(np.count_nonzero(self.ranks == self.comm.Get_rank()))

    @property
    def sent(self) -> int:
        """The entries of `pack`."""
        return self.owned

    def owner(self, entities: np.ndarray) -> np.ndarray:
        """The rank that owns each of ``entities``."""
        return self.ranks[entities]

    def place(self, entities: np.ndarray) -> np.ndarray:
        """The place of each of ``entities``, none hanging, in its owner's `pack`."""
        return owned_index(self.space)[entities]

    def held_place(self, entities: np.ndarray) -> np.ndarray:
        """The place of each of ``entities`` among those its owner holds (`held`)."""
        if self._held_places is None:
            order = np.argsort(self.ranks, kind="stable")
            starts = np.searchsorted(self.ranks[order], self.ranks[order])
            self._held_places = np.empty(self.count, dtype=np.int64)
            self._held_places[order] = np.arange(self.count) - starts
        return self._held_places[entities]

    def pack(self, values: np.ndarray) -> np.ndarray:
        """The vector a plan reads from ``values`` on this rank's `owned` entities."""
        return values

    def unpack(self, values: np.ndarray) -> np.ndarray:
        """The values on this rank's `owned` entities from what a plan brought (`pack`)."""
        return values

    def rows(self, entities: np.ndarray) -> tuple[np.ndarray, sparse.csr_matrix]:
        """The rows of ``T`` of ``entities``: the entities they use, and the weights on these."""
        rows = sparse.csr_matrix(self.space.reduction[entities])
        used = np.unique(rows.indices).astype(np.int64)
        return used, sparse.csr_matrix(rows[:, used])


class _LocalView(_View):
    """The same of `DistributedNodes`, each rank knowing the nodes near its patches.

    The nodes of a rank are numbered one after the other, so owner and place follow from
    the number. A plan moves the block of all nodes a rank holds, whose hanging ones have
    no value of their own.
    """

    space: DistributedNodes

    def __init__(self, nodes: DistributedNodes) -> None:
        """The nodes of all ranks, from the offsets of the ranks' numbers."""
        self.kind, self.count = "node", nodes.total_nodes
        self.comm, self.space = nodes.comm, nodes
        self._free = np.flatnonzero(~nodes.local_hanging[nodes._owned_local])

    @property
    def owned(self) -> int:
        return self._free.size

    @property
    def held(self) -> int:
        return self.space.owned_numbers.size

    @property
    def sent(self) -> int:
        return self.held

    def owner(self, entities: np.ndarray) -> np.ndarray:
        return self.space.owners_of(entities)

    def place(self, entities: np.ndarray) -> np.ndarray:
        return self.space.owned_positions(entities)

    def held_place(self, entities: np.ndarray) -> np.ndarray:
        return self.space.owned_positions(entities)

    def pack(self, values: np.ndarray) -> np.ndarray:
        block = np.zeros(self.held)
        block[self._free] = values
        return block

    def unpack(self, values: np.ndarray) -> np.ndarray:
        return values[self._free]

    def rows(self, entities: np.ndarray) -> tuple[np.ndarray, sparse.csr_matrix]:
        """The rows from the owners, which know what their hanging nodes hang from. Collective."""
        return self.space.reduction_rows(entities)


def view(space: Any) -> _View:
    """The `_View` of a `CompositeNodes`, `DistributedNodes`, `CompositeEdges` or `CompositeFaces`."""
    from patchwork.spaces.distributed_nodes import DistributedNodes
    from patchwork.spaces.edges import CompositeEdges
    from patchwork.spaces.faces import CompositeFaces
    from patchwork.spaces.nodes import CompositeNodes

    if isinstance(space, DistributedNodes):
        return _LocalView(space)
    if isinstance(space, CompositeNodes):
        kind, count, ranks = "node", space.num_nodes, space.node_ranks
        comm = space.hierarchy.comm
    elif isinstance(space, CompositeEdges):
        kind, count, ranks = "edge", space.num_edges, space.edge_ranks
        comm = space.nodes.hierarchy.comm
    elif isinstance(space, CompositeFaces):
        kind, count, ranks = "face", space.num_faces, space.face_ranks
        comm = space.nodes.hierarchy.comm
    else:
        raise TypeError(
            "expected a CompositeNodes, DistributedNodes, CompositeEdges or "
            f"CompositeFaces, got {type(space).__name__}"
        )
    return _View(kind, count, ranks, comm, space)


def entity_ranks(
    nodes: CompositeNodes, cell_entities: np.ndarray, count: int
) -> np.ndarray:
    """The owner of every entity: the lowest rank of the leaf cells it belongs to.

    ``cell_entities`` holds the entities of every leaf cell, ``(m, k)``.
    """
    ranks = np.full(count, np.iinfo(np.int64).max)
    np.minimum.at(
        ranks,
        cell_entities.reshape(-1),
        np.repeat(nodes.cell_ranks, cell_entities.shape[1]),
    )
    return ranks


def owned(space: Any) -> np.ndarray:
    """The entities this rank owns: not hanging, their owner the rank; in entity order."""
    cached = space.__dict__.get("_owned_entities")
    if cached is None:
        parts = view(space)
        mine = (parts.ranks == parts.comm.Get_rank()) & ~np.asarray(parts.hanging)
        cached = np.nonzero(mine)[0]
        space._owned_entities = cached
    return cached


def owned_index(space: Any) -> np.ndarray:
    """Every entity's place in its owner's ``owned`` (-1 for a hanging one)."""
    cached = space.__dict__.get("_owned_places")
    if cached is None:
        parts = view(space)
        cached = np.full(parts.count, -1, dtype=np.int64)
        free = np.nonzero(~np.asarray(parts.hanging))[0]
        owner = parts.ranks[free]
        order = np.argsort(owner, kind="stable")
        starts = np.searchsorted(owner[order], owner[order])
        cached[free[order]] = np.arange(free.size) - starts
        space._owned_places = cached
    return cached


def _owner_rows(
    parts: _View, needed: np.ndarray, *, held: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The rows of a plan that moves the values of ``needed`` from their owners here.

    ``needed`` are entity numbers this rank wants, one target entry each in
    that order; their owner is the space's owner rank. Returns the source rank
    and index and the target rank and index of the rows this rank takes part in
    (as receiver and as sender), the owner's source being the entity's `_View.place`
    (entities that do not hang only) or, with ``held``, its `_View.held_place`.
    Collective: the ranks tell the owners what they need.
    """
    comm = parts.comm
    rank, size = comm.Get_rank(), comm.Get_size()
    owner = parts.owner(needed)
    place = np.arange(needed.size, dtype=np.int64)
    if size > 1:
        order = np.argsort(owner, kind="stable")
        bounds = np.searchsorted(owner[order], np.arange(size + 1))
        requests = [
            np.stack((needed[order[a:b]], place[order[a:b]]))
            for a, b in zip(bounds[:-1], bounds[1:], strict=True)
        ]
        asked = comm.alltoall(requests)
    else:
        requests = asked = [np.stack((needed, place))]
    index = parts.held_place if held else parts.place
    # as receiver from every other owner, in the order of the request; the rows
    # within the rank are listed once, as a sender's
    receive = list(enumerate(requests))
    send = list(enumerate(asked))
    columns: list[list[np.ndarray]] = [[] for _ in range(4)]
    for other, part in receive:
        if other == rank:
            continue
        count = part.shape[1]
        for column, values in zip(
            columns,
            (
                np.full(count, other),
                index(part[0]),
                np.full(count, rank),
                part[1],
            ),
            strict=True,
        ):
            column.append(values)
    for other, part in send:
        count = part.shape[1]
        for column, values in zip(
            columns,
            (
                np.full(count, rank),
                index(part[0]),
                np.full(count, other),
                part[1],
            ),
            strict=True,
        ):
            column.append(values)
    empty = np.zeros(0, dtype=np.int64)
    source_rank, source_index, target_rank, target_index = (
        np.concatenate([empty, *column]).astype(np.int64) for column in columns
    )
    return source_rank, source_index, target_rank, target_index


def _to_owners(
    parts: _View, support: np.ndarray, *, held: bool = False
) -> HostExchange:
    """The fetch of `_owner_rows` reversed: values on ``support`` added on the owners."""
    owner, place, rank, here = _owner_rows(parts, support, held=held)
    size = parts.held if held else parts.sent
    return HostExchange(rank, here, owner, place, size, parts.comm, add=True)


def _wanted(parts: _View, wanted: Any, *, once: bool = False) -> np.ndarray:
    """``wanted`` as int64 entity numbers. Collective.

    A number out of range (an IndexError), or with ``once`` one named twice (a
    ValueError), on one rank is raised on all.
    """
    with raised_on_all(parts.comm, f"take its {parts.kind}s"):
        numbers = np.asarray(xp.to_numpy(wanted)).astype(np.int64, copy=False)
        numbers = numbers.reshape(-1)
        bad = (numbers < 0) | (numbers >= parts.count)
        if bad.any():
            raise IndexError(
                f"{parts.kind} {int(numbers[bad][0])} is not one of the "
                f"{parts.count} {parts.kind}s"
            )
        if once and np.unique(numbers).size != numbers.size:
            raise ValueError(f"the support of a sum names a {parts.kind} twice")
    return numbers


@method(
    equations={
        "fetch": r"u_w = \sum_j T_{wj}\, u_j, \qquad u_j \text{ from the owner of } j \ (j \text{ not hanging})",
    },
    assumptions=(
        "the values are given on every rank's `owned` entities (free and fixed)",
        "the requests are exchanged once, when the fetch is built; a call is one Alltoallv",
    ),
)
class Fetch:
    """The values at the entities ``wanted`` of a space from the ranks that own them.

    Built once per mesh by the ``fetch`` of `CompositeNodes`, `DistributedNodes`,
    `CompositeEdges` or `CompositeFaces` (collective). A call ``fetch(values)`` takes this
    rank's values on the space's ``owned`` entities (the potential of
    `NodalPoisson.solve_owned`) and returns the values at ``wanted``, in its
    order: an entity that does not hang from its owner, a hanging one combined
    from those it hangs from with the rows of the constraint ``T``.
    Collective.

    Attributes:
        wanted: The entity numbers, as given.
        needed: The entities that do not hang whose values are fetched.
    """

    def __init__(self, space: Any, wanted: Any) -> None:
        """Find the entities the values depend on and exchange the requests."""
        parts = view(space)
        self._parts = parts
        self.wanted = _wanted(parts, wanted)
        self.needed, self._map = parts.rows(self.wanted)
        self._owned = parts.owned
        self._plan = HostExchange(
            *_owner_rows(parts, self.needed), self.needed.size, parts.comm
        )

    def __call__(self, values: Any) -> np.ndarray:
        """The values at ``wanted`` from this rank's ``values`` on its owned entities."""
        values = np.ascontiguousarray(xp.to_numpy(values), dtype=float).reshape(-1)
        if values.size != self._owned:
            raise ValueError(
                f"expected the values of the {self._owned} owned {self._parts.kind}s, "
                f"got {values.size}"
            )
        return self._map @ self._plan(self._parts.pack(values))


@method(
    equations={
        "owned": r"Q_j = \sum_{\text{ranks}} \big(T^\top Q^{(r)}\big)_j, \qquad j \text{ owned here}",
    },
    assumptions=(
        "each rank deposits its own points (`CompositeNodes.deposit`), the hanging nodes' "
        "charge goes to their parents locally",
        "the plan covers the nodes this rank's leaf cells reach; charge on other nodes "
        "(points on other ranks' cells) is sent by a plan built for that call",
    ),
)
class OwnedDeposit:
    """The charge of every rank's points, summed on the nodes' owners.

    Built once per mesh by `CompositeNodes.deposit_owned` (collective): the
    plan sends the nodes this rank's leaf cells reach, through the
    interpolation of the hanging nodes, to their owners and adds them there.
    A call deposits this rank's points, hands the hanging nodes' charge to
    their parents (``T^T``) and returns the charge of all ranks on this rank's
    ``CompositeNodes.owned``. A point on a leaf cell of another rank (one that
    has not migrated yet) still counts: its nodes go by a plan made for that
    call, when any rank has such a point. Collective.

    Attributes:
        support: The nodes that do not hang that this rank's leaf cells reach.
    """

    def _sum_plan(self, support: np.ndarray) -> HostExchange:
        """The plan that adds this rank's charge on ``support`` to the owners."""
        return _to_owners(view(self._nodes), support)

    def __init__(self, nodes: CompositeNodes) -> None:
        """Find the nodes this rank reaches and exchange them with their owners."""
        self._nodes = nodes
        comm = nodes.hierarchy.comm
        self._comm = comm
        mine = nodes.cell_corners[nodes.cell_ranks == comm.Get_rank()].reshape(-1)
        reach = sparse.csr_matrix(nodes.reduction[np.unique(mine)])
        self.support = np.unique(reach.indices).astype(np.int64)
        self._plan = self._sum_plan(self.support)
        self._outside = np.ones(nodes.num_nodes, dtype=bool)
        self._outside[self.support] = False
        self._transposed = sparse.csr_matrix(nodes.reduction.T)

    def __call__(self, points: Any, charges: Any, *, patches: Any = None) -> np.ndarray:
        """The charge of all ranks' points on this rank's owned nodes."""
        nodes = self._nodes
        local = xp.to_numpy(nodes.deposit(points, charges, patches=patches))
        reduced = self._transposed @ np.asarray(local, dtype=float)
        result = self._plan(reduced[self.support])
        stray = np.nonzero(self._outside & (reduced != 0.0))[0]
        # points off this rank's cells (not migrated yet): a plan for this call
        if self._comm.allreduce(int(stray.size)) > 0:
            result = result + self._sum_plan(stray)(reduced[stray])
        return result


@method(
    equations={
        "sum": r"u_k \leftarrow \sum_{r \ni k} u^{(r)}_k \ \text{on every rank } r \text{ that names } k",
        "owned": r"Q_j = \sum_{\text{ranks}} \big(T^\top u^{(r)}\big)_j, \qquad j \text{ owned here}",
    },
    assumptions=(
        "a node's values meet on its `node_ranks` rank (hanging nodes too), are added there and sent back",
        "the requests are exchanged once, when the sum is built; a call is one Alltoallv each way",
    ),
)
class RankSum:
    """Values on the entities ``support`` of a space on every rank, summed over the ranks.

    Built once per mesh by the ``node_sum`` of `CompositeNodes` or `DistributedNodes`,
    `CompositeEdges.edge_sum` or `CompositeFaces.face_sum` (collective). Each rank names the entities it
    holds values on (any, hanging ones included: those of its own leaf cells, a
    halo around them). A call ``rank_sum(values)`` adds every rank's
    ``values`` of an entity on the entity's owner rank and hands the sum back
    to every rank that named it, in the order of its ``support``: a deposit of
    each rank's own markers, completed where the cells of several ranks meet.
    `to_owned` instead gives the hanging entities' values to those they hang
    from (``T^T``) and returns the sum on this rank's ``owned`` entities, as
    `OwnedDeposit` does for points on the nodes. Collective.

    Attributes:
        support: The entity numbers, as given (int64).
    """

    def __init__(self, space: Any, support: Any) -> None:
        """Exchange the requests of the ranks with the entities' owners."""
        parts = view(space)
        self._parts = parts
        self.support = _wanted(parts, support, once=True)
        # added on the owners, then sent back
        self._gather = _to_owners(parts, self.support, held=True)
        self._scatter = HostExchange(
            *_owner_rows(parts, self.support, held=True), self.support.size, parts.comm
        )
        # the hanging nodes' share to their parents, then summed on the owners
        reduced, rows = parts.rows(self.support)
        self._transposed = sparse.csr_matrix(rows.T)
        self._to_owned = _to_owners(parts, reduced)

    def _values(self, values: Any) -> np.ndarray:
        values = np.ascontiguousarray(xp.to_numpy(values), dtype=float).reshape(-1)
        if values.size != self.support.size:
            raise ValueError(
                f"expected the values of the {self.support.size} support "
                f"{self._parts.kind}s, "
                f"got {values.size}"
            )
        return values

    def to_owned(self, values: Any) -> np.ndarray:
        """The sum over the ranks of ``T^T values`` on this rank's owned nodes."""
        summed = self._to_owned(self._transposed @ self._values(values))
        return self._parts.unpack(summed)

    def __call__(self, values: Any) -> np.ndarray:
        """The sum over the ranks of every support node's ``values``, on ``support``."""
        return self._scatter(self._gather(self._values(values)))
