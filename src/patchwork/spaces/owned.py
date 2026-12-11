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

All are mpiarray `IndexPlan` objects built once per mesh. The requests of the
ranks are exchanged once when a plan is built; afterwards every call is one
``Alltoallv`` of the entries that cross ranks. The hierarchy's boxes and the
spaces stay on every rank (the numbering is replicated).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np
import scipy.sparse as sparse
from methodcard import method
from mpiarray import IndexPlan

if TYPE_CHECKING:
    from patchwork.spaces.nodes import CompositeNodes


@dataclass(frozen=True)
class _View:
    """What the transports need of a space: its entities, owners and constraints."""

    kind: str
    count: int
    ranks: np.ndarray
    hanging: np.ndarray
    reduction: sparse.csr_matrix
    comm: Any
    space: Any


def view(space: Any) -> _View:
    """The `_View` of a `CompositeNodes`, `CompositeEdges` or `CompositeFaces`."""
    from patchwork.spaces.edges import CompositeEdges
    from patchwork.spaces.faces import CompositeFaces
    from patchwork.spaces.nodes import CompositeNodes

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
            "expected a CompositeNodes, CompositeEdges or CompositeFaces, "
            f"got {type(space).__name__}"
        )
    return _View(kind, count, ranks, space.hanging, space.reduction, comm, space)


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
    parts: _View,
    needed: np.ndarray,
    index: np.ndarray | None = None,
) -> tuple[np.ndarray, ...]:
    """The rows of a plan that moves the values of ``needed`` from their owners here.

    ``needed`` are entity numbers this rank wants, one target entry each in
    that order; their owner is the space's owner rank. Returns the six columns
    of the `IndexPlan` rows this rank takes part in (as receiver and as
    sender), the owner's source being the entity's place in ``index`` (its
    ``owned``, `owned_index`, by default: entities that do not hang only).
    Collective: the ranks tell the owners what they need.
    """
    comm = parts.comm
    rank, size = comm.Get_rank(), comm.Get_size()
    owner = parts.ranks[needed]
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
    if index is None:
        index = owned_index(parts.space)
    # as receiver from every other owner, in the order of the request; the rows
    # within the rank are listed once, as a sender's
    receive = list(enumerate(requests))
    send = list(enumerate(asked))
    columns: list[list[np.ndarray]] = [[] for _ in range(6)]
    for other, part in receive:
        if other == rank:
            continue
        count = part.shape[1]
        for column, values in zip(
            columns,
            (
                np.full(count, other),
                np.zeros(count),
                index[part[0]],
                np.full(count, rank),
                np.zeros(count),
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
                np.zeros(count),
                index[part[0]],
                np.full(count, other),
                np.zeros(count),
                part[1],
            ),
            strict=True,
        ):
            column.append(values)
    return tuple(
        np.concatenate(column).astype(np.int64)
        if column
        else np.zeros(0, dtype=np.int64)
        for column in columns
    )


def _wanted(parts: _View, wanted: Any) -> np.ndarray:
    """``wanted`` as int64 entity numbers; an IndexError for a number out of range."""
    wanted = np.asarray(xp.to_numpy(wanted)).astype(np.int64, copy=False).reshape(-1)
    bad = (wanted < 0) | (wanted >= parts.count)
    if bad.any():
        raise IndexError(
            f"{parts.kind} {int(wanted[bad][0])} is not one of the "
            f"{parts.count} {parts.kind}s"
        )
    return wanted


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

    Built once per mesh by the ``fetch`` of `CompositeNodes`, `CompositeEdges`
    or `CompositeFaces` (collective). A call ``fetch(values)`` takes this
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
        self._kind = parts.kind
        self.wanted = _wanted(parts, wanted)
        rows = sparse.csr_matrix(parts.reduction[self.wanted])
        self.needed = np.unique(rows.indices).astype(np.int64)
        self._map = sparse.csr_matrix(rows[:, self.needed])
        self._owned = owned(space).size
        self._plan = IndexPlan(
            *_owner_rows(parts, self.needed), mode="set", comm=parts.comm
        )

    def __call__(self, values: Any) -> np.ndarray:
        """The values at ``wanted`` from this rank's ``values`` on its owned entities."""
        values = np.ascontiguousarray(xp.to_numpy(values), dtype=float).reshape(-1)
        if values.size != self._owned:
            raise ValueError(
                f"expected the values of the {self._owned} owned {self._kind}s, "
                f"got {values.size}"
            )
        needed = np.empty(self.needed.size)
        self._plan.execute([values], [needed])
        return self._map @ needed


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

    def _sum_plan(self, support: np.ndarray) -> IndexPlan:
        """The plan that adds this rank's charge on ``support`` to the owners."""
        source_rank, source_array, source_index, target_rank, target_array, place = (
            _owner_rows(view(self._nodes), support)
        )
        # the fetch reversed: from here to the owner, added there
        return IndexPlan(
            target_rank,
            target_array,
            place,
            source_rank,
            source_array,
            source_index,
            mode="add",
            comm=self._comm,
        )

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
        result = np.zeros(nodes.owned.size)
        self._plan.execute([np.ascontiguousarray(reduced[self.support])], [result])
        stray = np.nonzero(self._outside & (reduced != 0.0))[0]
        # points off this rank's cells (not migrated yet): a plan for this call
        if self._comm.allreduce(int(stray.size)) > 0:
            extra = self._sum_plan(stray)
            extra.execute([np.ascontiguousarray(reduced[stray])], [result])
        return result


def _holders(parts: _View) -> tuple[np.ndarray, np.ndarray]:
    """The entities whose owner is this rank (hanging ones included), and every entity's place among its owner's."""
    owner = parts.ranks
    order = np.argsort(owner, kind="stable")
    starts = np.searchsorted(owner[order], owner[order])
    index = np.empty(parts.count, dtype=np.int64)
    index[order] = np.arange(parts.count) - starts
    return np.nonzero(owner == parts.comm.Get_rank())[0], index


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

    Built once per mesh by `CompositeNodes.node_sum`, `CompositeEdges.edge_sum`
    or `CompositeFaces.face_sum` (collective). Each rank names the entities it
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
        self._kind = parts.kind
        self.support = _wanted(parts, support)
        if np.unique(self.support).size != self.support.size:
            raise ValueError(f"the support of a sum names a {parts.kind} twice")
        comm = parts.comm
        self._comm = comm
        held, index = _holders(parts)
        self._held = held.size
        columns = _owner_rows(parts, self.support, index=index)
        # gathered on the owners (added), then sent back (set)
        source_rank, source_array, source_index, target_rank, target_array, place = (
            columns
        )
        self._gather = IndexPlan(
            target_rank,
            target_array,
            place,
            source_rank,
            source_array,
            source_index,
            mode="add",
            comm=comm,
        )
        self._scatter = IndexPlan(*columns, mode="set", comm=comm)
        # the hanging nodes' share to their parents, then summed on the owners
        rows = sparse.csr_matrix(parts.reduction[self.support])
        self._reduced = np.unique(rows.indices).astype(np.int64)
        self._transposed = sparse.csr_matrix(rows[:, self._reduced].T)
        self._owned = owned(space).size
        source_rank, source_array, source_index, target_rank, target_array, place = (
            _owner_rows(parts, self._reduced)
        )
        self._to_owned = IndexPlan(
            target_rank,
            target_array,
            place,
            source_rank,
            source_array,
            source_index,
            mode="add",
            comm=comm,
        )

    def _values(self, values: Any) -> np.ndarray:
        values = np.ascontiguousarray(xp.to_numpy(values), dtype=float).reshape(-1)
        if values.size != self.support.size:
            raise ValueError(
                f"expected the values of the {self.support.size} support "
                f"{self._kind}s, "
                f"got {values.size}"
            )
        return values

    def to_owned(self, values: Any) -> np.ndarray:
        """The sum over the ranks of ``T^T values`` on this rank's owned nodes."""
        reduced = self._transposed @ self._values(values)
        result = np.zeros(self._owned)
        self._to_owned.execute([np.ascontiguousarray(reduced)], [result])
        return result

    def __call__(self, values: Any) -> np.ndarray:
        """The sum over the ranks of every support node's ``values``, on ``support``."""
        values = self._values(values)
        held = np.zeros(self._held)
        self._gather.execute([values], [held])
        summed = np.empty(self.support.size)
        self._scatter.execute([held], [summed])
        return summed
