r"""Node values between the ranks that own them and the ranks that need them.

In a distributed solve (`NodalPoisson` with a distributed backend) every rank
holds the rows of the nodes it owns, ``CompositeNodes.owned``: the nodes that
do not hang, whose `CompositeNodes.node_ranks` is the rank. Two transports
work on values of those nodes without gathering a vector of all nodes on any
rank:

- `NodeFetch`: the values at any nodes a rank names, from their owners. A
  hanging node is the interpolant of the nodes it hangs from (the rows of the
  interpolation ``T``), so a fetch reproduces the composite potential
  exactly, also next to a coarse–fine edge.
- `OwnedDeposit`: the transpose. Each rank deposits its own point charges on
  the nodes, hands the charge of the hanging nodes to the nodes they hang
  from (``T^T``) and sends what it put on every node to the node's owner,
  where the ranks' parts are added: the charge of all ranks on the owned
  nodes, which is what the owner's rows of the solve need.
- `NodeSum`: values a rank has on any nodes it names, hanging ones included
  (the deposits of its own markers or currents on the nodes of its cells),
  summed over every rank that names the node and handed back to each of them;
  or, with the hanging nodes' share given to their parents (``T^T``), summed
  on the owners of `CompositeNodes.owned`.

All are mpiarray `IndexPlan` objects built once per mesh. The requests of the
ranks are exchanged once when a plan is built; afterwards every call is one
``Alltoallv`` of the entries that cross ranks. The hierarchy's boxes and
`CompositeNodes` stay on every rank (the numbering is replicated).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np
import scipy.sparse as sparse
from methodcard import method
from mpiarray import IndexPlan

if TYPE_CHECKING:
    from patchwork.spaces.nodes import CompositeNodes


def _owner_rows(
    nodes: CompositeNodes,
    needed: np.ndarray,
    index: np.ndarray | None = None,
) -> tuple[np.ndarray, ...]:
    """The rows of a plan that moves the values of ``needed`` from their owners here.

    ``needed`` are node numbers this rank wants, one target entry each in that
    order; their owner is `CompositeNodes.node_ranks`. Returns the six columns
    of the `IndexPlan` rows this rank takes part in (as receiver and as
    sender), the owner's source being the node's place in ``index`` (its
    ``owned``, `CompositeNodes.owned_index`, by default: non-hanging nodes
    only). Collective: the ranks tell the owners what they need.
    """
    comm = nodes.hierarchy.comm
    rank, size = comm.Get_rank(), comm.Get_size()
    owner = nodes.node_ranks[needed]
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
        index = nodes.owned_index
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


def _wanted(nodes: CompositeNodes, wanted: Any) -> np.ndarray:
    """``wanted`` as int64 node numbers; an IndexError for a number out of range."""
    wanted = np.asarray(xp.to_numpy(wanted)).astype(np.int64, copy=False).reshape(-1)
    bad = (wanted < 0) | (wanted >= nodes.num_nodes)
    if bad.any():
        raise IndexError(
            f"node {int(wanted[bad][0])} is not one of the {nodes.num_nodes} nodes"
        )
    return wanted


@method(
    equations={
        "fetch": r"u_w = \sum_j T_{wj}\, u_j, \qquad u_j \text{ from the owner of } j \ (j \text{ not hanging})",
    },
    assumptions=(
        "the values are given on every rank's `owned` nodes (free and fixed)",
        "the requests are exchanged once, when the fetch is built; a call is one Alltoallv",
    ),
)
class NodeFetch:
    """The values at the nodes ``wanted`` from the ranks that own them.

    Built once per mesh by `CompositeNodes.fetch` (collective). A call
    ``fetch(values)`` takes this rank's values on ``CompositeNodes.owned`` (the
    potential of `NodalPoisson.solve_owned`) and returns the values at
    ``wanted``, in its order: a node that does not hang from its owner, a
    hanging node interpolated from the nodes it hangs from with the rows of
    the interpolation ``T``. Collective.

    Attributes:
        wanted: The node numbers, as given.
        needed: The nodes that do not hang whose values are fetched.
    """

    def __init__(self, nodes: CompositeNodes, wanted: Any) -> None:
        """Find the nodes the values depend on and exchange the requests."""
        self.wanted = _wanted(nodes, wanted)
        rows = sparse.csr_matrix(nodes.reduction[self.wanted])
        self.needed = np.unique(rows.indices).astype(np.int64)
        self._map = sparse.csr_matrix(rows[:, self.needed])
        self._owned = nodes.owned.size
        self._plan = IndexPlan(
            *_owner_rows(nodes, self.needed), mode="set", comm=nodes.hierarchy.comm
        )

    def __call__(self, values: Any) -> np.ndarray:
        """The values at ``wanted`` from this rank's ``values`` on its owned nodes."""
        values = np.ascontiguousarray(xp.to_numpy(values), dtype=float).reshape(-1)
        if values.size != self._owned:
            raise ValueError(
                f"expected the values of the {self._owned} owned nodes, "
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
            _owner_rows(self._nodes, support)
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


def _holders(nodes: CompositeNodes) -> tuple[np.ndarray, np.ndarray]:
    """The nodes whose `node_ranks` is this rank (hanging ones included), and every node's place among its owner's."""
    owner = nodes.node_ranks
    order = np.argsort(owner, kind="stable")
    starts = np.searchsorted(owner[order], owner[order])
    index = np.empty(nodes.num_nodes, dtype=np.int64)
    index[order] = np.arange(nodes.num_nodes) - starts
    rank = nodes.hierarchy.comm.Get_rank()
    return np.nonzero(owner == rank)[0], index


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
class NodeSum:
    """Values on the nodes ``support`` of every rank, summed over the ranks.

    Built once per mesh by `CompositeNodes.node_sum` (collective). Each rank
    names the nodes it holds values on (any nodes, hanging ones included: those
    of its own leaf cells, a halo around them). A call ``node_sum(values)``
    adds every rank's ``values`` of a node on the node's `node_ranks` rank and
    hands the sum back to every rank that named the node, in the order of its
    ``support``: a deposit of each rank's own markers on the nodes, completed
    where the cells of several ranks meet. `to_owned` instead gives the
    hanging nodes' values to the nodes they hang from (``T^T``) and returns the
    sum on this rank's `CompositeNodes.owned`, as `OwnedDeposit` does for
    points. Collective.

    Attributes:
        support: The node numbers, as given (int64).
    """

    def __init__(self, nodes: CompositeNodes, support: Any) -> None:
        """Exchange the requests of the ranks with the nodes' owners."""
        self.support = _wanted(nodes, support)
        if np.unique(self.support).size != self.support.size:
            raise ValueError("the support of a node sum names a node twice")
        comm = nodes.hierarchy.comm
        self._comm = comm
        held, index = _holders(nodes)
        self._held = held.size
        columns = _owner_rows(nodes, self.support, index=index)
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
        rows = sparse.csr_matrix(nodes.reduction[self.support])
        self._reduced = np.unique(rows.indices).astype(np.int64)
        self._transposed = sparse.csr_matrix(rows[:, self._reduced].T)
        self._owned = nodes.owned.size
        source_rank, source_array, source_index, target_rank, target_array, place = (
            _owner_rows(nodes, self._reduced)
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
                f"expected the values of the {self.support.size} support nodes, "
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
