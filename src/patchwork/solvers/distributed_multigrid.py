r"""The geometric multigrid with its rows split over the ranks (`DistributedMultigridBackend`).

The levels, interpolations and Galerkin operators are those of
`patchwork.solvers.multigrid.CompositeMultigrid`; here every rank holds and smooths only
its part of the levels with many unknowns:

- The unknowns are split by recursive bisection along the axes (`Bisection`) into compact
  blocks of nearly equal numbers of unknowns, whatever ranks the patches are on: the nodes
  inside electrodes, which are no unknowns, do not unbalance the ranks. The same planes cut
  every coarse level, so a coarse unknown is on the rank of the fine ones around it.
- The default smoother is Chebyshev iteration with Jacobi preconditioning (kernel
  ``csr_smooth``, on the threads of the rank). Its V-cycle runs in single precision, matrices
  and vectors, on a right-hand side scaled by a power of two: it is only a preconditioner,
  while the outer Krylov residual and its operator stay in double precision. One ghost exchange per Chebyshev step replaces the exchanges
  after every colour.
  ``smoother="gauss-seidel"`` selects the multicolour Gauss--Seidel of the whole
  system instead: the ranks exchange their ghosts after every colour, and the
  V-cycle does what `CompositeMultigrid`'s does to round-off.
- From the first level of at most ``gathered_unknowns`` unknowns on, the levels are on every
  rank: its right-hand side is gathered and the compiled V-cycle of the levels below runs
  on each rank (`VCycle`). Small levels cost more to exchange than to compute.

Conjugate gradients, or GMRES for a non-symmetric operator (embedded bodies), run on each
rank's part of the vectors, with one ``Allreduce`` for the dot products. The default
starting guess is a nested iteration (FMG): the right-hand side is restricted through
the split levels, solved on the gathered levels, and prolongated back with a smooth on
each level (`initial_guess="fmg"`); ``"zero"`` starts from zero. With ``warm_start=k`` the
last ``k`` solutions are projected on the right-hand side first, and this is the start for
what is left.

A new reaction (`DistributedMultigrid.update_reaction`) changes the two finest operators
through precomputed linear maps of each rank's rows, without communication.

No rank builds the node space of a level. The bisection cuts the lattice into boxes, and
every rank finds the unknowns in its own box, what they interpolate from and who holds it
from the patches' boxes alone (`patchwork.spaces.leaf_lattice.LeafLattice`). Only the gathered
levels, of at most ``gathered_unknowns`` unknowns, are on every rank.
"""

from __future__ import annotations

import itertools
import os
from copy import copy
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np
import scipy.sparse as sparse
import scope_profiler as sp
from maybempi import MPI
from methodcard import method

from patchwork._profiling import PROFILE_TAGS
from patchwork.kernels.cg_direction import kernel as cg_direction
from patchwork.kernels.cg_dot import kernel as cg_dot
from patchwork.kernels.cg_update import kernel as cg_update
from patchwork.kernels.csr_apply import kernel as csr_apply
from patchwork.kernels.csr_relax import kernel as csr_relax
from patchwork.kernels.csr_smooth import kernel as csr_smooth
from patchwork.solvers.backends import (
    BACKENDS,
    Backend,
    LinearSystem,
    one_blas_thread,
)
from patchwork.solvers.multigrid import (
    ORPHAN_DIAGONAL,
    ROUND_OFF_WEIGHT,
    SMOOTHERS,
    CompositeMultigrid,
    MultigridBackend,
    VCycle,
    _galerkin_of_diagonal,
    _linear_1d,
    _usable,
    coarser_hierarchies,
)
from patchwork.solvers.reuse import copy_cycle
from patchwork.solvers.warm_start import SolutionHistory
from patchwork.spaces.boundaries import Dirichlet, faces_of
from patchwork.spaces.distributed_nodes import DistributedNodes
from patchwork.spaces.leaf_lattice import (
    LeafLattice,
    lattice_points,
    sorted_unique,
    unique_places,
)
from patchwork.spaces.mass import index_type

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

#: The coarsest level: its dense inverse is built on every rank at every update.
COARSEST_UNKNOWNS = 200

#: The first level with at most this many unknowns is gathered on every rank.
GATHERED_UNKNOWNS = 5000

#: The Chebyshev cycle runs in single precision if every diagonal entry of the finest operator
#: is in this range...
SINGLE_DIAGONALS = (1e-20, 1e20)

#: ... and the sum of all its entries at least this share of the sum of its diagonal. Below it
#: the operator is nearly singular (no Dirichlet face, a tiny reaction): the constant part of the
#: solution hangs on the mean of the residual, which single precision rounds away. Iterations
#: were lost from 2e-12 on (2D and 3D, five sources); a singular operator loses none.
SINGLE_SUM = 1e-10

#: The iterations after which GMRES starts again.
RESTART = 50

#: The rows of a rank from which a kernel takes the scalar products.
KERNEL_ROWS = 4096

#: Power iterations for the largest eigenvalue of the Jacobi-preconditioned operator.
POWER_ITERATIONS = 20

#: The tag of the ghost messages.
TAG = 7301


def threads_per_rank(comm: Any) -> int:
    """The OpenMP threads of a rank: ``OMP_NUM_THREADS``, else its share of its node's cores.

    Every core is divided among the ranks of the node that may run on it, so ranks that
    are not bound to cores of their own do not each start a thread on every core.
    Collective.
    """
    affinity = getattr(os, "sched_getaffinity", None)
    cores = sorted(affinity(0)) if affinity else list(range(os.cpu_count() or 1))
    share = float(len(cores))
    if comm.Get_size() > 1:
        node = comm.Split_type(MPI.COMM_TYPE_SHARED)
        ranks_on = np.bincount(np.concatenate(node.allgather(cores)).astype(np.int64))
        node.Free()
        share = float(np.sum(1.0 / ranks_on[cores]))
    value = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    if value.isdigit() and int(value) > 0:
        return int(value)
    return max(1, int(share + 1e-9))


class Bisection:
    """Points of an integer lattice split into ``parts`` of nearly equal size by planes.

    The points are cut across the axis along which they fill the most lattice planes,
    in proportion to the parts on each side, and each side is cut again. `owner` gives the
    part of any point, also of points that were not among those split, and `box` the
    lattice box of a part. With a communicator every rank gives its own points and all
    get the parts of the whole set (collective).

    Examples:
        >>> points = np.stack(np.meshgrid(np.arange(4), np.arange(2)), -1).reshape(-1, 2)
        >>> Bisection(points, 4).owner(np.array([[0, 0], [1, 1], [2, 0], [3, 1]])).tolist()
        [0, 1, 2, 3]
    """

    def __init__(self, points: np.ndarray, parts: int, comm: Any = None) -> None:
        """Cut the ``points`` ``(n, ndim)``, of all ranks of ``comm``."""
        points = np.asarray(points, dtype=np.int64)
        ndim = points.shape[1]
        if comm is not None and comm.Get_size() == 1:
            comm = None
        largest = np.iinfo(np.int64).max
        # the lowest plane and minus the highest one of every axis
        ends = np.full((2, ndim), largest, dtype=np.int64)
        if len(points):
            ends[:] = points.min(axis=0), -points.max(axis=0)
        if comm is not None:
            comm.Allreduce(MPI.IN_PLACE, ends, op=MPI.MIN)
        if ends[0, 0] == largest:  # no points at all
            ends[:] = 0
        origin = ends[0]
        extents = -ends[1] - origin + 1
        #: Every cut: the axis, the last plane of the lower side, and the two sides, each
        #: another cut or, as ``-1 - part``, a part.
        self.cuts: list[list[int]] = []
        # the sets still to cut at this depth: the first part, the parts, who refers to it
        open_sets = [(0, int(parts), -1, 0)]
        member = np.zeros(len(points), dtype=np.int64)  # the set of every point, or -1
        self.root = -1
        while open_sets:
            uncut = [k for k, (_, count, _, _) in enumerate(open_sets) if count > 1]
            place = np.full(len(open_sets) + 1, -1, dtype=np.int64)
            place[uncut] = np.arange(len(uncut))
            member = place[member]
            chosen = member >= 0
            # the points in every plane of every set, one after the other along each axis
            planes = [
                np.bincount(
                    member[chosen] * extents[a] + points[chosen, a] - origin[a],
                    minlength=len(uncut) * int(extents[a]),
                )
                for a in range(ndim)
            ]
            if comm is not None and uncut:
                total = np.concatenate(planes)
                comm.Allreduce(MPI.IN_PLACE, total, op=MPI.SUM)
                planes = np.split(total, np.cumsum([p.size for p in planes])[:-1])
            planes = [
                p.reshape(len(uncut), n) for p, n in zip(planes, extents, strict=True)
            ]
            following = []
            cut_of = np.zeros((len(uncut), 2), dtype=np.int64)
            for k, (first, count, parent, side) in enumerate(open_sets):
                if count == 1:
                    node = -1 - first
                else:
                    node = len(self.cuts)
                    lower = count // 2
                    counts = [p[place[k]] for p in planes]
                    axis = int(np.argmax([np.count_nonzero(c) for c in counts]))
                    below = np.cumsum(counts[axis])
                    plane = 0
                    if below[-1]:
                        distance = np.abs(below - below[-1] * lower / count)
                        distance[below == 0] = np.inf
                        plane = int(origin[axis]) + int(np.argmin(distance))
                    self.cuts.append([axis, plane, 0, 0])
                    cut_of[place[k]] = axis, plane
                    following.append((first, lower, node, 2))
                    following.append((first + lower, count - lower, node, 3))
                if parent < 0:
                    self.root = node
                else:
                    self.cuts[parent][side] = node
            if uncut:
                axes, last = cut_of[member].T
                above = points[np.arange(len(points)), axes] > last
                member = np.where(chosen, 2 * member + above, -1)
            open_sets = following
        self._ndim = ndim

    def box(self, part: int, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The first and last planes of ``part`` in the lattice ``0 ... cells`` of the points."""
        low = np.zeros(self._ndim, dtype=np.int64)
        high = np.array(cells, dtype=np.int64)
        parents = {
            child: (number, side)
            for number, (_, _, *sides) in enumerate(self.cuts)
            for side, child in enumerate(sides)
        }
        node = -1 - part
        while node != self.root:
            node, side = parents[node]
            axis, plane = self.cuts[node][:2]
            if side:
                low[axis] = max(low[axis], plane + 1)
            else:
                high[axis] = min(high[axis], plane)
        return low, high

    def owner(self, points: np.ndarray) -> np.ndarray:
        """The part of every point ``(n, ndim)``."""
        points = np.asarray(points, dtype=np.int64)
        result = np.empty(len(points), dtype=np.int64)
        stack = [(self.root, np.arange(len(points)))]
        while stack:
            node, chosen = stack.pop()
            if node < 0:
                result[chosen] = -1 - node
                continue
            axis, plane, lower, upper = self.cuts[node]
            side = points[chosen, axis] <= plane
            stack.append((lower, chosen[side]))
            stack.append((upper, chosen[~side]))
        return result


def _offsets(comm: Any, count: int) -> np.ndarray:
    """Where the numbers of every rank begin if each has ``count``, and their sum. Collective."""
    counts = [count] if comm.Get_size() == 1 else comm.allgather(count)
    return np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)


class _Route:
    """Values sent to the ranks ``owner``, each to one, and answers brought back.

    `send` returns what the ranks sent here, rank by rank; `back` takes a value for each of
    those and returns the ones for the values this rank sent, in their order.
    """

    def __init__(self, comm: Any, owner: np.ndarray) -> None:
        """Tell every rank how many values it gets. Collective."""
        self._comm = comm
        self._alone = comm.Get_size() == 1
        if self._alone:
            return
        self._order = np.argsort(owner, kind="stable")
        counts = np.bincount(owner, minlength=comm.Get_size())
        received = np.empty_like(counts)
        comm.Alltoall(counts, received)
        self._sent, self._received = ((n, np.cumsum(n) - n) for n in (counts, received))

    def _exchange(self, values: np.ndarray, sent: Any, received: Any) -> np.ndarray:
        result = np.empty(int(received[0].sum()), dtype=values.dtype)
        self._comm.Alltoallv([values, sent], [result, received])
        return result

    def send(self, values: np.ndarray) -> np.ndarray:
        """The values that all ranks sent to this one. Collective."""
        if self._alone:
            return values
        return self._exchange(values[self._order], self._sent, self._received)

    def back(self, values: np.ndarray) -> np.ndarray:
        """The answers to the values sent. Collective."""
        if self._alone:
            return values
        result = np.empty(self._order.size, dtype=values.dtype)
        answers = np.ascontiguousarray(values)
        result[self._order] = self._exchange(answers, self._received, self._sent)
        return result


class _Numbering:
    """The unknowns of a level numbered rank by rank, in node order within each rank.

    A rank knows its own unknowns, the numbers ``low:high`` in the order of their lattice
    ``keys``, and that rank ``q`` holds the numbers ``offsets[q]:offsets[q + 1]``.
    """

    def __init__(self, comm: Any, keys: np.ndarray, lattice: np.ndarray) -> None:
        """Number the own ``keys`` (sorted) at the points ``lattice``. Collective."""
        self.comm = comm
        self.keys, self.lattice = keys, lattice
        self.offsets = _offsets(comm, keys.size)
        self.counts = np.diff(self.offsets)
        self.size = int(self.offsets[-1])
        self.low, self.high = (int(n) for n in self.offsets[comm.Get_rank() :][:2])

    def ranks_of(self, numbers: np.ndarray) -> np.ndarray:
        """The rank of every number."""
        return np.searchsorted(self.offsets, numbers, side="right") - 1

    def own_numbers(self, keys: np.ndarray) -> np.ndarray:
        """The numbers of the own unknowns with these keys."""
        place = np.searchsorted(self.keys, keys)
        if keys.size and (
            not self.keys.size
            or not np.array_equal(
                self.keys[np.minimum(place, self.keys.size - 1)], keys
            )
        ):
            raise RuntimeError("a rank does not hold the unknowns of its box")
        return self.low + place

    def numbers(self, keys: np.ndarray, owner: np.ndarray) -> np.ndarray:
        """The numbers of the unknowns with these keys, held by the ranks ``owner``. Collective."""
        route = _Route(self.comm, owner)
        return route.back(self.own_numbers(route.send(keys)))

    def whole(self) -> tuple[np.ndarray, np.ndarray]:
        """Every unknown's place in node order, and its lattice point in that order. Collective."""
        if self.comm.Get_size() == 1:
            return np.arange(self.size), self.lattice
        keys = np.concatenate(self.comm.allgather(self.keys))
        order = np.argsort(keys)
        place = np.empty(keys.size, dtype=np.int64)
        place[order] = np.arange(keys.size)
        return place, np.concatenate(self.comm.allgather(self.lattice))[order]


def _fetch(
    comm: Any, offsets: np.ndarray, values: np.ndarray, wanted: np.ndarray
) -> np.ndarray:
    """The entries ``wanted`` of a vector of which rank ``q`` holds ``offsets[q]:offsets[q + 1]``.

    ``values`` are this rank's. Collective.
    """
    route = _Route(comm, np.searchsorted(offsets, wanted, side="right") - 1)
    return route.back(values[route.send(wanted) - offsets[comm.Get_rank()]])


def _exchange_rows(
    comm: Any,
    matrix: sparse.csr_matrix,
    parts: Sequence[np.ndarray],
    ids: np.ndarray | None = None,
) -> tuple[np.ndarray, sparse.csr_matrix]:
    """Send the rows ``parts[q]`` of ``matrix`` to rank ``q``; the rows received, stacked.

    ``ids`` names the rows of ``matrix`` (by default their places), the result the
    received ones. Collective.
    """
    pieces = []
    for rows in parts:
        piece = matrix[rows]
        names = rows if ids is None else ids[rows]
        pieces.append((names, np.diff(piece.indptr), piece.indices, piece.data))
    if comm.Get_size() > 1:
        pieces = comm.alltoall(pieces)
    names, lengths, indices, data = (
        np.concatenate([piece[k] for piece in pieces]) for k in range(4)
    )
    pointers = np.concatenate([[0], np.cumsum(lengths)])
    shape = (names.size, int(np.shape(matrix)[1]))
    return names, sparse.csr_matrix((data, indices, pointers), shape=shape)


def _fetch_rows(
    comm: Any, matrix: sparse.csr_matrix, offsets: np.ndarray, wanted: np.ndarray
) -> sparse.csr_matrix:
    """The rows ``wanted`` (increasing) of a matrix split as in `_fetch`. Collective."""
    if comm.Get_size() == 1:
        if wanted.size == np.shape(matrix)[0]:
            return matrix
        return sparse.csr_matrix(matrix[wanted])
    cuts = np.searchsorted(wanted, offsets)
    asked = comm.alltoall([wanted[a:b] for a, b in itertools.pairwise(cuts)])
    low = offsets[comm.Get_rank()]
    # rank by rank, so in the order of the numbers
    return _exchange_rows(comm, matrix, [rows - low for rows in asked])[1]


def _rows_to_owners(
    comm: Any, ids: np.ndarray, matrix: sparse.csr_matrix, numbering: _Numbering
) -> sparse.csr_matrix:
    """This rank's rows of the sum of all ranks' ``matrix`` rows, named by number.

    Rows of one number, on one or several ranks, are added. Collective.
    """
    ranks = numbering.ranks_of(ids)
    parts = [np.flatnonzero(ranks == q) for q in range(comm.Get_size())]
    names, rows = _exchange_rows(comm, matrix, parts, ids)
    lines = np.repeat(names - numbering.low, np.diff(rows.indptr))
    own = sparse.csr_matrix(
        (rows.data, (lines, rows.indices)),
        shape=(numbering.high - numbering.low, int(np.shape(matrix)[1])),
    )
    own.sum_duplicates()
    return own


class _RowSum:
    """The ranks' rows of a matrix added on their owners, for matrices of one pattern.

    `_rows_to_owners` once, and then only the values travel (`values`).
    """

    def __init__(
        self, comm: Any, matrix: sparse.csr_matrix, numbering: _Numbering
    ) -> None:
        """Exchange the pattern of ``matrix`` (all rows, by number). Collective."""
        self._comm = comm
        self.indptr, self.indices = matrix.indptr, matrix.indices
        size = comm.Get_size()
        cuts = matrix.indptr[numbering.offsets]
        self._sent = (np.diff(cuts), cuts[:-1])
        parts = [
            np.arange(numbering.offsets[q], numbering.offsets[q + 1])
            for q in range(size)
        ]
        names, rows = _exchange_rows(comm, matrix, parts)
        counts = [int(cuts[-1])]
        if size > 1:
            counts = comm.alltoall([int(n) for n in np.diff(cuts)])
        self._received = (counts, np.cumsum([0, *counts[:-1]]))
        columns = int(np.shape(matrix)[1])
        lines = np.repeat(names - numbering.low, np.diff(rows.indptr))
        keys = lines.astype(np.int64) * columns + rows.indices
        found, places = np.unique(keys, return_inverse=True)
        #: The place of every received entry among the own ones.
        self._places = places.reshape(-1).astype(index_type(found.size))
        height = numbering.high - numbering.low
        lengths = np.bincount(found // columns, minlength=height)
        #: The pattern of the own rows of the sum.
        self.pattern = (
            (found % columns).astype(index_type(columns)),
            np.concatenate([[0], np.cumsum(lengths)]),
        )
        self.shape = (height, columns)

    def fits(self, matrix: sparse.csr_matrix) -> bool:
        """Whether ``matrix`` has the pattern exchanged."""
        return np.array_equal(self.indptr, matrix.indptr) and np.array_equal(
            self.indices, matrix.indices
        )

    def __call__(self, matrix: sparse.csr_matrix) -> sparse.csr_matrix:
        """The own rows of the sum of the ranks' ``matrix``. Collective."""
        values = np.ascontiguousarray(matrix.data, dtype=float)
        if self._comm.Get_size() > 1:
            received = np.empty(sum(self._received[0]))
            self._comm.Alltoallv([values, self._sent], [received, self._received])
            values = received
        size = self.pattern[0].size
        total = np.bincount(self._places, weights=values, minlength=size)
        return sparse.csr_matrix((total, *self.pattern), shape=self.shape)


def _requests(
    comm: Any, numbering: _Numbering, wanted: np.ndarray
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """What the ranks exchange so that this one gets the (sorted) numbers ``wanted``.

    Returns the places in ``wanted`` that come from each rank, and this rank's own
    unknowns (counted from its first) that go to each. Collective.
    """
    cuts = np.searchsorted(wanted, numbering.offsets)
    size = comm.Get_size()
    if size == 1:
        return {}, {}
    asked = comm.alltoall([wanted[cuts[q] : cuts[q + 1]] for q in range(size)])
    receives = {q: np.arange(cuts[q], cuts[q + 1]) for q in range(size)}
    sends = {q: numbers - numbering.low for q, numbers in enumerate(asked)}
    return (
        {q: places for q, places in receives.items() if places.size},
        {q: places for q, places in sends.items() if places.size},
    )


class _Halo:
    """The exchange of some ghosts of one vector, by persistent messages between neighbours.

    ``receives`` holds the places in ``vector`` of the ghosts from each rank, ``sends``
    those of the values that go to each. Calling it fills the ghosts. A cycle makes an
    exchange per colour, each of a few hundred values: a persistent message costs a third
    of an ``Alltoallv`` (`mpiarray.IndexPlan`), and nothing to ranks that share no ghosts.
    """

    def __init__(
        self,
        comm: Any,
        vector: np.ndarray,
        receives: Mapping[int, np.ndarray],
        sends: Mapping[int, np.ndarray],
    ) -> None:
        """Set up the messages; the ranks need not agree on anything here."""
        self._vector = vector
        self._requests: list[Any] = []
        self._copies: list[tuple[np.ndarray, np.ndarray]] = []
        for rank, places in receives.items():
            if places.size == 0:
                continue
            first = int(places[0])
            if np.array_equal(places, np.arange(first, first + places.size)):
                buffer = vector[first : first + places.size]
            else:
                buffer = np.empty(places.size, dtype=vector.dtype)
                self._copies.append((places, buffer))
            self._requests.append(comm.Recv_init(buffer, rank, TAG))
        parts = [(rank, places) for rank, places in sends.items() if places.size]
        self._sources = np.concatenate(
            [np.zeros(0, dtype=np.int64), *(places for _, places in parts)]
        )
        self._outgoing = np.empty(self._sources.size, dtype=vector.dtype)
        start = 0
        for rank, places in parts:
            buffer = self._outgoing[start : start + places.size]
            self._requests.append(comm.Send_init(buffer, rank, TAG))
            start += places.size

    def __del__(self) -> None:
        """Free the messages."""
        self.free()

    def free(self) -> None:
        """Free the messages (MPI does not when the requests are collected)."""
        if self._requests and not MPI.Is_finalized():
            for request in self._requests:
                request.Free()
        self._requests = []

    def __call__(self) -> None:
        """Exchange the ghosts."""
        if not self._requests:
            return
        np.take(self._vector, self._sources, out=self._outgoing, mode="clip")
        MPI.Prequest.Startall(self._requests)
        MPI.Request.Waitall(self._requests)
        for places, buffer in self._copies:
            self._vector[places] = buffer


class _Rows:
    """A CSR matrix's rows in a new order and with new column numbers, for the kernels.

    A new matrix of the same pattern needs only its values (`update`). The indices take
    four bytes where they fit.
    """

    def __init__(
        self, matrix: sparse.csr_matrix, rows: np.ndarray, columns: np.ndarray
    ) -> None:
        """Take ``matrix[rows]`` with the column of every stored entry in ``columns``."""
        rows = np.asarray(rows, dtype=np.int64)
        indptr = np.asarray(matrix.indptr, dtype=np.int64)
        index = index_type(max(int(indptr[-1]), int(np.max(columns, initial=0)) + 1))
        #: The place in ``matrix`` of every value; None if the rows stay as they are, and
        #: the values are then those of the matrix, not a copy.
        self._source: np.ndarray | None = None
        if np.array_equal(rows, np.arange(indptr.size - 1)):
            self.pointers = indptr.astype(index)
            self.columns = np.asarray(columns, dtype=index)
            self.update(matrix)
            return
        counts = np.diff(indptr)[rows]
        pointers = np.empty(rows.size + 1, dtype=np.int64)
        pointers[0] = 0
        np.cumsum(counts, out=pointers[1:])
        offsets = np.arange(pointers[-1], dtype=np.int64) - np.repeat(
            pointers[:-1], counts
        )
        self._source = np.repeat(indptr[rows], counts) + offsets
        self.pointers = pointers.astype(index)
        self.columns = np.asarray(columns, dtype=index)[self._source]
        self.update(matrix)

    def update(self, matrix: sparse.csr_matrix) -> None:
        """Take the values of ``matrix``."""
        values = matrix.data if self._source is None else matrix.data[self._source]
        self.values = np.asarray(values, dtype=float)

    def narrowed(self) -> _Rows:
        """The same rows with single-precision values, for the cycle that only preconditions."""
        new = copy(self)
        new.values = self.values.astype(np.float32)
        return new

    def apply(
        self, x: np.ndarray, out: np.ndarray, keep: float, scale: float, threads: int
    ) -> None:
        """Set ``out`` to ``keep * out + scale * A x``; ``keep = 0`` does not read it."""
        if not self.values.size:  # no unknowns here: the kernel takes no empty arrays
            out[:] = 0.0 if keep == 0.0 else keep * out
            return
        csr_apply(
            self.pointers,
            self.columns,
            self.values,
            keep,
            scale,
            _usable(threads),
            x,
            out,
        )


def _colours(
    comm: Any,
    numbering: _Numbering,
    matrix: sparse.csr_matrix,
) -> np.ndarray:
    """The colour of every own row, as `_colour_groups` gives them for the whole matrix.

    The parities of the lattice points, or independent sets found with exchanges of the
    ghosts. Collective.
    """
    low, high = numbering.low, numbering.high
    rows = low + np.repeat(np.arange(high - low), np.diff(matrix.indptr))
    couples = (matrix.data != 0.0) & (matrix.indices != rows)
    rows, columns = rows[couples], matrix.indices[couples]
    lattice = numbering.lattice % 2
    weights = 2 ** np.arange(lattice.shape[1])
    near, place = unique_places(columns)
    for colour in (lattice.sum(axis=1) % 2, lattice @ weights):
        theirs = _fetch(comm, numbering.offsets, colour, near)[place]
        if not comm.allreduce(bool(np.any(colour[rows - low] == theirs)), op=MPI.LOR):
            return colour
    # Jones and Plassmann's method on the graph of matrix + matrix^T, each rank its rows
    shape = (high - low, numbering.size)
    ones = np.ones(rows.size)
    mine = sparse.csr_matrix((ones, (rows - low, columns)), shape=shape)
    others = sparse.csr_matrix((ones, (columns, rows)), shape=(numbering.size,) * 2)
    lines = np.flatnonzero(np.diff(others.indptr))
    graph = sparse.csr_matrix(
        mine + _rows_to_owners(comm, lines, others[lines], numbering)
    )
    outside = (graph.indices < low) | (graph.indices >= high)
    ghosts = np.unique(graph.indices[outside])
    local = np.where(
        outside,
        high - low + np.searchsorted(ghosts, graph.indices),
        graph.indices - low,
    )
    receives, sends = _requests(comm, numbering, ghosts)
    vector = np.zeros(high - low + ghosts.size)
    halo = _Halo(comm, vector, {q: high - low + p for q, p in receives.items()}, sends)
    size = high - low
    nonempty = np.diff(graph.indptr) > 0
    starts = graph.indptr[:-1][nonempty]

    def over_neighbours(values: np.ndarray, reduce: np.ufunc) -> np.ndarray:
        vector[:size] = values
        halo()
        result = np.zeros(size)
        if local.size:
            result[nonempty] = reduce.reduceat(vector[local], starts)
        return result

    # the serial colouring's numbers, one per unknown in node order
    random = 1.0 + np.random.default_rng(0).random(numbering.size)
    random = random[numbering.whole()[0][low:high]]
    colours = np.full(size, -1, dtype=np.int64)
    colour = 0
    while comm.allreduce(bool((colours < 0).any()), op=MPI.LOR):
        candidate = colours < 0
        while comm.allreduce(bool(candidate.any()), op=MPI.LOR):
            active = np.where(candidate, random, 0.0)
            chosen = candidate & (active > over_neighbours(active, np.maximum))
            colours[chosen] = colour
            touched = over_neighbours(chosen.astype(float), np.add) > 0
            candidate &= ~chosen & ~touched
        colour += 1
    return colours


class _Level:
    """This rank's part of a level: its rows, colours, ghosts and vectors.

    The own unknowns are numbered colour by colour, the ghosts after them, colour by colour
    and rank by rank, so the ghosts of a colour from one rank arrive in place. ``x`` and
    ``residual`` hold the own values and the ghosts, ``b`` the own values, in the precision
    ``kind`` of the cycle. ``vector`` is a double one with its ghosts, for
    the products with the operator outside the cycle (the finest level only).
    """

    def _estimate(self, comm: Any) -> None:
        """The Chebyshev interval from the largest eigenvalue (power iteration).

        A rank with no unknowns takes part in every ``allreduce`` and every exchange
        (it may have ghosts), so the ranks stay in step and use the same interval.
        """
        vector = np.random.default_rng(1).standard_normal(self.size)
        largest = 1.0
        for _ in range(POWER_ITERATIONS):
            norm = float(np.sqrt(comm.allreduce(float(vector @ vector))))
            if norm == 0.0:
                break
            vector /= norm
            self.x[: self.size] = vector
            self.fill_x()
            out = self.b  # free outside a cycle
            self.cycled.apply(self.x, out, 0.0, 1.0, self.threads)
            vector = self.inverse_diagonal * out
            largest = float(np.sqrt(comm.allreduce(float(vector @ vector))))
        self.lower, self.upper = 0.1 * largest, 1.1 * largest

    def _take_smoother(self, comm: Any, matrix: sparse.csr_matrix) -> None:
        """The Chebyshev smoother's diagonal, interval and operator for ``matrix``. Collective."""
        rows = np.repeat(np.arange(self.size), np.diff(matrix.indptr))
        diagonal = np.zeros(self.size)
        local = matrix.indices == self.low + rows
        diagonal[rows[local]] = matrix.data[local]
        self.inverse_diagonal = 1.0 / diagonal
        # single precision reads two thirds of the memory of the double operator
        self.cycled = self.matrix if self.kind == np.float64 else self.matrix.narrowed()
        self._inverse = self.inverse_diagonal.astype(self.kind)
        self._estimate(comm)

    def __init__(
        self,
        comm: Any,
        numbering: _Numbering,
        matrix: sparse.csr_matrix,
        colours: np.ndarray | None,
        used: Sequence[np.ndarray],
        threads: int,
        smoother: str = "chebyshev",
        kind: type = np.float64,
        finest: bool = False,
    ) -> None:
        """Number the unknowns and set up the exchanges.

        ``used`` holds the numbers that other matrices (the restriction, the finer
        level's interpolation) read on this rank. Collective.
        """
        low, high = numbering.low, numbering.high
        self.low, self.size = low, high - low
        self.threads = threads
        self.smoother = smoother
        numbers = unique_places(np.concatenate([matrix.indices, *used]))[0]
        self.ghosts = numbers[(numbers < low) | (numbers >= high)]
        receives, sends = _requests(comm, numbering, self.ghosts)
        theirs = np.zeros(self.ghosts.size, dtype=np.int64)
        count = 0
        if smoother == "gauss-seidel":
            assert colours is not None
            count = int(comm.allreduce(int(colours.max(initial=-1)), op=MPI.MAX)) + 1
            if comm.Get_size() > 1:
                nothing = np.zeros(0, dtype=np.int64)
                answers = comm.alltoall(
                    [colours[sends.get(q, nothing)] for q in range(comm.Get_size())]
                )
                for q, places in receives.items():
                    theirs[places] = answers[q]
            #: The own unknowns (counted from the rank's first) in the order of the vectors.
            self.order = np.argsort(colours, kind="stable")
            self._own = np.empty(self.size, dtype=np.int64)
            self._own[self.order] = np.arange(self.size)
            by_colour = np.lexsort((self.ghosts, theirs))
            self._slots = np.empty(self.ghosts.size, dtype=np.int64)
            self._slots[by_colour] = self.size + np.arange(self.ghosts.size)
            self.bounds = np.concatenate(
                [[0], np.cumsum(np.bincount(colours, minlength=count))]
            ).tolist()
        else:
            self.order = np.arange(self.size, dtype=np.int64)
            self._own = np.arange(self.size, dtype=np.int64)
            self._slots = self.size + np.arange(self.ghosts.size, dtype=np.int64)
            self.bounds = []
        self.kind = kind
        self.x = np.zeros(self.size + self.ghosts.size, dtype=kind)
        self.residual = np.zeros_like(self.x)
        self.b = np.zeros(self.size, dtype=kind)
        everything = (
            {q: self._slots[p] for q, p in receives.items()},
            {q: self._own[p] for q, p in sends.items()},
        )
        self.halos = []
        if smoother == "gauss-seidel":
            assert colours is not None
            self.halos = [
                _Halo(
                    comm,
                    self.x,
                    {q: self._slots[p[theirs[p] == c]] for q, p in receives.items()},
                    {q: self._own[p[colours[p] == c]] for q, p in sends.items()},
                )
                for c in range(count)
            ]
        self.fill_x = _Halo(comm, self.x, *everything)
        self.fill_residual = _Halo(comm, self.residual, *everything)
        self.vector = np.zeros(self.x.size if finest else 0)
        self.fill_vector = _Halo(
            comm, self.vector, *(everything if finest else ({}, {}))
        )
        self.matrix = _Rows(matrix, self.order, self.places(matrix.indices))
        #: The rows that the cycle reads.
        self.cycled = self.matrix
        if smoother == "chebyshev":
            self._step = np.zeros(self.size, dtype=kind)
            self._take_smoother(comm, matrix)

    def update(self, comm: Any, matrix: sparse.csr_matrix) -> None:
        """Take a new ``matrix`` of the same pattern. Collective."""
        self.matrix.update(matrix)
        if self.smoother == "chebyshev":
            self._take_smoother(comm, matrix)

    def places(self, numbers: np.ndarray) -> np.ndarray:
        """Where the vectors hold the unknowns of these numbers (own ones and ghosts)."""
        numbers = np.asarray(numbers, dtype=np.int64)
        own = (numbers >= self.low) & (numbers < self.low + self.size)
        result = np.empty(numbers.size, dtype=np.int64)
        result[own] = self._own[numbers[own] - self.low]
        result[~own] = self._slots[np.searchsorted(self.ghosts, numbers[~own])]
        return result

    def smooth_chebyshev(self, steps: int, from_zero: bool = False) -> None:
        """Chebyshev iteration with Jacobi preconditioning on ``A x = b``.

        ``x`` comes with its ghosts and leaves without them. With ``from_zero`` it counts
        as zero, which saves the first product. A rank with no unknowns takes part: it may
        have ghosts, which the others send.
        """
        theta = 0.5 * (self.upper + self.lower)
        delta = 0.5 * (self.upper - self.lower)
        sigma = theta / delta
        rho = 1.0 / sigma
        if from_zero and steps == 0:
            self.x[:] = 0.0
        keep, scale = 0.0, 1.0 / theta
        a, threads = self.cycled, _usable(self.threads)
        for k in range(steps):
            if k > 0:
                self.fill_x()
                rho_next = 1.0 / (2.0 * sigma - rho)
                keep, scale = rho_next * rho, 2.0 * rho_next / delta
                rho = rho_next
            csr_smooth(
                a.pointers, a.columns, a.values,
                self._inverse, keep, scale, int(from_zero and k == 0), threads,
                self.b, self._step, self.x,
            )  # fmt: skip

    def smooth(self, steps: int, forward: bool) -> None:
        """Smooth ``A x = b``: Chebyshev steps or Gauss--Seidel colour sweeps.

        Forward it starts from ``x = 0`` and leaves the ghosts of ``x`` filled; backward it
        starts from an ``x`` with its ghosts and leaves them to the caller.
        """
        if self.smoother == "chebyshev":
            self.smooth_chebyshev(steps, from_zero=forward)
            if forward:
                self.fill_x()
            return
        if forward:
            self.x[:] = 0.0
        a = self.matrix
        colours = range(len(self.halos))
        order = colours if forward else colours[::-1]
        for step in range(steps):
            for c in order:
                low, high = self.bounds[c], self.bounds[c + 1]
                if high > low:
                    csr_relax(
                        a.pointers, a.columns, a.values, low, high, _usable(self.threads),
                        self.b, self.x,
                    )  # fmt: skip
                if forward or step < steps - 1 or c != order[-1]:
                    self.halos[c]()

    def free(self) -> None:
        """Free the messages."""
        for halo in (*self.halos, self.fill_x, self.fill_residual, self.fill_vector):
            halo.free()


def _own_rows(system: LinearSystem) -> tuple[np.ndarray, np.ndarray]:
    """The lattice points of this rank's rows, and the control volumes of their unknowns.

    The volumes of the hanging nodes go to the nodes they hang from.
    """
    nodes: Any = system.nodes
    if isinstance(nodes, DistributedNodes):
        rows = nodes.local_numbers(system.rows)
        volumes = nodes.local_reduction.T @ nodes.local_volumes
        return nodes.local_lattice[rows], volumes[rows]
    volumes = (nodes.reduction.T @ nodes.volumes)[system.rows]
    return np.asarray(nodes.lattice, dtype=np.int64)[system.rows], volumes


def _tensor_rows(
    factors: Sequence[sparse.csr_matrix], lattice: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rows at ``lattice`` of the Kronecker product of `_linear_1d` matrices.

    The row, the key of the coarse point (`lattice_keys`) and the weight of every entry.
    """
    keys = np.zeros((len(lattice), 1), dtype=np.int64)
    weights = np.ones((len(lattice), 1))
    for axis, factor in enumerate(factors):
        # one or two entries in every row
        first, last = factor.indptr[:-1], factor.indptr[1:] - 1
        ends = np.stack((factor.indices[first], factor.indices[last]), axis=1)
        shares = np.stack((factor.data[first], factor.data[last]), axis=1)
        shares[first == last, 1] = 0.0
        ends, shares = ends[lattice[:, axis]], shares[lattice[:, axis]]
        keys = keys * int(np.shape(factor)[1])
        keys = np.concatenate((keys + ends[:, :1], keys + ends[:, 1:]), axis=1)
        weights = np.concatenate(
            (weights * shares[:, :1], weights * shares[:, 1:]), axis=1
        )
    row, entry = np.nonzero(weights)
    return row, keys[row, entry], weights[row, entry]


def _same_pattern(a: sparse.csr_matrix, b: sparse.csr_matrix) -> bool:
    return (
        a.shape == b.shape
        and np.array_equal(a.indptr, b.indptr)
        and np.array_equal(a.indices, b.indices)
    )


@method(
    equations={
        "partition": r"\Omega = \bigcup_r \Omega_r \ \text{by recursive bisection}, \qquad |\Omega_r| \approx N / R \ \text{unknowns}, \text{ the same planes on every level}",
        "smoother": r"\text{Chebyshev on } [0.1, 1.1]\lambda_{\max}(D^{-1}A) \text{ (single precision, default), or } x_i \leftarrow \Big(b_i - \sum_{j \ne i} A_{ij} x_j\Big) / A_{ii} \ \ (i \in \text{colour } c), \text{ then the ghosts}",
        "galerkin": r"A_{k+1} = \sum_r \big(P_k|_{\Omega_r}\big)^\top \big(A_k|_{\Omega_r}\big) P_k, \quad \text{the rows added on their ranks}",
        "gathered": r"N_k \le \texttt{gathered\_unknowns}: \ b_k \text{ on every rank, the V-cycle below it on each}",
        "krylov": r"\text{CG (GMRES}(50)\text{, right preconditioned, if } A \ne A^\top\text{)}, \qquad \|b - A x\| \le \texttt{rtol}\,\|b\|",
    },
    assumptions=(
        "the levels and Galerkin operators of `CompositeMultigrid`; with smoother='gauss-seidel' its V-cycle to round-off, on any number of ranks; Chebyshev with FMG by default",
        "every rank holds the unknowns, operators, interpolations and vectors of its own box of the levels above the gathered one, found from the patches' boxes; the gathered levels are on every rank",
        "a rank needs far more unknowns than ghosts: below some thousand unknowns per rank the exchanges cost more than the smoothing",
    ),
    references=(
        "W. L. Briggs, V. E. Henson and S. F. McCormick, A Multigrid Tutorial, 2nd ed., SIAM (2000)",
        "[Adams, Brezina, Hu and Tuminaro, J. Comput. Phys. 188, 593 (2003)](https://doi.org/10.1016/S0021-9991(03)00194-3): parallel Gauss--Seidel against Chebyshev smoothers",
        "[Jones and Plassmann, SIAM J. Sci. Comput. 14, 654 (1993)](https://doi.org/10.1137/0914041): parallel graph colouring",
    ),
    components=(CompositeMultigrid,),
)
class DistributedMultigrid:
    """The V-cycle of `CompositeMultigrid` split over the ranks, preconditioning CG or GMRES.

    See the module docstring. Collective: the constructor and every method. A right-hand
    side is this rank's rows of the system (`NodalPoisson.rows`), the solution all
    unknowns on every rank (`solve`) or the rank's rows (`solve_local`).

    Attributes:
        num_levels: The levels of the V-cycle.
        num_distributed: How many of them, from the finest, are split over the ranks.
        smoother: ``"chebyshev"`` (default) or ``"gauss-seidel"``.
        initial_guess: ``"fmg"`` (default) or ``"zero"``.
        iterations: The Krylov iterations of the last solve.
        residuals: The relative residual after each iteration of the last solve.
        history: The solutions that the next solve starts from (``warm_start``).
    """

    # Construction ----------------------------------------------------------------#
    def _to_owners(
        self, matrix: sparse.csr_matrix, numbering: _Numbering
    ) -> sparse.csr_matrix:
        """The own rows of the sum of the ranks' ``matrix`` (all rows, most of them empty)."""
        lines = np.flatnonzero(np.diff(matrix.indptr))
        return _rows_to_owners(self.comm, lines, matrix[lines], numbering)

    def _add_level(
        self,
        rows: sparse.csr_matrix,
        kept: np.ndarray,
        numbers: np.ndarray,
        there: _Numbering,
    ) -> None:
        """Add the level ``there`` below the last one.

        ``rows`` interpolate to the own unknowns of the last level; of its columns the
        ones ``kept`` are the unknowns ``numbers``, the others have the value zero.
        """
        column = np.full(kept.size, -1, dtype=np.int64)
        column[kept] = numbers
        entries = rows.tocoo()
        # the round-off weights of a fine node on a coarse one would widen the stencils
        chosen = (column[entries.col] >= 0) & (np.abs(entries.data) >= ROUND_OFF_WEIGHT)
        self._prolongations.append(
            sparse.csr_matrix(
                (
                    entries.data[chosen],
                    (entries.row[chosen], column[entries.col[chosen]]),
                ),
                shape=(int(np.shape(rows)[0]), there.size),
            )
        )
        self._numbering.append(there)

    def _add_lattice_levels(
        self,
        fine: LeafLattice,
        scale: np.ndarray,
        system: LinearSystem,
        coarsest_unknowns: int,
    ) -> None:
        """The levels below a base level that cannot be halved (`_lattice_prolongations`).

        Every other node and the last one of each axis, as long as an axis shrinks: for a
        base level without refinement and periodic axes, all of whose lattice points are
        nodes. ``scale`` is the size of a cell of ``fine`` in the partition's lattice.
        """
        here = self._numbering[-1]
        if fine.finest > 0 or any(fine.periodic) or here.size <= coarsest_unknowns:
            return
        shape = fine.cells + 1
        if not fine.filled:
            low, high = self.partition.box(self._rank, fine.cells * scale)
            count = len(fine.nodes(-(-low // scale), high // scale)[0])
            if self.comm.allreduce(count) != int(np.prod(shape)):
                return
        # the finest lattice's planes of every node along the axes
        planes = [np.arange(n) * step for n, step in zip(shape, scale, strict=True)]
        while int(np.prod(shape)) > coarsest_unknowns:
            factors = [_linear_1d(int(n)) for n in shape]
            coarse = np.array([np.shape(f)[1] for f in factors], dtype=np.int64)
            if np.array_equal(coarse, shape):
                break
            planes = [p if p.size <= 2 else np.append(p[:-1:2], p[-1]) for p in planes]
            row, key, weight = _tensor_rows(factors, here.lattice)
            found, column = unique_places(key)
            points = lattice_points(found, coarse - 1)
            kept = np.ones(found.size, dtype=bool)
            for face, (axis, side) in faces_of(shape.size).items():
                if isinstance(system.faces.get(face), Dirichlet):
                    kept &= points[:, axis] != (coarse[axis] - 1 if side else 0)
            # the unknowns are the coarse nodes that a fine one takes a value from
            points = np.column_stack(
                [p[c] for p, c in zip(planes, points.T, strict=True)]
            )
            route = _Route(self.comm, self.partition.owner(points[kept]))
            asked = route.send(found[kept])
            keys = sorted_unique(asked)
            there = _Numbering(self.comm, keys, lattice_points(keys, coarse - 1))
            if not there.size:
                break
            rows = sparse.csr_matrix(
                (weight, (row, column)),
                shape=(here.keys.size, found.size),
            )
            numbers = route.back(there.own_numbers(asked))
            self._add_level(rows, kept, numbers, there)
            shape, here = coarse, there

    def _gather_levels(self) -> None:
        """The V-cycle of the gathered levels, whole on every rank and in node order."""
        gathered = self.num_distributed
        numbering = self._numbering[gathered:]
        places, lattices = zip(*(level.whole() for level in numbering), strict=True)
        below = []
        for k, rows in enumerate(self._prolongations[gathered:]):
            entries = rows.tocoo()
            pieces = [(entries.row + numbering[k].low, entries.col, entries.data)]
            if self._size > 1:
                pieces = self.comm.allgather(pieces[0])
            row, column, data = (
                np.concatenate([piece[i] for piece in pieces]) for i in range(3)
            )
            below.append(
                sparse.csr_matrix(
                    (data, (places[k][row], places[k + 1][column])),
                    shape=(numbering[k].size, numbering[k + 1].size),
                )
            )
        del self._prolongations[gathered:], self._numbering[gathered + 1 :]
        #: The place in node order of every unknown of the first gathered level.
        self._places = places[0]
        self._gathered = VCycle(
            below,
            list(lattices),
            smoother="gauss-seidel",
            smoothing_steps=self.smoothing_steps,
            num_threads=self.num_threads,
        )

    def _to_parts(self, values: np.ndarray) -> np.ndarray:
        """Values on the system's rows of all ranks, at the own unknowns. Collective."""
        return self._route.send(values)[self._arrivals]

    def _from_parts(self, values: np.ndarray) -> np.ndarray:
        """Values at the ranks' own unknowns, on this rank's rows of the system. Collective."""
        arrived = np.empty_like(values)
        arrived[self._arrivals] = values
        return self._route.back(arrived)

    def _build_levels(self, system: LinearSystem, coarsest_unknowns: int) -> None:
        """Split the unknowns of all levels, find the interpolations, gather the small levels."""
        comm = self.comm
        points, volumes = _own_rows(system)
        fine = finest = LeafLattice(system.nodes.hierarchy)
        self.partition = Bisection(points, self._size, comm)
        low, high = self.partition.box(self._rank, finest.cells)
        #: From the system's rows to the ranks of their unknowns, and back.
        self._route = _Route(comm, self.partition.owner(points))
        keys = self._route.send(finest.keys(points))
        self._arrivals = np.argsort(keys)
        keys = keys[self._arrivals]
        here = _Numbering(comm, keys, finest.points(keys))
        self._numbering = [here]
        self._prolongations: list[sparse.csr_matrix] = []
        #: Where the rows of every rank begin among the system's columns.
        self._row_offsets = _offsets(comm, len(points))
        self._row_numbers = self._from_parts(np.arange(here.low, here.high))
        self._volumes = self._to_parts(volumes)

        fixed = [f for f, c in system.faces.items() if isinstance(c, Dirichlet)]
        scale = np.ones_like(finest.cells)
        for hierarchy in coarser_hierarchies(finest.hierarchy, coarsest_unknowns):
            coarse = LeafLattice(hierarchy)
            scale = finest.cells // coarse.cells
            # the unknowns in this rank's box: neither hanging nor on a Dirichlet face
            lattice, hanging = coarse.nodes(-(-low // scale), high // scale)
            lattice = lattice[~hanging]
            for face in fixed:
                lattice = lattice[~coarse.on_face(lattice, face)]
            there = _Numbering(comm, coarse.keys(lattice), lattice)
            if not there.size:
                break
            found, rows = coarse.interpolation(self._numbering[-1].lattice, fine)
            points = coarse.points(found)
            kept = np.ones(found.size, dtype=bool)
            for face in fixed:
                kept &= ~coarse.on_face(points, face)
            owner = self.partition.owner(points[kept] * scale)
            self._add_level(rows, kept, there.numbers(found[kept], owner), there)
            fine = coarse
        else:
            self._add_lattice_levels(fine, scale, system, coarsest_unknowns)
        self.num_levels = len(self._numbering)
        # the first level that every rank holds whole
        self.num_distributed = 0
        while (
            self.num_distributed < self.num_levels - 1
            and self._numbering[self.num_distributed].size > self.gathered_unknowns
        ):
            self.num_distributed += 1
        self._gather_levels()
        #: Every split level's rows of the restriction on this rank.
        self._restrictions = []
        #: This rank's orphans of the next level (`multigrid._orphans`), as own rows.
        self._orphans: list[np.ndarray] = []
        gathered = self.num_distributed
        for k, rows in enumerate(self._prolongations):
            here, there = self._numbering[k], self._numbering[k + 1]
            # as columns of all fine unknowns, by number
            coo = rows.tocoo()
            transposed = sparse.csr_matrix(
                (coo.data, (coo.col, coo.row + here.low)), shape=(there.size, here.size)
            )
            restriction = self._to_owners(transposed, there)
            self._restrictions.append(restriction)
            alone = restriction.tocoo()
            alone = alone.row[alone.data > 1.0 - ROUND_OFF_WEIGHT]
            self._orphans.append(np.setdiff1d(np.arange(there.high - there.low), alone))
        self._transposed = [sparse.csr_matrix(p.T) for p in self._prolongations]
        # for the Galerkin products of operators of one pattern: the operator's columns
        # and their interpolation, and the sum of the ranks' rows
        self._near: list[tuple[np.ndarray, np.ndarray, sparse.csr_matrix] | None]
        self._near = [None] * gathered
        self._sums: list[_RowSum | None] = [None] * gathered

    def _sum(self, values: Any) -> np.ndarray:
        """The sums of ``values`` over the ranks."""
        total = np.array(values, dtype=float)
        if self._size > 1:
            self.comm.Allreduce(MPI.IN_PLACE, total, op=MPI.SUM)
        return total

    @sp.profile("patchwork.distributed_multigrid_setup", tags=PROFILE_TAGS)
    def __init__(
        self,
        system: LinearSystem,
        rtol: float = 1.0e-10,
        max_iterations: int = 200,
        smoothing_steps: int = 4,
        coarsest_unknowns: int = COARSEST_UNKNOWNS,
        gathered_unknowns: int = GATHERED_UNKNOWNS,
        num_threads: int | None = None,
        smoother: str = "chebyshev",
        initial_guess: str = "fmg",
        warm_start: int = 0,
    ) -> None:
        """Split the unknowns, build the interpolations, then take the operator."""
        if smoother not in SMOOTHERS:
            raise ValueError(f"smoother must be one of {SMOOTHERS}, got {smoother!r}")
        if initial_guess not in ("fmg", "zero"):
            raise ValueError(
                f"initial_guess must be 'fmg' or 'zero', got {initial_guess!r}"
            )
        self.comm = system.comm
        self._size, self._rank = self.comm.Get_size(), self.comm.Get_rank()
        self.history = SolutionHistory(warm_start, self._sum)
        self.rtol = float(rtol)
        self.max_iterations = int(max_iterations)
        self.smoothing_steps = int(smoothing_steps)
        self.gathered_unknowns = int(gathered_unknowns)
        self.smoother = smoother
        self.initial_guess = initial_guess
        self.num_threads = (
            threads_per_rank(self.comm) if num_threads is None else int(num_threads)
        )
        self._nodes: Any = system.nodes
        self._rows, self._unknowns = system.rows, system.unknowns
        self.levels: list[_Level] = []
        self._operators: list[sparse.csr_matrix] = []
        self._stiffness: list[sparse.csr_matrix] | None = None
        self._reaction_maps: (
            list[tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]] | None
        ) = None
        self.iterations = 0
        self.residuals: list[float] = []
        self._direction: np.ndarray | None = None
        #: The precision of the V-cycle (`_cycle_kind`).
        self._kind: type = np.float64
        self._build_levels(system, int(coarsest_unknowns))
        self.level_steps = [self.smoothing_steps] * self.num_distributed
        self._shared = False
        self.update(system)

    def copied(self) -> DistributedMultigrid:
        """A solver with the same operator, for a system that will get its own (`copy_solver`).

        The two share the split levels, whose vectors are only scratch space, until one of
        them takes a new operator: it then builds its own.
        """
        new = copy(self)
        self._shared = new._shared = True
        new._near, new._sums = list(self._near), list(self._sums)
        new._gathered = copy(self._gathered)
        copy_cycle(new._gathered)
        new.history = self.history.copied()
        return new

    # Operators -------------------------------------------------------------------#
    def _finest(self, matrix: sparse.csr_matrix) -> sparse.csr_matrix:
        """The own rows of the finest operator from the system's ``matrix``."""
        matrix = sparse.csr_matrix(matrix)
        # the numbers of the columns, from the ranks that hold them as rows
        near, column = unique_places(matrix.indices)
        numbers = _fetch(self.comm, self._row_offsets, self._row_numbers, near)
        renumbered = sparse.csr_matrix(
            (matrix.data, numbers[column], matrix.indptr),
            shape=(self._row_numbers.size, self._numbering[0].size),
        )
        return _rows_to_owners(
            self.comm, self._row_numbers, renumbered, self._numbering[0]
        )

    def _coarser(self, k: int, matrix: sparse.csr_matrix) -> sparse.csr_matrix:
        """The own rows of level ``k + 1``'s Galerkin operator, from level ``k``'s."""
        here, there = self._numbering[k], self._numbering[k + 1]
        near = self._near[k]
        known = near is not None and (
            near[0] is matrix.indices or np.array_equal(near[0], matrix.indices)
        )
        if not self.comm.allreduce(known, op=MPI.LAND):
            columns, compact = unique_places(matrix.indices)
            near = (
                matrix.indices,
                compact,
                _fetch_rows(self.comm, self._prolongations[k], here.offsets, columns),
            )
            self._near[k] = near
        assert near is not None
        _, compact, interpolation = near
        local = sparse.csr_matrix(
            (matrix.data, compact, matrix.indptr),
            shape=(here.high - here.low, int(np.shape(interpolation)[0])),
        )
        product = sparse.csr_matrix(self._transposed[k] @ (local @ interpolation))
        total = self._sums[k]
        fits = total is not None and total.fits(product)
        if not self.comm.allreduce(fits, op=MPI.LAND):
            total = self._sums[k] = _RowSum(self.comm, product, there)
        assert total is not None
        own = total(product)
        # an unknown inside a body gets a one on its diagonal
        empty = np.flatnonzero(own.diagonal(there.low) == 0.0)
        if empty.size:
            ones = (np.ones(empty.size), (empty, there.low + empty))
            own = sparse.csr_matrix(own + sparse.csr_matrix(ones, shape=own.shape))
            own.sum_duplicates()
        orphans = self._orphans[k]
        if orphans.size:
            columns = there.low + orphans
            extra = ORPHAN_DIAGONAL * own.diagonal(there.low)[orphans]
            own = sparse.csr_matrix(
                own + sparse.csr_matrix((extra, (orphans, columns)), shape=own.shape)
            )
            own.sum_duplicates()
        return own

    def _gather(self, matrix: sparse.csr_matrix, same: bool) -> sparse.csr_matrix:
        """The operator of the gathered level on every rank, in node order."""
        numbering = self._numbering[self.num_distributed]
        if not same:
            pieces = [(np.diff(matrix.indptr), matrix.indices)]
            if self._size > 1:
                pieces = self.comm.allgather(pieces[0])
            lengths = np.concatenate([piece[0] for piece in pieces])
            columns = np.concatenate([piece[1] for piece in pieces])
            self._entry_counts = [int(piece[0].sum()) for piece in pieces]
            entries = columns.size
            # the entries' places in the gathered values, sorted as the serial matrix
            rows = np.repeat(self._places, lengths)
            order = np.lexsort((self._places[columns], rows))
            counts = np.bincount(rows, minlength=numbering.size)
            self._gathered_pattern = (
                order,
                self._places[columns][order],
                np.concatenate([[0], np.cumsum(counts)]),
                entries,
            )
        order, indices, pointers, entries = self._gathered_pattern
        values = matrix.data
        if self._size > 1:
            values = np.empty(entries)
            self.comm.Allgatherv(
                np.ascontiguousarray(matrix.data), [values, self._entry_counts]
            )
        return sparse.csr_matrix(
            (values[order], indices, pointers), shape=(numbering.size,) * 2
        )

    def _split(self, operators: list[sparse.csr_matrix]) -> None:
        """This rank's part of every split level (of the finest one also if none is split)."""
        if not self._shared:
            for level in self.levels:
                level.free()
        self._shared = False
        self.levels = []
        gathered = self.num_distributed
        for k in range(max(gathered, 1)):
            numbering = self._numbering[k]
            used = []
            colours = None
            if k < gathered:
                if self.smoother == "gauss-seidel":
                    colours = _colours(self.comm, numbering, operators[k])
                used.append(self._restrictions[k].indices)
            elif self.smoother == "gauss-seidel":
                colours = np.zeros(numbering.high - numbering.low, dtype=np.int64)
            if k > 0:
                used.append(self._prolongations[k - 1].indices)
            self.levels.append(
                _Level(
                    self.comm,
                    numbering,
                    operators[k],
                    colours,
                    used,
                    self.num_threads,
                    self.smoother,
                    self._kind,
                    finest=k == 0,
                )
            )
        self._transfers = []
        for k in range(gathered):
            level = self.levels[k]
            up, down = self._prolongations[k], self._restrictions[k]
            if k + 1 < gathered:
                coarse = self.levels[k + 1]
                columns, rows = coarse.places(up.indices), coarse.order
            else:  # the gathered level: node order, and this rank's part by number
                columns = self._places[up.indices]
                rows = np.arange(np.shape(down)[0])
            pair = (
                _Rows(up, level.order, columns),
                _Rows(down, rows, level.places(down.indices)),
            )
            if self._kind == np.float32:
                pair = (pair[0].narrowed(), pair[1].narrowed())
            self._transfers.append(pair)
        numbering = self._numbering[gathered]
        self._part = np.zeros(numbering.high - numbering.low, dtype=self._kind)
        self._whole = np.zeros(numbering.size, dtype=self._kind)
        self._own_volumes = self._volumes[self.levels[0].order]

    def _cycle_kind(self, matrix: sparse.csr_matrix) -> type:
        """The precision of the cycle for the finest operator's own rows. Collective.

        Double for Gauss--Seidel, which does what the serial cycle does to round-off, and
        where single precision would cost iterations (`SINGLE_DIAGONALS`, `SINGLE_SUM`).
        """
        if self.smoother != "chebyshev":
            return np.float64
        rows = np.repeat(np.arange(np.shape(matrix)[0]), np.diff(matrix.indptr))
        own = matrix.indices == self._numbering[0].low + rows
        diagonal = np.abs(matrix.data[own])
        low, high = SINGLE_DIAGONALS
        outside = np.count_nonzero(~((diagonal >= low) & (diagonal <= high)))  # NaN too
        outside, total, trace = self._sum([outside, matrix.data.sum(), diagonal.sum()])
        nearly = not self.singular and not abs(total) >= SINGLE_SUM * trace
        return np.float64 if outside or nearly else np.float32

    def _take(self, operators: list[sparse.csr_matrix]) -> None:
        """Take the own rows of the finest levels' operators, and build the levels below."""
        self.history.clear()
        gathered = self.num_distributed
        operators = operators[: gathered + 1]
        for k in range(len(operators) - 1, gathered):
            operators.append(self._coarser(k, operators[k]))
        old = self._operators
        same = (
            not self._shared
            and len(old) == len(operators)
            and all(_same_pattern(a, b) for a, b in zip(old, operators, strict=True))
        )
        kind = self._cycle_kind(operators[0])
        same = bool(self.comm.allreduce(same and kind == self._kind, op=MPI.LAND))
        self._kind = kind
        self._operators = operators
        if same:
            for level, matrix in zip(self.levels, operators, strict=False):
                level.update(self.comm, matrix)
        else:
            self._split(operators)
        self._gathered.singular = self.singular
        self._gathered.take_levels([self._gather(operators[gathered], same)])

    @sp.profile("patchwork.distributed_multigrid_update", tags=PROFILE_TAGS)
    def update(self, system: LinearSystem) -> None:
        """Take the operator of ``system`` (the same unknowns); keep the interpolations."""
        self.symmetric = bool(system.symmetric)
        self.singular = bool(system.singular)
        self._take([self._finest(system.matrix)])
        if not system.reaction:
            # the operators without a reaction, which `update_reaction` adds to
            self._stiffness = self._operators[:2]
            self._stiffness_singular = self.singular
            self._reaction_maps = None

    def _node_rows(self) -> tuple[np.ndarray, sparse.csr_matrix]:
        """Some nodes, each on one rank, and what they take from the unknowns, by number."""
        nodes = self._nodes
        finest = self._numbering[0]
        if isinstance(nodes, DistributedNodes):
            chosen = nodes.owned_numbers
            rows = sparse.csr_matrix(nodes.local_reduction[nodes.local_numbers(chosen)])
            number = np.full(chosen.size, -1, dtype=np.int64)
            number[nodes.owned_positions(self._rows)] = self._row_numbers
            number = nodes.exchange_owned_field(number)
        else:
            parts = self.partition.owner(np.asarray(nodes.lattice, dtype=np.int64))
            chosen = np.flatnonzero(parts == self._rank)
            rows = sparse.csr_matrix(nodes.reduction[chosen])
            number = np.full(nodes.num_nodes, -1, dtype=np.int64)
            near = np.unique(rows.indices)
            column = np.full(nodes.num_nodes, -1, dtype=np.int64)
            column[self._unknowns] = np.arange(self._unknowns.size)
            near = near[column[near] >= 0]
            number[near] = _fetch(
                self.comm, self._row_offsets, self._row_numbers, column[near]
            )
        entries = rows.tocoo()
        column = number[entries.col]
        kept = column >= 0
        numbered = sparse.csr_matrix(
            (entries.data[kept], (entries.row[kept], column[kept])),
            shape=(chosen.size, finest.size),
        )
        return chosen, numbered

    def _maps_of_reaction(
        self, stiffness: list[sparse.csr_matrix]
    ) -> list[tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]]:
        """The maps from a weight per node to the own values of the finest operators.

        One for the finest level and, if it is split, one for the next: the pattern, the
        map (`_galerkin_of_diagonal`) and the nodes it takes the weights of.
        """
        nodes, rows = self._node_rows()

        def map_of(
            rows: sparse.csr_matrix, k: int
        ) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
            # each node's row to the ranks of the unknowns it reads
            numbering = self._numbering[k]
            ranks = numbering.ranks_of(rows.indices)
            lines = np.repeat(np.arange(nodes.size), np.diff(rows.indptr))
            targets = [np.unique(lines[ranks == q]) for q in range(self._size)]
            chosen, near = _exchange_rows(self.comm, rows, targets, nodes)
            left = sparse.csr_matrix(near[:, numbering.low : numbering.high])
            return (*_galerkin_of_diagonal(near, stiffness[k], left), chosen)

        maps = [map_of(rows, 0)]
        if self.num_distributed:
            columns, compact = unique_places(rows.indices)
            interpolation = _fetch_rows(
                self.comm, self._prolongations[0], self._numbering[0].offsets, columns
            )
            rows = sparse.csr_matrix(
                (rows.data, compact, rows.indptr),
                shape=(nodes.size, columns.size),
            )
            maps.append(map_of(sparse.csr_matrix(rows @ interpolation), 1))
        return maps

    @sp.profile("patchwork.distributed_multigrid_update", tags=PROFILE_TAGS)
    def update_reaction(self, weights: np.ndarray) -> None:
        r"""Take the operator without a reaction plus the lumped reaction ``weights``.

        As `CompositeMultigrid.update_reaction`: $K + T^\top \operatorname{diag}(w)\, T$
        with one weight per node, the same on every rank (a rank reads those near its
        part). The two finest operators are linear maps of ``w`` on every rank's rows.
        """
        if self._stiffness is None:
            raise ValueError("update_reaction needs an update without a reaction first")
        if self._reaction_maps is None:
            self._reaction_maps = self._maps_of_reaction(self._stiffness)
        weights = np.asarray(weights, dtype=float)
        self.singular = self._stiffness_singular and not bool((weights > 0.0).any())
        self._take(
            [
                sparse.csr_matrix(
                    (base.data + mapping @ weights[chosen], base.indices, base.indptr),
                    shape=base.shape,
                )
                for base, mapping, chosen in self._reaction_maps
            ]
        )

    def _all(self, part: np.ndarray, numbering: _Numbering, out: np.ndarray) -> None:
        """The ranks' ``part`` of a level's vector, by number, whole in ``out``."""
        if self._size > 1:
            self.comm.Allgatherv(part, [out, numbering.counts])
        else:
            out[:] = part

    def _coarse_solution(self) -> np.ndarray:
        """The V-cycle of the gathered levels on ``_part``: the whole solution, in node order."""
        numbering = self._numbering[self.num_distributed]
        self._all(self._part, numbering, self._whole)
        ordered = np.empty(self._whole.size)
        ordered[self._places] = self._whole
        return self._gathered.cycle(ordered).astype(self._kind, copy=False)

    # Solving -----------------------------------------------------------------------#
    def _scale(self, norm: float) -> float:
        """The power of two that brings a vector of this norm into single precision's range."""
        if self._kind == np.float64 or not np.isfinite(norm):
            return 1.0
        exponent = min(max(int(np.frexp(norm)[1]), -1000), 1000)
        return float(np.ldexp(1.0, -exponent))

    def _fmg_guess(self, b: np.ndarray, norm: float) -> np.ndarray:
        """A nested-iteration (FMG) initial guess for the own values ``b`` (``norm``: of all).

        Restrict ``b`` through the split levels, solve the gathered levels, and
        prolongate back with one smooth on every level. Falls back to zero when
        no level is split (the gathered cycle is the whole preconditioner).
        """
        depth = self.num_distributed
        x = np.zeros_like(b)
        if depth == 0:
            return x
        finest = self.levels[0]
        scale = self._scale(norm)
        np.multiply(b, scale, out=finest.b, casting="same_kind")
        for k in range(depth):
            level = self.levels[k]
            below = self.levels[k + 1].b if k + 1 < depth else self._part
            level.x[: level.size] = level.b
            level.fill_x()
            self._transfers[k][1].apply(level.x, below, 0.0, 1.0, self.num_threads)
        correction = self._coarse_solution()
        for k in range(depth - 1, -1, -1):
            level = self.levels[k]
            own = level.x[: level.size]
            self._transfers[k][0].apply(correction, own, 0.0, 1.0, self.num_threads)
            level.fill_x()
            level.smooth(self.level_steps[k], forward=False)
            if k > 0:
                level.fill_x()
            correction = level.x
        own = finest.x[: finest.size]
        cg_direction(0.0, 1.0 / scale, _usable(self.num_threads), own, x)
        return x

    def _dot(self, a: np.ndarray, b: np.ndarray) -> np.float64:
        """The scalar product over the ranks; ``a`` may be single precision."""
        if a.size < KERNEL_ROWS:  # the call of a kernel takes longer than the sum
            total = np.array([a @ b], dtype=float)
        else:
            total = np.empty(1)
            cg_dot(_usable(self.num_threads), a, b, total)
        return self._sum(total)[0]  # NumPy's: a division by it gives NaN, no error

    def _cycle(self, b: np.ndarray, scale: float = 1.0) -> np.ndarray:
        """One V-cycle from zero for the own values ``scale * b`` of the finest level.

        In the precision of the smoother. The result is a view of the finest level's ``x``:
        the next cycle overwrites it.
        """
        finest = self.levels[0]
        depth, threads = self.num_distributed, self.num_threads
        if depth == 0:
            self._part[finest.order] = scale * b
            numbering = self._numbering[0]
            own = self._places[numbering.low : numbering.high]
            return self._coarse_solution()[own[finest.order]]
        np.multiply(b, scale, out=finest.b, casting="same_kind")
        for k in range(depth):
            level = self.levels[k]
            level.smooth(self.level_steps[k], forward=True)
            residual = level.residual[: level.size]
            residual[:] = level.b
            level.cycled.apply(level.x, residual, 1.0, -1.0, threads)
            level.fill_residual()
            below = self.levels[k + 1].b if k + 1 < depth else self._part
            self._transfers[k][1].apply(level.residual, below, 0.0, 1.0, threads)
        correction = self._coarse_solution()
        for k in range(depth - 1, -1, -1):
            level = self.levels[k]
            own = level.x[: level.size]
            self._transfers[k][0].apply(correction, own, 1.0, 1.0, threads)
            level.fill_x()
            level.smooth(self.level_steps[k], forward=False)
            if k > 0:
                level.fill_x()
            correction = level.x
        return finest.x[: finest.size]

    def _product(self, x: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        """The operator's own rows times ``x`` (its own values), in ``out`` if given."""
        level = self.levels[0]
        own = level.vector[: level.size]
        if x is not self._direction:  # which is the part of the vector itself
            own[:] = x
        level.fill_vector()
        out = np.empty(level.size) if out is None else out
        level.matrix.apply(level.vector, out, 0.0, 1.0, self.num_threads)
        return out

    def _converged(self, norm: float, reference: float, rtol: float) -> bool:
        self.residuals.append(norm / reference)
        self.iterations = len(self.residuals)
        return norm <= rtol * reference

    def _failed(self) -> RuntimeError:
        return RuntimeError(
            f"the multigrid solve did not converge in {self.max_iterations} "
            f"iterations (relative residual {self.residuals[-1]:.2e})"
        )

    def _initial(
        self, b: np.ndarray, size: float, reference: float, rtol: float
    ) -> tuple[np.ndarray, np.ndarray | None, float]:
        """The starting guess of a Krylov solve (FMG or zero), its residual and the residual's norm.

        ``size`` is the norm of ``b``, ``reference`` the one that ``rtol`` refers to.
        """
        if self.initial_guess == "fmg" and self.num_distributed:
            x = self._fmg_guess(b, size)
            residual = b - self._product(x)
            norm = float(np.sqrt(self._dot(residual, residual)))
            if norm <= rtol * reference:
                self.residuals.append(norm / reference)
                self.iterations = 1
                return x, None, norm
            return x, residual, norm
        return np.zeros_like(b), b.copy(), size

    def _conjugate_gradients(
        self,
        b: np.ndarray,
        reference: float,
        rtol: float,
        x: np.ndarray,
        residual: np.ndarray,
        size: float,
    ) -> np.ndarray:
        """Preconditioned CG from ``x``, its residual ``b - A x`` and the residual's norm ``size``."""
        threads = _usable(self.num_threads)
        image, square = np.empty_like(b), np.zeros(1)
        # the own part of the vector that the products read
        self._direction = direction = self.levels[0].vector[: b.size]
        before = 0.0
        for _ in range(self.max_iterations):
            scale = self._scale(size)
            z = self._cycle(residual, scale)
            rz = self._dot(z, residual) / scale
            keep = rz / before if before else 0.0
            cg_direction(keep, 1.0 / scale, threads, z, direction)
            self._product(direction, image)
            alpha = rz / self._dot(direction, image)
            cg_update(alpha, threads, direction, image, x, residual, square)
            size = float(np.sqrt(self._sum(square)[0]))
            if self._converged(size, reference, rtol):
                return x
            before = rz
        raise self._failed()

    def _gmres(
        self,
        b: np.ndarray,
        reference: float,
        rtol: float,
        x: np.ndarray,
        residual: np.ndarray,
        size: float,
    ) -> np.ndarray:
        """Right-preconditioned GMRES from ``x``, which stops on the true residual."""
        beta = size
        while len(self.residuals) < self.max_iterations:
            size = min(RESTART, self.max_iterations - len(self.residuals))
            basis = np.empty((size + 1, b.size))
            images = np.empty((size, b.size))
            triangle = np.zeros((size + 1, size))
            rotations: list[tuple[float, float]] = []
            right = np.zeros(size + 1)
            right[0] = beta
            basis[0] = residual / beta
            done = False
            count = 0
            for j in range(size):
                count = j + 1
                images[j] = self._cycle(basis[j])  # basis vectors are of norm one
                w = self._product(images[j])
                # classical Gram--Schmidt twice: two sums over the ranks in all
                column = np.zeros(j + 1)
                for _ in range(2):
                    share = self._sum(basis[: j + 1] @ w)
                    w -= share @ basis[: j + 1]
                    column += share
                norm = float(np.sqrt(self._sum([w @ w])[0]))
                for i, (c, s) in enumerate(rotations):
                    column[i], column[i + 1] = (
                        c * column[i] + s * column[i + 1],
                        c * column[i + 1] - s * column[i],
                    )
                length = float(np.hypot(column[j], norm))
                if length == 0.0:
                    raise self._failed()  # a singular operator
                c, s = float(column[j]) / length, norm / length
                rotations.append((c, s))
                column[j] = length
                triangle[: j + 1, j] = column
                right[j], right[j + 1] = c * right[j], -s * right[j]
                done = self._converged(abs(float(right[j + 1])), reference, rtol)
                if done or norm == 0.0:
                    break
                basis[j + 1] = w / norm
            weights = np.linalg.solve(triangle[:count, :count], right[:count])
            x += weights @ images[:count]
            if done:
                return x
            residual = b - self._product(x)
            beta = float(np.sqrt(self._sum([residual @ residual])[0]))
        raise self._failed()

    def _own(self, right_hand_side: np.ndarray) -> np.ndarray:
        """This rank's part of a right-hand side given on the system's rows.

        A wrong shape on any rank raises on every rank before the collectives.
        """
        b = np.ascontiguousarray(xp.to_numpy(right_hand_side), dtype=float)
        error = None
        if b.shape != (self._row_numbers.size,):
            error = (
                f"expected a right-hand side of this rank's {self._row_numbers.size} rows, "
                f"got {b.shape}"
            )
        if self._size > 1:
            errors = self.comm.allgather(error)
            error = next((item for item in errors if item is not None), None)
        if error is not None:
            raise ValueError(error)
        level = self.levels[0]
        return self._to_parts(b)[level.order]

    def _by_number(self, x: np.ndarray) -> np.ndarray:
        """The own values ``x`` in the order of their numbers."""
        part = np.empty(x.size)
        part[self.levels[0].order] = x
        return part

    def _everywhere(self, x: np.ndarray) -> np.ndarray:
        """All unknowns, in the order of the system's columns, from each rank's part."""
        rows = self._from_parts(self._by_number(x))
        if self._size == 1:
            return rows
        whole = np.empty(self._numbering[0].size)
        self.comm.Allgatherv(rows, [whole, np.diff(self._row_offsets)])
        return whole

    def cycle(self, right_hand_side: np.ndarray) -> np.ndarray:
        """One V-cycle from zero for this rank's rows of the right-hand side; all unknowns."""
        with one_blas_thread():
            b = self._own(right_hand_side)
            scale = self._scale(float(np.sqrt(self._dot(b, b))))
            z = self._cycle(b, scale).astype(float)
            return self._everywhere(z / scale)

    def _solve(self, right_hand_side: np.ndarray, rtol: float | None) -> np.ndarray:
        """The own values of the solution."""
        rtol = self.rtol if rtol is None else float(rtol)
        b = self._own(right_hand_side)
        self.residuals = []
        self.iterations = 0
        # one BLAS thread: the ranks (and their OpenMP threads) share the cores
        with one_blas_thread():
            if self.singular:
                b = b - self._sum([b.sum()])[0] / self._numbering[0].size
            reference = float(np.sqrt(self._sum([b @ b])[0]))
            if reference == 0.0:
                return np.zeros_like(b)

            def krylov(rest: np.ndarray, size: float) -> np.ndarray:
                start, residual, left = self._initial(rest, size, reference, rtol)
                if residual is None:
                    return start
                method = self._conjugate_gradients if self.symmetric else self._gmres
                return method(rest, reference, rtol, start, residual, left)

            x = self.history.solve(b, reference, rtol, self._product, krylov)
            if self.singular:
                volumes = self._own_volumes
                mean, volume = self._sum([volumes @ x, volumes.sum()])
                x -= mean / volume
        return x

    @sp.profile("patchwork.distributed_multigrid_solve", tags=PROFILE_TAGS)
    def solve(
        self, right_hand_side: np.ndarray, rtol: float | None = None
    ) -> np.ndarray:
        """All unknowns on every rank, for this rank's rows of the right-hand side.

        To the relative residual ``rtol`` (by default the solver's). A singular operator
        (no Dirichlet face, no body) gets the right-hand side without its mean and gives
        the solution of zero volume-weighted mean.
        """
        return self._everywhere(self._solve(right_hand_side, rtol))

    @sp.profile("patchwork.distributed_multigrid_solve", tags=PROFILE_TAGS)
    def solve_local(
        self, right_hand_side: np.ndarray, rtol: float | None = None
    ) -> np.ndarray:
        """As `solve`, but only this rank's rows of the solution: nothing is gathered."""
        part = self._by_number(self._solve(right_hand_side, rtol))
        return self._from_parts(part)


class DistributedMultigridBackend(Backend):
    """Geometric multigrid split over the ranks (`DistributedMultigrid`), without PETSc.

    For what `MultigridBackend` solves on every rank: any hierarchy, conditions, embedded
    bodies (GMRES) and the singular operators. The default smoother is Chebyshev in
    single precision with Jacobi preconditioning (``smoother="gauss-seidel"`` for the
    multicolour Gauss--Seidel V-cycle of `CompositeMultigrid` to round-off); the default
    initial guess is FMG (``initial_guess="zero"`` to start from zero). ``num_threads`` are the OpenMP threads of each rank (default:
    `threads_per_rank`). It runs on the host.

    ``warm_start=k`` starts each solve from the combination of the last ``k`` solutions
    with the smallest residual (`SolutionHistory`): fewer iterations for a source that
    changes smoothly in time, hardly any for the noise of particles. A solution then
    depends on the solves before it, within the tolerance; a new operator forgets them.
    """

    name = "distributed-multigrid"
    distributed = True

    def __init__(
        self,
        rtol: float = 1.0e-10,
        max_iterations: int = 200,
        smoothing_steps: int = 4,
        coarsest_unknowns: int = COARSEST_UNKNOWNS,
        gathered_unknowns: int = GATHERED_UNKNOWNS,
        num_threads: int | None = None,
        smoother: str = "chebyshev",
        initial_guess: str = "fmg",
        warm_start: int = 0,
    ) -> None:
        """The options of `DistributedMultigrid`."""
        self.options: dict[str, Any] = {
            "rtol": rtol,
            "max_iterations": max_iterations,
            "smoothing_steps": smoothing_steps,
            "coarsest_unknowns": coarsest_unknowns,
            "gathered_unknowns": gathered_unknowns,
            "num_threads": num_threads,
            "smoother": smoother,
            "initial_guess": initial_guess,
            "warm_start": warm_start,
        }

    def unsupported(self, system: LinearSystem) -> str | None:
        """What `MultigridBackend` cannot solve either, and refinement ratios that differ."""
        ratio = system.nodes.hierarchy.refinement_ratio
        if not isinstance(ratio, int):
            return (
                "the 'distributed-multigrid' backend needs one refinement ratio for all "
                f"axes and levels, the hierarchy has {ratio}: use 'multigrid' or 'lu'"
            )
        return MultigridBackend().unsupported(system)

    def setup(self, system: LinearSystem) -> DistributedMultigrid:
        """Split the system over the ranks."""
        return DistributedMultigrid(system, **self.options)

    def __repr__(self) -> str:
        """The backend and its options."""
        options = ", ".join(f"{key}={value!r}" for key, value in self.options.items())
        return f"DistributedMultigridBackend({options})"


BACKENDS[DistributedMultigridBackend.name] = DistributedMultigridBackend
