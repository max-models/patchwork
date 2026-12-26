r"""The geometric multigrid with its rows split over the ranks (`DistributedMultigridBackend`).

The levels, interpolations and Galerkin operators are those of
`patchwork.solvers.multigrid.CompositeMultigrid`; here every rank holds and smooths only
its part of the levels with many unknowns:

- The unknowns are split by recursive bisection along the axes (`Bisection`) into compact
  blocks of nearly equal numbers of unknowns, whatever ranks the patches are on: the nodes
  inside electrodes, which are no unknowns, do not unbalance the ranks. The same planes cut
  every coarse level, so a coarse unknown is on the rank of the fine ones around it.
- The default smoother is Chebyshev iteration with Jacobi preconditioning, on a
  single-precision copy of each level's own rows (four bytes of values instead of eight, `scipy.sparse`'s matrix product): it is only a preconditioner, while the
  outer Krylov residual and its operator stay in double precision. One ghost
  exchange per Chebyshev step replaces the exchanges after every colour.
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
each level (`initial_guess="fmg"`); ``"zero"`` starts from zero, as a warm start never
does: each solve is for its own right-hand side.

A new reaction (`DistributedMultigrid.update_reaction`) changes the two finest operators
through precomputed linear maps of each rank's rows, without communication.

The mesh (`CompositeNodes` of every level) stays on every rank, as with ``"petsc"``.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np
import scipy.sparse as sparse
import scope_profiler as sp
from maybempi import MPI
from methodcard import method

from patchwork._profiling import PROFILE_TAGS
from patchwork.kernels.csr_apply import kernel as csr_apply
from patchwork.kernels.csr_relax import kernel as csr_relax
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
    _unknowns,
    coarser_hierarchies,
    prolongation,
)
from patchwork.spaces.nodes import CompositeNodes
from patchwork.spaces.owned import HostExchange

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

#: The coarsest level: its dense inverse is built on every rank at every update.
COARSEST_UNKNOWNS = 200

#: The first level with at most this many unknowns is gathered on every rank.
GATHERED_UNKNOWNS = 5000

#: The iterations after which GMRES starts again.
RESTART = 50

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
    part of any point, also of points that were not among those split.

    Examples:
        >>> points = np.stack(np.meshgrid(np.arange(4), np.arange(2)), -1).reshape(-1, 2)
        >>> Bisection(points, 4).owner(np.array([[0, 0], [1, 1], [2, 0], [3, 1]])).tolist()
        [0, 1, 2, 3]
    """

    def _cut(self, points: np.ndarray, first: int, parts: int) -> Any:
        """The tree of cuts: ``(axis, last plane of the lower side, lower, upper)`` or a part."""
        if parts == 1:
            return first
        lower = parts // 2
        axis, best = 0, 0
        planes = np.zeros(0, dtype=np.int64)
        origin = 0
        for a in range(points.shape[1] if len(points) else 0):
            start = int(points[:, a].min())
            counts = np.bincount(points[:, a] - start)
            filled = int(np.count_nonzero(counts))
            if filled > best:
                axis, best, planes, origin = a, filled, counts, start
        if planes.size:
            below = np.cumsum(planes)
            position = int(np.argmin(np.abs(below - len(points) * lower / parts)))
            plane = origin + position
        else:
            plane = 0
        side = points[:, axis] <= plane
        return (
            axis,
            plane,
            self._cut(points[side], first, lower),
            self._cut(points[~side], first + lower, parts - lower),
        )

    def __init__(self, points: np.ndarray, parts: int) -> None:
        """Cut the ``points`` ``(n, ndim)``."""
        self.tree = self._cut(np.asarray(points, dtype=np.int64), 0, int(parts))

    def owner(self, points: np.ndarray) -> np.ndarray:
        """The part of every point ``(n, ndim)``."""
        points = np.asarray(points, dtype=np.int64)
        result = np.empty(len(points), dtype=np.int64)
        stack = [(self.tree, np.arange(len(points)))]
        while stack:
            tree, chosen = stack.pop()
            if isinstance(tree, int):
                result[chosen] = tree
                continue
            axis, plane, lower, upper = tree
            side = points[chosen, axis] <= plane
            stack.append((lower, chosen[side]))
            stack.append((upper, chosen[~side]))
        return result


class _Numbering:
    """The unknowns of a level numbered rank by rank, in node order within each rank.

    ``order`` holds each number's place in node order, ``place`` the number of each
    unknown in node order; rank ``q`` holds the numbers ``offsets[q]:offsets[q + 1]``.
    """

    def __init__(self, owner: np.ndarray, comm: Any) -> None:
        self.owner = owner
        self.size = owner.size
        self.order = np.argsort(owner, kind="stable")
        self.place = np.empty(owner.size, dtype=np.int64)
        self.place[self.order] = np.arange(owner.size)
        counts = np.bincount(owner, minlength=comm.Get_size())
        self.offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.counts = counts
        self.low, self.high = (int(n) for n in self.offsets[comm.Get_rank() :][:2])

    def ranks_of(self, numbers: np.ndarray) -> np.ndarray:
        """The rank of every number."""
        return np.searchsorted(self.offsets, numbers, side="right") - 1


def _exchange_rows(
    comm: Any, ids: np.ndarray, matrix: sparse.csr_matrix, parts: Sequence[np.ndarray]
) -> tuple[np.ndarray, sparse.csr_matrix]:
    """Send the rows ``parts[q]`` of ``matrix`` to rank ``q``; the rows received, stacked.

    ``ids`` names the rows of ``matrix``, the result the received ones. Collective.
    """
    pieces = []
    for rows in parts:
        piece = matrix[rows]
        pieces.append((ids[rows], np.diff(piece.indptr), piece.indices, piece.data))
    if comm.Get_size() > 1:
        pieces = comm.alltoall(pieces)
    names, lengths, indices, data = (
        np.concatenate([piece[k] for piece in pieces]) for k in range(4)
    )
    pointers = np.concatenate([[0], np.cumsum(lengths)])
    shape = (names.size, int(np.shape(matrix)[1]))
    return names, sparse.csr_matrix((data, indices, pointers), shape=shape)


def _rows_to_owners(
    comm: Any, ids: np.ndarray, matrix: sparse.csr_matrix, numbering: _Numbering
) -> sparse.csr_matrix:
    """This rank's rows of the sum of all ranks' ``matrix`` rows, named by number.

    Rows of one number, on one or several ranks, are added. Collective.
    """
    ranks = numbering.ranks_of(ids)
    parts = [np.flatnonzero(ranks == q) for q in range(comm.Get_size())]
    names, rows = _exchange_rows(comm, ids, matrix, parts)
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
        names, rows = _exchange_rows(comm, np.arange(numbering.size), matrix, parts)
        counts = [int(cuts[-1])]
        if size > 1:
            counts = comm.alltoall([int(n) for n in np.diff(cuts)])
        self._received = (counts, np.cumsum([0, *counts[:-1]]))
        columns = int(np.shape(matrix)[1])
        lines = np.repeat(names - numbering.low, np.diff(rows.indptr))
        keys = lines.astype(np.int64) * columns + rows.indices
        found, self._places = np.unique(keys, return_inverse=True)
        height = numbering.high - numbering.low
        lengths = np.bincount(found // columns, minlength=height)
        #: The pattern of the own rows of the sum.
        self.pattern = (
            (found % columns).astype(np.int64),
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
        total = np.bincount(self._places.ravel(), weights=values, minlength=size)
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

    A new matrix of the same pattern needs only its values (`update`).
    """

    def __init__(
        self, matrix: sparse.csr_matrix, rows: np.ndarray, columns: np.ndarray
    ) -> None:
        """Take ``matrix[rows]`` with the column of every stored entry in ``columns``."""
        rows = np.asarray(rows, dtype=np.int64)
        indptr = np.asarray(matrix.indptr, dtype=np.int64)
        counts = np.diff(indptr)[rows]
        pointers = np.empty(rows.size + 1, dtype=np.int64)
        pointers[0] = 0
        np.cumsum(counts, out=pointers[1:])
        offsets = np.arange(pointers[-1], dtype=np.int64) - np.repeat(
            pointers[:-1], counts
        )
        self._source = np.repeat(indptr[rows], counts) + offsets
        self.pointers = pointers
        self.columns = np.asarray(columns, dtype=np.int64)[self._source]
        self.update(matrix)

    def update(self, matrix: sparse.csr_matrix) -> None:
        """Take the values of ``matrix``."""
        self.values = np.asarray(matrix.data[self._source], dtype=float)

    def apply(
        self, x: np.ndarray, out: np.ndarray, keep: float, scale: float, threads: int
    ) -> None:
        """Set ``out`` to ``keep * out + scale * A x``."""
        if not self.values.size:  # no unknowns here: the kernel takes no empty arrays
            out *= keep
            return
        csr_apply(
            self.pointers, self.columns, self.values, keep, scale, threads, x, out
        )


def _colours(
    comm: Any,
    numbering: _Numbering,
    matrix: sparse.csr_matrix,
    coordinates: np.ndarray,
) -> np.ndarray:
    """The colour of every own row, as `_colour_groups` gives them for the whole matrix.

    The parities of the lattice ``coordinates`` (of all unknowns, by number), or
    independent sets found with exchanges of the ghosts. Collective.
    """
    low, high = numbering.low, numbering.high
    rows = low + np.repeat(np.arange(high - low), np.diff(matrix.indptr))
    couples = (matrix.data != 0.0) & (matrix.indices != rows)
    rows, columns = rows[couples], matrix.indices[couples]
    lattice = coordinates % 2
    weights = 2 ** np.arange(lattice.shape[1])
    for colour in (lattice.sum(axis=1) % 2, lattice @ weights):
        if not comm.allreduce(
            bool(np.any(colour[rows] == colour[columns])), op=MPI.LOR
        ):
            return colour[low:high]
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

    random = 1.0 + np.random.default_rng(0).random(numbering.size)
    random = random[numbering.order[low:high]]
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
    ``residual`` hold the own values and the ghosts, ``b`` the own values.
    """

    def _estimate(self, comm: Any, matrix: sparse.csr_matrix) -> None:
        """The Chebyshev interval from the largest eigenvalue (power iteration).

        A rank with no unknowns takes part in every ``allreduce`` with an empty
        vector, so the ranks stay in step and the same interval is used on all.
        """
        vector = np.random.default_rng(1).standard_normal(self.size)
        largest = 1.0
        for _ in range(POWER_ITERATIONS):
            norm = float(np.sqrt(comm.allreduce(float(vector @ vector))))
            if norm == 0.0:
                break
            if self.size:
                vector /= norm
                self.x[: self.size] = vector
                self.fill_x()
                out = self.step
                out[:] = 0.0
                self.matrix.apply(self.x, out, 0.0, 1.0, 1)
                vector = self.inverse_diagonal * out
            largest = float(np.sqrt(comm.allreduce(float(vector @ vector))))
        self.lower, self.upper = 0.1 * largest, 1.1 * largest

    def __init__(
        self,
        comm: Any,
        numbering: _Numbering,
        matrix: sparse.csr_matrix,
        colours: np.ndarray | None,
        used: Sequence[np.ndarray],
        threads: int,
        smoother: str = "chebyshev",
    ) -> None:
        """Number the unknowns and set up the exchanges.

        ``used`` holds the numbers that other matrices (the restriction, the finer
        level's interpolation) read on this rank. Collective.
        """
        low, high = numbering.low, numbering.high
        self.low, self.size = low, high - low
        self.threads = threads
        self.smoother = smoother
        numbers = np.unique(np.concatenate([matrix.indices, *used]))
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
        self.x = np.zeros(self.size + self.ghosts.size)
        self.residual = np.zeros_like(self.x)
        self.b = np.zeros(self.size)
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
        self.matrix = _Rows(matrix, self.order, self.places(matrix.indices))
        if smoother == "chebyshev":
            rows = np.repeat(np.arange(self.size), np.diff(matrix.indptr))
            diagonal = np.zeros(self.size)
            local = matrix.indices == low + rows
            diagonal[rows[local]] = matrix.data[local]
            self.inverse_diagonal = 1.0 / diagonal
            self.step = np.zeros(self.size)
            self._estimate(comm, matrix)
            # the smoother runs in single precision on scipy's CSR product: half
            # the memory traffic of the double operator, and only a preconditioner
            self._f32 = sparse.csr_matrix(
                (
                    self.matrix.values.astype(np.float32),
                    self.matrix.columns,
                    self.matrix.pointers,
                ),
                shape=(self.size, self.size + self.ghosts.size),
            )
            self._x32 = np.zeros(self.size + self.ghosts.size, dtype=np.float32)
            self._b32 = np.zeros(self.size, dtype=np.float32)
            self._r32 = np.zeros(self.size, dtype=np.float32)
            self._s32 = np.zeros(self.size, dtype=np.float32)
            self._inv32 = self.inverse_diagonal.astype(np.float32)
            self._halo32 = _Halo(comm, self._x32, *everything)

    def places(self, numbers: np.ndarray) -> np.ndarray:
        """Where the vectors hold the unknowns of these numbers (own ones and ghosts)."""
        numbers = np.asarray(numbers, dtype=np.int64)
        own = (numbers >= self.low) & (numbers < self.low + self.size)
        result = np.empty(numbers.size, dtype=np.int64)
        result[own] = self._own[numbers[own] - self.low]
        result[~own] = self._slots[np.searchsorted(self.ghosts, numbers[~own])]
        return result

    def smooth_chebyshev(self, steps: int) -> None:
        """Chebyshev iteration with Jacobi preconditioning on ``A x = b``."""
        if self.size == 0:
            return
        theta = 0.5 * (self.upper + self.lower)
        delta = 0.5 * (self.upper - self.lower)
        sigma = theta / delta
        rho = 1.0 / sigma
        size = self.size
        self.fill_x()
        x = self._x32
        np.copyto(x, self.x, casting="unsafe")
        b = self._b32
        np.copyto(b, self.b, casting="unsafe")
        residual = self._r32
        step = self._s32
        inverse = self._inv32
        a = self._f32
        residual[:] = b - a @ x
        step[:] = inverse * residual / np.float32(theta)
        for k in range(steps):
            x[:size] += step
            if k == steps - 1:
                break
            self._halo32()
            residual[:] = b - a @ x
            rho_next = 1.0 / (2.0 * sigma - rho)
            step[:] = (
                np.float32(rho_next * rho) * step
                + np.float32(2.0 * rho_next / delta) * inverse * residual
            )
            rho = rho_next
        self.x[:size] = x[:size]
        self.fill_x()

    def smooth(self, steps: int, forward: bool) -> None:
        """Smooth ``A x = b``: Chebyshev steps or Gauss--Seidel colour sweeps."""
        if self.smoother == "chebyshev":
            self.smooth_chebyshev(steps)
            return
        a = self.matrix
        colours = range(len(self.halos))
        order = colours if forward else colours[::-1]
        for step in range(steps):
            for c in order:
                low, high = self.bounds[c], self.bounds[c + 1]
                if high > low:
                    csr_relax(
                        a.pointers, a.columns, a.values, low, high, self.threads,
                        self.b, self.x,
                    )  # fmt: skip
                if forward or step < steps - 1 or c != order[-1]:
                    self.halos[c]()

    def free(self) -> None:
        """Free the messages."""
        for halo in (*self.halos, self.fill_x, self.fill_residual):
            halo.free()
        if self.smoother == "chebyshev":
            self._halo32.free()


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
        "the composite nodes of all levels are on every rank (as with 'petsc'); the operators, interpolations and vectors of the levels above the gathered one are split",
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
    """

    # Construction ----------------------------------------------------------------#
    def _interpolation(self, k: int, chosen: np.ndarray) -> sparse.csr_matrix:
        """The rows of level ``k``'s interpolation at its unknowns ``chosen`` (in node order).

        The columns are the numbers of the next level's unknowns.
        """
        source = self._sources[k]
        if isinstance(source, tuple):
            coarse, coarse_unknowns, fine, fine_unknowns, filled = source
            rows = prolongation(
                coarse, coarse_unknowns, fine, fine_unknowns[chosen], filled
            )
        else:
            rows = sparse.csr_matrix(source[chosen])
        place = self._numbering[k + 1].place
        return sparse.csr_matrix(
            (rows.data, place[rows.indices], rows.indptr), shape=rows.shape
        )

    def _to_owners(
        self, matrix: sparse.csr_matrix, numbering: _Numbering
    ) -> sparse.csr_matrix:
        """The own rows of the sum of the ranks' ``matrix`` (all rows, most of them empty)."""
        lines = np.flatnonzero(np.diff(matrix.indptr))
        return _rows_to_owners(self.comm, lines, matrix[lines], numbering)

    def _build_levels(self, system: LinearSystem, coarsest_unknowns: int) -> None:
        """The spaces of all levels, who holds their unknowns, and the gathered cycle."""
        fine = system.nodes
        fine_unknowns = self._free
        lattices = [np.asarray(fine.lattice, dtype=np.int64)[fine_unknowns]]
        # the same unknowns in units of the finest lattice, for the bisection
        points = [lattices[0]]
        cells = np.asarray(fine._cells, dtype=np.int64)
        scale = np.ones(cells.size, dtype=np.int64)
        self._sources: list[Any] = []
        for hierarchy in coarser_hierarchies(fine.hierarchy, coarsest_unknowns):
            coarse = CompositeNodes(hierarchy)
            coarse_unknowns = _unknowns(coarse, system)
            if not coarse_unknowns.size:
                break
            filled = sparse.csr_matrix(coarse.reduction[:, coarse_unknowns])
            self._sources.append((coarse, coarse_unknowns, fine, fine_unknowns, filled))
            lattices.append(np.asarray(coarse.lattice, dtype=np.int64)[coarse_unknowns])
            scale = cells // np.asarray(coarse._cells, dtype=np.int64)
            points.append(lattices[-1] * scale)
            fine, fine_unknowns = coarse, coarse_unknowns
        else:
            more, coordinates = CompositeMultigrid._lattice_levels(
                fine, fine_unknowns, system, coarsest_unknowns
            )
            # every other node and the last one of each axis, level after level
            last = np.asarray(fine.hierarchy.base_shape, dtype=np.int64)
            maps = [np.arange(n + 1) for n in last]
            for matrix, lattice in zip(more, coordinates, strict=True):
                self._sources.append(matrix)
                maps = [m if m.size <= 2 else np.append(m[:-1:2], m[-1]) for m in maps]
                lattices.append(np.asarray(lattice, dtype=np.int64))
                points.append(
                    np.column_stack(
                        [m[c] for m, c in zip(maps, lattice.T, strict=True)]
                    )
                    * scale
                )
        self.num_levels = len(lattices)
        self.partition = Bisection(points[0], self._size)
        self._numbering = [
            _Numbering(self.partition.owner(p), self.comm) for p in points
        ]
        self._lattices = lattices
        # the first level that every rank holds whole
        self.num_distributed = 0
        while (
            self.num_distributed < self.num_levels - 1
            and lattices[self.num_distributed].shape[0] > self.gathered_unknowns
        ):
            self.num_distributed += 1
        gathered = self.num_distributed
        below = []
        for k in range(gathered, self.num_levels - 1):
            source = self._sources[k]
            below.append(prolongation(*source) if isinstance(source, tuple) else source)
        self._gathered = VCycle(
            below,
            lattices[gathered:],
            smoother="gauss-seidel",
            smoothing_steps=self.smoothing_steps,
            num_threads=self.num_threads,
        )
        #: Every level's interpolation rows on this rank and its rows of the restriction.
        self._prolongations = []
        self._restrictions = []
        #: This rank's orphans of the next level (`multigrid._orphans`), as own rows.
        self._orphans: list[np.ndarray] = []
        for k in range(gathered):
            here, there = self._numbering[k], self._numbering[k + 1]
            rows = self._interpolation(k, here.order[here.low : here.high])
            self._prolongations.append(rows)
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

    def _order_of_rows(self, system: LinearSystem) -> None:
        """How the system's rows and columns go to the numbers of the finest level."""
        numbering = self._numbering[0]
        serial = np.searchsorted(self._free, system.unknowns)
        #: The number of every unknown, in the order of the system's columns.
        self._columns = numbering.place[serial]
        counts = [system.rows.size]
        if self._size > 1:
            counts = self.comm.allgather(system.rows.size)
        ranks = np.repeat(np.arange(self._size), counts)
        starts = np.cumsum([0, *counts])
        there = numbering.owner[serial]
        own = np.arange(ranks.size) - starts[ranks]
        target = self._columns - numbering.offsets[there]
        self._num_rows = int(system.rows.size)
        self._to_parts = HostExchange(
            ranks, own, there, target, numbering.high - numbering.low, self.comm
        )
        self._from_parts = HostExchange(
            there, target, ranks, own, self._num_rows, self.comm
        )
        first = starts[self._rank]
        self._row_numbers = self._columns[first : first + self._num_rows]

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
        self.rtol = float(rtol)
        self.max_iterations = int(max_iterations)
        self.smoothing_steps = int(smoothing_steps)
        self.gathered_unknowns = int(gathered_unknowns)
        self.smoother = smoother
        self.initial_guess = initial_guess
        self.num_threads = (
            threads_per_rank(self.comm) if num_threads is None else int(num_threads)
        )
        nodes = system.nodes
        self._free = np.sort(np.asarray(system.unknowns))
        self._nodes = nodes
        self._volumes = (nodes.reduction.T @ nodes.volumes)[self._free]
        self.levels: list[_Level] = []
        self._operators: list[sparse.csr_matrix] = []
        self._stiffness: list[sparse.csr_matrix] | None = None
        self._reaction_maps: (
            list[tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]] | None
        ) = None
        self.iterations = 0
        self.residuals: list[float] = []
        self._build_levels(system, int(coarsest_unknowns))
        self.level_steps = [self.smoothing_steps] * self.num_distributed
        self._order_of_rows(system)
        self.update(system)

    # Operators -------------------------------------------------------------------#
    def _finest(self, matrix: sparse.csr_matrix) -> sparse.csr_matrix:
        """The own rows of the finest operator from the system's ``matrix``."""
        matrix = sparse.csr_matrix(matrix)
        renumbered = sparse.csr_matrix(
            (matrix.data, self._columns[matrix.indices], matrix.indptr),
            shape=matrix.shape,
        )
        return _rows_to_owners(
            self.comm, self._row_numbers, renumbered, self._numbering[0]
        )

    def _coarser(self, k: int, matrix: sparse.csr_matrix) -> sparse.csr_matrix:
        """The own rows of level ``k + 1``'s Galerkin operator, from level ``k``'s."""
        here, there = self._numbering[k], self._numbering[k + 1]
        near = self._near[k]
        if near is None or not (
            near[0] is matrix.indices or np.array_equal(near[0], matrix.indices)
        ):
            columns, compact = np.unique(matrix.indices, return_inverse=True)
            near = (
                matrix.indices,
                compact.ravel(),
                self._interpolation(k, here.order[columns]),
            )
            self._near[k] = near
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
        rows = np.arange(there.high - there.low)
        empty = np.asarray(own[rows, there.low + rows]).ravel() == 0.0
        if empty.any():
            ones = (np.ones(int(empty.sum())), (rows[empty], there.low + rows[empty]))
            own = sparse.csr_matrix(own + sparse.csr_matrix(ones, shape=own.shape))
            own.sum_duplicates()
        orphans = self._orphans[k]
        if orphans.size:
            columns = there.low + orphans
            extra = ORPHAN_DIAGONAL * np.asarray(own[orphans, columns]).ravel()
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
            rows = np.repeat(numbering.order, lengths)
            order = np.lexsort((numbering.order[columns], rows))
            counts = np.bincount(rows, minlength=numbering.size)
            self._gathered_pattern = (
                order,
                numbering.order[columns][order],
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
        for level in self.levels:
            level.free()
        self.levels = []
        gathered = self.num_distributed
        for k in range(max(gathered, 1)):
            numbering = self._numbering[k]
            used = []
            colours = None
            if k < gathered:
                if self.smoother == "gauss-seidel":
                    colours = _colours(
                        self.comm,
                        numbering,
                        operators[k],
                        self._lattices[k][numbering.order],
                    )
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
                columns = self._numbering[k + 1].order[up.indices]
                rows = np.arange(np.shape(down)[0])
            self._transfers.append(
                (
                    _Rows(up, level.order, columns),
                    _Rows(down, rows, level.places(down.indices)),
                )
            )
        numbering = self._numbering[gathered]
        self._part = np.zeros(numbering.high - numbering.low)
        self._whole = np.zeros(numbering.size)
        finest = self._numbering[0]
        own = finest.order[finest.low : finest.high][self.levels[0].order]
        self._own_volumes = self._volumes[own]

    def _take(self, operators: list[sparse.csr_matrix]) -> None:
        """Take the own rows of the finest levels' operators, and build the levels below."""
        gathered = self.num_distributed
        operators = operators[: gathered + 1]
        for k in range(len(operators) - 1, gathered):
            operators.append(self._coarser(k, operators[k]))
        old = self._operators
        same = len(old) == len(operators) and all(
            _same_pattern(a, b) for a, b in zip(old, operators, strict=True)
        )
        same = bool(self.comm.allreduce(same, op=MPI.LAND))
        self._operators = operators
        if same:
            for level, matrix in zip(self.levels, operators, strict=False):
                level.matrix.update(matrix)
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

    def _maps_of_reaction(
        self, stiffness: list[sparse.csr_matrix]
    ) -> list[tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]]:
        """The maps from a weight per node to the own values of the finest operators.

        One for the finest level and, if it is split, one for the next: the pattern, the
        map (`_galerkin_of_diagonal`) and the nodes it takes the weights of.
        """
        nodes = self._nodes
        transfer = sparse.csr_matrix(nodes.reduction[:, self._free])
        here = self._numbering[0]
        numbered = sparse.csr_matrix(
            (transfer.data, here.place[transfer.indices], transfer.indptr),
            shape=transfer.shape,
        )

        def map_of(
            chosen: np.ndarray, rows: sparse.csr_matrix, k: int
        ) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
            numbering = self._numbering[k]
            left = sparse.csr_matrix(rows[:, numbering.low : numbering.high])
            return (*_galerkin_of_diagonal(rows, stiffness[k], left), chosen)

        own = (numbered.indices >= here.low) & (numbered.indices < here.high)
        lines = np.repeat(np.arange(nodes.num_nodes), np.diff(numbered.indptr))
        chosen = np.unique(lines[own])
        maps = [map_of(chosen, sparse.csr_matrix(numbered[chosen]), 0)]
        if self.num_distributed:
            # each rank interpolates the nodes of its part, and sends each node's row to
            # the ranks of the coarse unknowns it reads
            parts = self.partition.owner(np.asarray(nodes.lattice, dtype=np.int64))
            chosen = np.flatnonzero(parts == self._rank)
            rows = sparse.csr_matrix(transfer[chosen])
            columns = np.unique(rows.indices)
            product = sparse.csr_matrix(
                sparse.csr_matrix(rows[:, columns]) @ self._interpolation(0, columns)
            )
            ranks = self._numbering[1].ranks_of(product.indices)
            lines = np.repeat(np.arange(chosen.size), np.diff(product.indptr))
            targets = [np.unique(lines[ranks == q]) for q in range(self._size)]
            chosen, rows = _exchange_rows(self.comm, chosen, product, targets)
            maps.append(map_of(chosen, rows, 1))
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
        return self._gathered.cycle(self._whole[numbering.place])

    # Solving -----------------------------------------------------------------------#
    def _fmg_guess(self, b: np.ndarray) -> np.ndarray:
        """A nested-iteration (FMG) initial guess for the own right-hand side ``b``.

        Restrict ``b`` through the split levels, solve the gathered levels, and
        prolongate back with one smooth on every level. Falls back to zero when
        no level is split (the gathered cycle is the whole preconditioner).
        """
        depth = self.num_distributed
        x = np.zeros_like(b)
        if depth == 0:
            return x
        finest = self.levels[0]
        finest.b[:] = b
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
            own[:] = 0.0
            self._transfers[k][0].apply(correction, own, 1.0, 1.0, self.num_threads)
            level.fill_x()
            level.smooth(self.level_steps[k], forward=False)
            if k > 0:
                level.fill_x()
            correction = level.x
        x[:] = finest.x[: finest.size]
        return x

    def _sum(self, values: Any) -> np.ndarray:
        """The sums of ``values`` over the ranks."""
        total = np.array(values, dtype=float)
        if self._size > 1:
            self.comm.Allreduce(MPI.IN_PLACE, total, op=MPI.SUM)
        return total

    def _cycle(self, b: np.ndarray) -> np.ndarray:
        """One V-cycle from zero for the own values ``b`` of the finest level."""
        finest = self.levels[0]
        depth, threads = self.num_distributed, self.num_threads
        if depth == 0:
            self._part[finest.order] = b
            numbering = self._numbering[0]
            own = numbering.order[numbering.low : numbering.high]
            return self._coarse_solution()[own[finest.order]]
        finest.b[:] = b
        for k in range(depth):
            level = self.levels[k]
            level.x[:] = 0.0
            level.smooth(self.level_steps[k], forward=True)
            residual = level.residual[: level.size]
            residual[:] = level.b
            level.matrix.apply(level.x, residual, 1.0, -1.0, threads)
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
        return finest.x[: finest.size].copy()

    def _product(self, x: np.ndarray) -> np.ndarray:
        """The operator's own rows times ``x`` (its own values)."""
        level = self.levels[0]
        level.residual[: level.size] = x
        level.fill_residual()
        out = np.zeros(level.size)
        level.matrix.apply(level.residual, out, 0.0, 1.0, self.num_threads)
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
        self, b: np.ndarray, reference: float, rtol: float
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """The starting guess of a Krylov solve (FMG or zero) and its residual."""
        if self.initial_guess == "fmg" and self.num_distributed:
            x = self._fmg_guess(b)
            residual = b - self._product(x)
            norm = float(np.sqrt(self._sum([residual @ residual])[0]))
            if norm <= rtol * reference:
                self.residuals.append(norm / reference)
                self.iterations = 1
                return x, None
            return x, residual
        return np.zeros_like(b), b.copy()

    def _conjugate_gradients(
        self,
        b: np.ndarray,
        reference: float,
        rtol: float,
        x: np.ndarray,
        residual: np.ndarray,
    ) -> np.ndarray:
        """Preconditioned CG from the initial guess ``x`` and residual ``b - A x``."""
        z = self._cycle(residual)
        direction = z.copy()
        (rz,) = self._sum([residual @ z])
        for _ in range(self.max_iterations):
            image = self._product(direction)
            (curvature,) = self._sum([direction @ image])
            alpha = rz / curvature
            x += alpha * direction
            residual -= alpha * image
            (rr,) = self._sum([residual @ residual])
            if self._converged(float(np.sqrt(rr)), reference, rtol):
                return x
            z = self._cycle(residual)
            (rz_next,) = self._sum([residual @ z])
            direction *= rz_next / rz
            direction += z
            rz = rz_next
        raise self._failed()

    def _gmres(
        self,
        b: np.ndarray,
        reference: float,
        rtol: float,
        x: np.ndarray,
        residual: np.ndarray,
    ) -> np.ndarray:
        """Right-preconditioned GMRES from ``x``, which stops on the true residual."""
        beta = float(np.sqrt(self._sum([residual @ residual])[0]))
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
                images[j] = self._cycle(basis[j])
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
        if b.shape != (self._num_rows,):
            error = (
                f"expected a right-hand side of this rank's {self._num_rows} rows, "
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
        numbering = self._numbering[0]
        whole = np.empty(numbering.size)
        self._all(self._by_number(x), numbering, whole)
        return whole[self._columns]

    def cycle(self, right_hand_side: np.ndarray) -> np.ndarray:
        """One V-cycle from zero for this rank's rows of the right-hand side; all unknowns."""
        with one_blas_thread():
            return self._everywhere(self._cycle(self._own(right_hand_side)))

    def _solve(self, right_hand_side: np.ndarray, rtol: float | None) -> np.ndarray:
        """The own values of the solution."""
        rtol = self.rtol if rtol is None else float(rtol)
        b = self._own(right_hand_side)
        self.residuals = []
        self.iterations = 0
        # one BLAS thread: the ranks (and their OpenMP threads) share the cores
        with one_blas_thread():
            if self.singular:
                b = b - self._sum([b.sum()])[0] / self._free.size
            reference = float(np.sqrt(self._sum([b @ b])[0]))
            if reference == 0.0:
                return np.zeros_like(b)
            start, residual = self._initial(b, reference, rtol)
            if residual is None:
                x = start
            else:
                krylov = self._conjugate_gradients if self.symmetric else self._gmres
                x = krylov(b, reference, rtol, start, residual)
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
    initial guess is FMG (``initial_guess="zero"`` to start from zero, never from the
    previous solution). ``num_threads`` are the OpenMP threads of each rank (default:
    `threads_per_rank`). It runs on the host.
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
        }

    def unsupported(self, system: LinearSystem) -> str | None:
        """What `MultigridBackend` cannot solve either (mapped patches)."""
        return MultigridBackend().unsupported(system)

    def setup(self, system: LinearSystem) -> DistributedMultigrid:
        """Split the system over the ranks."""
        return DistributedMultigrid(system, **self.options)

    def __repr__(self) -> str:
        """The backend and its options."""
        options = ", ".join(f"{key}={value!r}" for key, value in self.options.items())
        return f"DistributedMultigridBackend({options})"


BACKENDS[DistributedMultigridBackend.name] = DistributedMultigridBackend
