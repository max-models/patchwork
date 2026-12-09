r"""Geometric multigrid over a uniform grid split into blocks over the ranks.

`BlockPoisson` gives every rank the rows of its block of a uniform grid, in
the layout's numbering of the nodes. `BlockMultigrid` solves them without
PETSc and without an array larger than a block, on the host or (with CuPy)
on the device. Every level of the multigrid is split as the grid is:

* **A level** is a uniform lattice with the process grid of the layout: every
  rank holds the rows of its own nodes over all nodes (the layout's
  numbering). The product with them needs the values of the neighbours'
  nodes that the rows reach (the *ghosts*), which come with one
  `mpiarray.IndexPlan` exchange; the product itself is local.
* **The coarser level** takes about every other node along each axis
  (`coarser_shape`), owned by the rank whose block holds its position. $P$ is
  the linear interpolation from it (tensor product), nothing on a prescribed
  node; its operator is the Galerkin product $A_c = P^\top A P$: every rank
  computes the part of its own rows and sends the rows of other ranks' coarse
  nodes to them. Restriction sends the parts of the coarse residual of other
  ranks' nodes to them (one ``IndexPlan``), where a sparse sum adds them up;
  interpolation fetches the coarse ghosts.
* **The smoother** is Chebyshev iteration with Jacobi preconditioning on
  $[0.1, 1.1]\,\lambda_{\max}(D^{-1}A)$ (estimated by power iteration), as in
  `CompositeMultigrid`: it needs only products, so its result does not depend
  on the split and it reaches across the blocks at every level.
* **The coarsest level** (at most `COARSEST_NODES` nodes, or when a coarser
  one would leave a rank without nodes) is gathered on every rank and solved
  by LU.
* **The iteration** is conjugate gradients preconditioned by one V-cycle for a
  symmetric operator, BiCGStab for a non-symmetric one (embedded bodies),
  from the last solution; the dot products of one step are summed over the
  ranks together.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cunumpy as xp
import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg
import scope_profiler as sp
from maybempi import MPI
from methodcard import method
from mpiarray import IndexPlan

from patchwork._profiling import PROFILE_TAGS
from patchwork.solvers.backends import Backend, DeviceOperators, LinearSystem

#: The coarsest level of the V-cycle has at most this many nodes (gathered, LU).
COARSEST_NODES = 4096

#: Power iterations for the largest eigenvalue of the Jacobi-preconditioned operator.
POWER_ITERATIONS = 15


def _starts(cuts: Sequence[Sequence[int]], process_grid: Sequence[int]) -> np.ndarray:
    """The first row of every block (row-major over the process grid) and the total."""
    sizes = np.ones((), dtype=np.int64)
    for axis_cuts in cuts:
        sizes = np.multiply.outer(sizes, np.diff(np.asarray(axis_cuts, dtype=np.int64)))
    flat = sizes.ravel()
    del process_grid  # the shape of ``sizes``
    return np.concatenate(([0], np.cumsum(flat))).astype(np.int64)


def layout_rows(
    index: np.ndarray, cuts: Sequence[Sequence[int]], process_grid: Sequence[int]
) -> np.ndarray:
    """The row of every grid node ``index`` ``(k, ndim)`` in the layout's numbering.

    Rank after rank (row-major over ``process_grid``), C order inside a block;
    ``cuts`` are the layout's cut points along every axis (`mpiarray.Layout.bounds`).
    Computed for the given nodes only, without an array of the whole grid.
    """
    ndim = len(cuts)
    bounds = [np.asarray(c, dtype=np.int64) for c in cuts]
    coordinate = [
        np.searchsorted(bounds[axis], index[:, axis], side="right") - 1
        for axis in range(ndim)
    ]
    lengths = [np.diff(c) for c in bounds]
    starts = _starts(cuts, process_grid)[:-1].reshape(tuple(process_grid))
    row = starts[tuple(coordinate)]
    inner = np.zeros(index.shape[0], dtype=np.int64)
    for axis in range(ndim):
        offset = index[:, axis] - bounds[axis][coordinate[axis]]
        inner = inner * lengths[axis][coordinate[axis]] + offset
    return row + inner


def layout_index(
    rows: np.ndarray, cuts: Sequence[Sequence[int]], process_grid: Sequence[int]
) -> np.ndarray:
    """The grid index ``(k, ndim)`` of every row number: the inverse of `layout_rows`."""
    ndim = len(cuts)
    bounds = [np.asarray(c, dtype=np.int64) for c in cuts]
    lengths = [np.diff(c) for c in bounds]
    starts = _starts(cuts, process_grid)
    rows = np.asarray(rows, dtype=np.int64)
    block = np.searchsorted(starts, rows, side="right") - 1
    coordinate = np.unravel_index(block, tuple(process_grid))
    inner = rows - starts[block]
    index = np.empty((rows.size, ndim), dtype=np.int64)
    for axis in range(ndim - 1, -1, -1):
        length = lengths[axis][coordinate[axis]]
        index[:, axis] = bounds[axis][coordinate[axis]] + inner % length
        inner = inner // length
    return index


def _position(index: Any, n: int, m: int, periodic: bool) -> Any:
    """The position of fine node ``index`` in units of the coarse spacing (``m`` nodes)."""
    if periodic:
        return np.asarray(index, dtype=float) * m / n
    return np.asarray(index, dtype=float) * (m - 1) / (n - 1)


def coarser_shape(shape: Sequence[int], periodic: Sequence[bool]) -> tuple[int, ...]:
    """About every other node along each axis: ``(n + 1) // 2``, at least three."""
    return tuple(
        n if n <= 3 else (n // 2 if p and n % 2 == 0 else (n + 1) // 2)
        for n, p in zip(shape, periodic, strict=True)
    )


def coarser_cuts(
    cuts: Sequence[Sequence[int]],
    shape: Sequence[int],
    coarse: Sequence[int],
    periodic: Sequence[bool],
) -> list[list[int]] | None:
    """The cuts of the coarser lattice: a coarse node goes to the block of its position.

    ``None`` if a block would get no coarse node along an axis.
    """
    result = []
    for axis_cuts, n, m, p in zip(cuts, shape, coarse, periodic, strict=True):
        if m == n:
            result.append([int(c) for c in axis_cuts])
            continue
        scale = m / n if p else (m - 1) / (n - 1)
        inner = [int(np.ceil(c * scale - 1e-9)) for c in axis_cuts[1:-1]]
        new = [0, *inner, m]
        if any(b <= a for a, b in zip(new[:-1], new[1:], strict=True)):
            return None
        result.append(new)
    return result


def interpolation(
    index: np.ndarray,
    shape: Sequence[int],
    coarse: Sequence[int],
    periodic: Sequence[bool],
) -> sparse.csr_matrix:
    """The rows of $P$ (tensor linear interpolation) for the fine nodes ``index``.

    The columns are the coarse nodes in C order over ``coarse``.
    """
    count = index.shape[0]
    columns = np.zeros((count, 1), dtype=np.int64)
    weights = np.ones((count, 1))
    for axis, (n, m, p) in enumerate(zip(shape, coarse, periodic, strict=True)):
        if m == n:
            left = index[:, axis].astype(np.int64)
            columns = columns * m + left[:, None]
            continue
        position = _position(index[:, axis], n, m, p)
        left = np.floor(position + 1e-12).astype(np.int64)
        if not p:
            left = np.minimum(left, m - 2)
        weight = 1.0 - (position - left)
        right = (left + 1) % m if p else left + 1
        left = left % m if p else left
        columns = np.concatenate(
            (columns * m + left[:, None], columns * m + right[:, None]), axis=1
        )
        weights = np.concatenate(
            (weights * weight[:, None], weights * (1.0 - weight)[:, None]), axis=1
        )
    matrix = sparse.csr_matrix(
        (
            weights.ravel(),
            (np.repeat(np.arange(count), weights.shape[1]), columns.ravel()),
        ),
        shape=(count, int(np.prod(coarse))),
    )
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    return matrix


def _plan(
    source_rank: np.ndarray,
    source_index: np.ndarray,
    target_rank: np.ndarray,
    target_index: np.ndarray,
    comm: Any,
    *,
    collect: bool = False,
) -> tuple[IndexPlan, np.ndarray]:
    """An `IndexPlan` of rows that one side of each knows; one ``alltoall`` tells the other.

    With ``collect`` the rows this rank receives go to places of their own,
    one after the other (a target may come from several ranks); the second
    result is the target index of every place. A sum over them replaces the
    plan's ``"add"`` mode, which needs ``add.at`` (not in cunumpy's CuPy
    namespace).
    """
    size, rank = comm.Get_size(), comm.Get_rank()
    other = np.where(source_rank == rank, target_rank, source_rank)
    columns = (source_rank, source_index, target_rank, target_index)
    known = [tuple(c[other == q] for c in columns) for q in range(size)]
    told = comm.alltoall(known) if size > 1 else known
    rows: list[tuple] = []
    received: list[np.ndarray] = []
    count = 0
    for q in range(size):
        if q == rank:
            rows.append(known[q])
            continue
        theirs = told[q]
        if collect:  # the rows from rank q, at the next places
            received.append(theirs[3])
            places = count + np.arange(theirs[3].size, dtype=np.int64)
            count += theirs[3].size
            theirs = (theirs[0], theirs[1], theirs[2], places)
        # the rows of the lower rank first, on both sides
        rows.extend((known[q], theirs) if rank < q else (theirs, known[q]))
    stacked = [
        np.concatenate([np.zeros(0, dtype=np.int64), *(r[k] for r in rows)])
        for k in range(4)
    ]
    zeros = np.zeros(stacked[0].size, dtype=np.int64)
    plan = IndexPlan(
        stacked[0], zeros, stacked[1], stacked[2], zeros, stacked[3], comm=comm
    )
    return plan, np.concatenate([np.zeros(0, dtype=np.int64), *received])


class _Rows:
    """A rank's rows over all nodes (global columns): the product with ghosts.

    The vector of the rows' columns holds the rank's own nodes first, then the
    ghosts (sorted by row number).
    """

    def __init__(
        self, matrix: sparse.csr_matrix, starts: np.ndarray, comm: Any
    ) -> None:
        rank = comm.Get_rank()
        offset, stop = int(starts[rank]), int(starts[rank + 1])
        local = stop - offset
        csr = sparse.csr_matrix(matrix)
        columns = np.unique(csr.indices)
        mine = (columns >= offset) & (columns < stop)
        self.ghosts = columns[~mine]
        position = np.empty(columns.size, dtype=np.int64)
        position[mine] = columns[mine] - offset
        position[~mine] = local + np.arange(self.ghosts.size)
        compressed = position[np.searchsorted(columns, csr.indices)]
        self.matrix = sparse.csr_matrix(
            (csr.data, compressed, csr.indptr), shape=(local, local + self.ghosts.size)
        )
        self.local = local
        self.diagonal = np.asarray(self.matrix[:, :local].diagonal(), dtype=float)
        owner = np.searchsorted(starts, self.ghosts, side="right") - 1
        self._fill, _ = _plan(
            owner,
            self.ghosts - starts[owner],
            np.full(self.ghosts.size, rank),
            local + np.arange(self.ghosts.size),
            comm,
        )
        self._device = DeviceOperators()

    def extended(self, x: Any) -> Any:
        """``x`` (the own nodes) followed by the ghosts' values."""
        module = xp.get_array_module(x)
        result = module.empty(int(np.shape(self.matrix)[1]), dtype=float)
        result[: self.local] = x
        self._fill.execute([result], [result])
        return result

    def product(self, x: Any) -> Any:
        """$A x$ on the rank's rows."""
        extended = self.extended(x)
        if xp.is_gpu(x):
            return self._device.product("matrix", self.matrix, extended)
        return self.matrix @ extended


class _Level:
    """One level: its rows, its lattice and block, its smoother; the transfer to the next."""

    def __init__(
        self,
        matrix: sparse.csr_matrix,
        *,
        shape: Sequence[int],
        cuts: Sequence[Sequence[int]],
        periodic: Sequence[bool],
        process_grid: Sequence[int],
        coordinate: Sequence[int],
        comm: Any,
        active: np.ndarray | None = None,
    ) -> None:
        self.shape = tuple(int(n) for n in shape)
        self.cuts = [list(c) for c in cuts]
        self.periodic = tuple(bool(p) for p in periodic)
        self.process_grid = tuple(process_grid)
        self.coordinate = tuple(coordinate)
        self.comm = comm
        self.starts = _starts(self.cuts, self.process_grid)
        self.rows = _Rows(matrix, self.starts, comm)
        rank = comm.Get_rank()
        self.offset = int(self.starts[rank])
        # nodes a coarse correction may change (not the prescribed ones)
        self.active = np.ones(self.rows.local, dtype=bool) if active is None else active
        self.inverse_diagonal = 1.0 / self.rows.diagonal
        self.lower = self.upper = 0.0
        self._device = DeviceOperators()

    @property
    def num_nodes(self) -> int:
        """The nodes of the level over all ranks."""
        return int(self.starts[-1])

    def own_index(self) -> np.ndarray:
        """The lattice index of this rank's nodes, in the order of its rows."""
        ranges = [
            np.arange(self.cuts[a][c], self.cuts[a][c + 1])
            for a, c in enumerate(self.coordinate)
        ]
        grid = np.meshgrid(*ranges, indexing="ij")
        return np.stack([g.ravel() for g in grid], axis=1).astype(np.int64)

    def estimate(self, total: Any, device: bool) -> None:
        """The Chebyshev interval from the largest eigenvalue of $D^{-1}A$ (power iteration)."""
        rng = np.random.default_rng(1 + self.comm.Get_rank())
        vector = rng.standard_normal(self.rows.local)
        if device:
            vector = xp.to_cupy(vector)
        largest = 1.0
        for _ in range(POWER_ITERATIONS):
            (norm,) = total(vector @ vector)
            vector = vector / np.sqrt(norm)
            inverse = self.inverse_diagonal
            if device:
                inverse = self._device.array("inverse_diagonal", inverse)
            vector = inverse * self.rows.product(vector)
            (norm,) = total(vector @ vector)
            largest = float(np.sqrt(norm))
        self.lower, self.upper = 0.1 * largest, 1.1 * largest

    def coarsen(self) -> _Level | None:
        """The coarser level and the transfers to it; ``None`` if there is none."""
        coarse = coarser_shape(self.shape, self.periodic)
        if coarse == self.shape:
            return None
        cuts = coarser_cuts(self.cuts, self.shape, coarse, self.periodic)
        if cuts is None:
            return None
        comm = self.comm
        rank = comm.Get_rank()
        index = np.concatenate(
            (
                self.own_index(),
                layout_index(self.rows.ghosts, self.cuts, self.process_grid),
            )
        )
        # the coarse columns in the coarse layout's numbering
        flat = interpolation(index, self.shape, coarse, self.periodic).tocoo()
        numbers = layout_rows(
            np.stack(np.unravel_index(flat.col, coarse), axis=1),
            cuts,
            self.process_grid,
        )
        starts = _starts(cuts, self.process_grid)
        keep = np.concatenate(
            (self.active, np.ones(index.shape[0] - self.rows.local, dtype=bool))
        )
        chosen = keep[flat.row]
        prolongation = sparse.csr_matrix(
            (flat.data[chosen], (flat.row[chosen], numbers[chosen])),
            shape=(index.shape[0], int(starts[-1])),
        )
        own = sparse.csr_matrix(prolongation[: self.rows.local])
        # this rank's part of P^T A P, its rows sent to their owners
        part = sparse.coo_matrix(own.T @ (self.rows.matrix @ prolongation))
        owner = np.searchsorted(starts, part.row, side="right") - 1
        pieces = [
            (part.row[owner == q], part.col[owner == q], part.data[owner == q])
            for q in range(comm.Get_size())
        ]
        received = comm.alltoall(pieces) if comm.Get_size() > 1 else pieces
        offset, local = int(starts[rank]), int(starts[rank + 1] - starts[rank])
        rows = np.concatenate([np.zeros(0, dtype=np.int64), *(p[0] for p in received)])
        matrix = sparse.csr_matrix(
            (
                np.concatenate([np.zeros(0), *(p[2] for p in received)]),
                (
                    rows - offset,
                    np.concatenate(
                        [np.zeros(0, dtype=np.int64), *(p[1] for p in received)]
                    ),
                ),
            ),
            shape=(local, int(starts[-1])),
        )
        matrix.sum_duplicates()
        # a coarse node without a fine equation near it: a unit row, never changed
        empty = np.asarray(matrix[:, offset : offset + local].diagonal()) == 0.0
        if empty.any():
            matrix = sparse.csr_matrix(
                matrix
                + sparse.csr_matrix(
                    (
                        np.ones(int(empty.sum())),
                        (np.nonzero(empty)[0], offset + np.nonzero(empty)[0]),
                    ),
                    shape=matrix.shape,
                )
            )
        level = _Level(
            matrix,
            shape=coarse,
            cuts=cuts,
            periodic=self.periodic,
            process_grid=self.process_grid,
            coordinate=self.coordinate,
            comm=comm,
            active=~empty,
        )
        # P on this rank's fine nodes, its columns the coarse level's own nodes
        # and the coarse nodes of other ranks next to them
        columns = np.unique(own.indices)
        mine = (columns >= offset) & (columns < offset + local)
        remote = columns[~mine]
        position = np.empty(columns.size, dtype=np.int64)
        position[mine] = columns[mine] - offset
        position[~mine] = local + np.arange(remote.size)
        self.prolongation = sparse.csr_matrix(
            (own.data, position[np.searchsorted(columns, own.indices)], own.indptr),
            shape=(self.rows.local, local + remote.size),
        )
        self.restriction = sparse.csr_matrix(self.prolongation.T)
        remote_owner = np.searchsorted(starts, remote, side="right") - 1
        places = local + np.arange(remote.size)
        self._coarse_local = local
        self._fetch, _ = _plan(
            remote_owner,
            remote - starts[remote_owner],
            np.full(remote.size, rank),
            places,
            comm,
        )
        # the parts other ranks send of this rank's coarse nodes, then their sum
        self._send_parts, targets = _plan(
            np.full(remote.size, rank),
            places,
            remote_owner,
            remote - starts[remote_owner],
            comm,
            collect=True,
        )
        self._incoming = int(targets.size)
        self._sum_parts = sparse.csr_matrix(
            (np.ones(targets.size), (targets, np.arange(targets.size))),
            shape=(local, targets.size),
        )
        return level

    def restrict(self, residual: Any) -> Any:
        r"""$P^\top r$ on the coarse level's own nodes (the other ranks' parts added)."""
        if xp.is_gpu(residual):
            parts = self._device.product("restriction", self.restriction, residual)
        else:
            parts = self.restriction @ residual
        module = xp.get_array_module(parts)
        incoming = module.empty(self._incoming, dtype=float)
        self._send_parts.execute([parts], [incoming])
        coarse = parts[: self._coarse_local]
        if not self._incoming:
            return coarse.copy()
        if xp.is_gpu(parts):
            return coarse + self._device.product("sum", self._sum_parts, incoming)
        return coarse + self._sum_parts @ incoming

    def interpolate(self, coarse: Any) -> Any:
        """$P x_c$ on this rank's nodes."""
        module = xp.get_array_module(coarse)
        extended = module.empty(int(np.shape(self.prolongation)[1]), dtype=float)
        extended[: self._coarse_local] = coarse
        self._fetch.execute([extended], [extended])
        if xp.is_gpu(coarse):
            return self._device.product("prolongation", self.prolongation, extended)
        return self.prolongation @ extended

    def smooth(self, x: Any, b: Any, steps: int, zero: bool = False) -> Any:
        """``steps`` Chebyshev iterations on $A x = b$ from ``x`` (from zero if ``zero``)."""
        inverse = self.inverse_diagonal
        if xp.is_gpu(b):
            inverse = self._device.array("inverse_diagonal", inverse)
        theta = 0.5 * (self.upper + self.lower)
        delta = 0.5 * (self.upper - self.lower)
        sigma = theta / delta
        rho = 1.0 / sigma
        residual = b if zero else b - self.rows.product(x)
        step = inverse * residual / theta
        for k in range(steps):
            x = step.copy() if zero and k == 0 else x + step
            if k == steps - 1:
                break
            residual = residual - self.rows.product(step)
            rho_next = 1.0 / (2.0 * sigma - rho)
            step = rho_next * rho * step + 2.0 * rho_next / delta * inverse * residual
            rho = rho_next
        return x


class _Coarsest:
    """The coarsest level gathered on every rank and factorized."""

    def __init__(self, level: _Level) -> None:
        comm = level.comm
        coo = level.rows.matrix.tocoo()
        columns = np.concatenate(
            (np.arange(level.rows.local) + level.offset, level.rows.ghosts)
        )
        pieces = comm.allgather((coo.row + level.offset, columns[coo.col], coo.data))
        size = level.num_nodes
        matrix = sparse.csc_matrix(
            (
                np.concatenate([p[2] for p in pieces]),
                (
                    np.concatenate([p[0] for p in pieces]),
                    np.concatenate([p[1] for p in pieces]),
                ),
            ),
            shape=(size, size),
        )
        self._factor = scipy.sparse.linalg.splu(matrix)
        self._level = level

    def solve(self, b: Any) -> Any:
        """The coarsest solution on this rank's nodes."""
        level = self._level
        host = np.ascontiguousarray(xp.to_numpy(b), dtype=float)
        whole = np.concatenate(level.comm.allgather(host))
        x = self._factor.solve(whole)[level.offset : level.offset + level.rows.local]
        return xp.to_cupy(x) if xp.is_gpu(b) else x


@method(
    equations={
        "levels": r"\text{lattices of about every other node, split as the grid; } A_{k+1} = P_k^\top A_k P_k",
        "cycle": r"\text{V-cycle: Chebyshev/Jacobi smoothing on } [0.1, 1.1]\,\lambda_{\max}(D^{-1}A),\ \text{LU of the gathered coarsest level}",
        "iteration": r"\text{CG (BiCGStab if } A \ne A^\top\text{) from the last solution, } \|r\| \le \texttt{rtol}\,\|b\|",
    },
    assumptions=(
        "a uniform grid split into blocks (an mpiarray layout); the rows reach the next nodes only",
        "a level is coarsened while every block keeps a node along every axis and it has more than COARSEST_NODES nodes",
        "every vector the size of a block; on the device with CuPy (the coarsest solve on the host)",
        "point (Jacobi) smoothing: strong anisotropy slows it down",
    ),
    references=(
        "W. L. Briggs, V. E. Henson and S. F. McCormick, A Multigrid Tutorial, 2nd ed., SIAM (2000)",
        "[Adams, Brezina, Hu and Tuminaro, J. Comput. Phys. 188, 593 (2003)](https://doi.org/10.1016/S0021-9991(03)00194-3): Chebyshev smoothers",
    ),
)
class BlockMultigrid:
    """Solve the rows of a split grid by multigrid-preconditioned CG or BiCGStab (see the module).

    ``matrix`` holds this rank's rows over all nodes in the layout's numbering
    (`BlockPoisson.matrix`); ``equation`` tells which rows are equations (the
    others are a multiple of the identity: no correction changes them).
    ``shape``, ``periodic``, ``cuts`` and ``process_grid`` are the layout's.

    It works on the device that is active when it is built (`device`: CuPy
    with cunumpy's GPU backend, else NumPy).

    Attributes:
        device: Whether the solver works on the GPU.
        levels: The levels, the finest first (the last is the gathered coarsest).
        iterations: The Krylov iterations of the last solve.
        residuals: The relative residual after each iteration of the last solve.
    """

    def _sum(self, *values: Any) -> np.ndarray:
        """The sums over the ranks of ``values`` (one message)."""
        total = np.asarray([float(v) for v in values])
        if self._comm.Get_size() > 1:
            self._comm.Allreduce(MPI.IN_PLACE, total, op=MPI.SUM)
        return total

    def __init__(
        self,
        matrix: sparse.csr_matrix,
        *,
        equation: np.ndarray,
        shape: Sequence[int],
        periodic: Sequence[bool],
        cuts: Sequence[Sequence[int]],
        process_grid: Sequence[int],
        comm: Any,
        symmetric: bool = True,
        rtol: float = 1.0e-10,
        max_iterations: int = 200,
        smoothing_steps: int = 2,
        coarsest_nodes: int = COARSEST_NODES,
    ) -> None:
        """Build the levels, their smoothers and the coarsest factorization."""
        self._comm = comm
        self.symmetric = bool(symmetric)
        self.rtol = float(rtol)
        self.max_iterations = int(max_iterations)
        self.smoothing_steps = int(smoothing_steps)
        self.iterations = 0
        self.residuals: list[float] = []
        self._last: Any = None
        # the exchanges' indices are on the device that is active now (IndexPlan):
        # the solver works there, a source from the other side is copied
        self.device = bool(xp.is_gpu(xp.zeros(1)))
        rank = comm.Get_rank()
        coordinate = np.unravel_index(rank, tuple(process_grid))
        level = _Level(
            matrix,
            shape=shape,
            cuts=cuts,
            periodic=periodic,
            process_grid=process_grid,
            coordinate=[int(c) for c in coordinate],
            comm=comm,
            active=np.asarray(equation, dtype=bool),
        )
        self.levels = [level]
        while level.num_nodes > coarsest_nodes:
            coarser = level.coarsen()
            if coarser is None:
                break
            level = coarser
            self.levels.append(level)
        for level in self.levels[:-1]:
            level.estimate(self._sum, self.device)
        self._coarsest = _Coarsest(self.levels[-1])

    def _cycle(self, depth: int, b: Any) -> Any:
        """A V-cycle from level ``depth`` on $A x = b$ from zero."""
        if depth == len(self.levels) - 1:
            return self._coarsest.solve(b)
        level = self.levels[depth]
        steps = self.smoothing_steps
        x = level.smooth(None, b, steps, zero=True)
        residual = b - level.rows.product(x)
        x = x + level.interpolate(self._cycle(depth + 1, level.restrict(residual)))
        return level.smooth(x, b, steps)

    def precondition(self, residual: Any) -> Any:
        """One V-cycle: $M^{-1} r$."""
        return self._cycle(0, residual)

    def product(self, x: Any) -> Any:
        """$A x$ on this rank's rows."""
        return self.levels[0].rows.product(x)

    def _converged(self, iteration: int, norm: float, reference: float) -> bool:
        """Note the relative residual; whether it is below ``rtol``."""
        relative = norm / reference
        self.residuals.append(relative)
        self.iterations = iteration
        return relative <= self.rtol

    def _failed(self) -> RuntimeError:
        return RuntimeError(
            f"the block multigrid solve did not converge in {self.max_iterations} "
            f"iterations (relative residual {self.residuals[-1]:.2e})"
        )

    def _conjugate_gradients(self, b: Any, x: Any, reference: float) -> Any:
        """Preconditioned CG from ``x``."""
        residual = b - self.product(x)
        z = self.precondition(residual)
        direction = z.copy()
        rr, rz = self._sum(residual @ residual, residual @ z)
        if self._converged(0, float(np.sqrt(rr)), reference):
            return x
        for iteration in range(1, self.max_iterations + 1):
            image = self.product(direction)
            (curvature,) = self._sum(direction @ image)
            alpha = rz / curvature
            x += alpha * direction
            residual -= alpha * image
            z = self.precondition(residual)
            rr, rz_next = self._sum(residual @ residual, residual @ z)
            if self._converged(iteration, float(np.sqrt(rr)), reference):
                return x
            direction = z + (rz_next / rz) * direction
            rz = rz_next
        raise self._failed()

    def _bicgstab(self, b: Any, x: Any, reference: float) -> Any:
        """Right-preconditioned BiCGStab from ``x``."""
        module = xp.get_array_module(b)
        residual = b - self.product(x)
        (rr,) = self._sum(residual @ residual)
        if self._converged(0, float(np.sqrt(rr)), reference):
            return x
        shadow = residual.copy()
        rho = alpha = omega = 1.0
        direction = module.zeros_like(b)
        image = module.zeros_like(b)
        for iteration in range(1, self.max_iterations + 1):
            (rho_next,) = self._sum(shadow @ residual)
            beta = (rho_next / rho) * (alpha / omega)
            rho = rho_next
            direction = residual + beta * (direction - omega * image)
            preconditioned = self.precondition(direction)
            image = self.product(preconditioned)
            (projection,) = self._sum(shadow @ image)
            alpha = rho / projection
            half = residual - alpha * image
            corrected = self.precondition(half)
            step = self.product(corrected)
            ts, tt = self._sum(step @ half, step @ step)
            omega = ts / tt if tt > 0.0 else 0.0
            x += alpha * preconditioned + omega * corrected
            residual = half - omega * step
            (rr,) = self._sum(residual @ residual)
            if self._converged(iteration, float(np.sqrt(rr)), reference):
                return x
            if omega == 0.0:
                break
        raise self._failed()

    @sp.profile("patchwork.block_multigrid_solve", tags=PROFILE_TAGS)
    def solve_local(self, right_hand_side: Any) -> Any:
        """This rank's part of the solution for its part of the right-hand side. Collective.

        The iteration starts from the last solution, as PETSc's does: the
        field of the next time step is close to the last one. It runs on the
        device the solver was built on (`device`); a right-hand side on the
        other gets its solution there, through two copies.
        """
        if xp.is_gpu(right_hand_side) != self.device:
            copy = xp.to_cupy if self.device else xp.to_numpy
            back = xp.to_numpy if self.device else xp.to_cupy
            return back(self.solve_local(copy(right_hand_side)))
        module = xp.get_array_module(right_hand_side)
        b = module.asarray(right_hand_side, dtype=float)
        (bb,) = self._sum(b @ b)
        self.residuals = []
        self.iterations = 0
        if bb == 0.0:
            self._last = None
            return module.zeros_like(b)
        reference = float(np.sqrt(bb))
        x = module.zeros_like(b) if self._last is None else self._last.copy()
        if self.symmetric:
            x = self._conjugate_gradients(b, x, reference)
        else:
            x = self._bicgstab(b, x, reference)
        self._last = x.copy()
        return x


class BlockMultigridBackend(Backend):
    """`BlockMultigrid` for `BlockPoisson`: a split grid without PETSc, also on the GPU.

    Only for `BlockPoisson` (its ``backend``): a `NodalPoisson` takes
    `MultigridBackend`.
    """

    name = "block-multigrid"
    device = True

    def __init__(
        self,
        rtol: float = 1.0e-10,
        max_iterations: int = 200,
        smoothing_steps: int = 2,
        coarsest_nodes: int = COARSEST_NODES,
    ) -> None:
        """The options of `BlockMultigrid`."""
        self.options: dict[str, Any] = {
            "rtol": rtol,
            "max_iterations": max_iterations,
            "smoothing_steps": smoothing_steps,
            "coarsest_nodes": coarsest_nodes,
        }

    def unsupported(self, system: LinearSystem) -> str | None:
        """Every `NodalPoisson` system: this backend solves a `BlockPoisson`."""
        return "BlockMultigridBackend solves a BlockPoisson, not a NodalPoisson"

    def setup(self, system: LinearSystem) -> Any:
        """Not for a `NodalPoisson`."""
        raise ValueError(self.unsupported(system))

    def __repr__(self) -> str:
        """The backend and its options."""
        options = ", ".join(f"{key}={value!r}" for key, value in self.options.items())
        return f"BlockMultigridBackend({options})"
