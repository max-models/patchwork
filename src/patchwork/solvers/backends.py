r"""Solver backends: one assembled composite operator, solved in different ways.

A composite solve (`NodalPoisson`) assembles its operator
once, as a `LinearSystem`: the rows of the unknowns, the mesh they live
on and the conditions they were assembled with. A backend turns that system
into a solver whose ``solve(right_hand_side)`` returns the unknowns. Every
backend solves the same operator, so on a problem that two of them support they
give the same answer to round-off (or to the tolerance of an iterative one).

``backend=`` of a solve takes a backend or its name:

- ``"lu"`` (`LUBackend`): a direct LU factorization, on every rank
  (LAPACK's for the tridiagonal operator of a line, SuperLU otherwise). Any
  mesh, any conditions, embedded bodies; not a singular operator.
- ``"petsc"`` (`PetscBackend`): the rows distributed over the ranks, a
  PETSc Krylov method with algebraic multigrid (needs petsc4py).
- ``"fft"`` (`FFTBackend`): fast transforms on a uniform mesh (a
  hierarchy of one level that fills its box), every
  axis periodic or with the same kind of condition, Dirichlet or Neumann, on
  both of its faces. Also the singular operators: all axes periodic or Neumann.
  Embedded bodies (2D, 3D, a Dirichlet axis) by a correction of the rows next to
  them (`CapacitanceSolver`): two transforms and a small dense solve.
- ``"auto"`` (`AutoBackend`): the tridiagonal LU on a line, the FFT
  where it applies (with bodies on boxes of more than `AUTO_LU_UNKNOWNS`
  unknowns), the LU on a refined mesh up to `AUTO_LU_UNKNOWNS` unknowns, else
  the matrix-free stencil multigrid of ``"multigrid"`` on one rank of a refined
  Cartesian mesh, and ``"distributed-multigrid"`` otherwise, on mapped patches too.
  With ``mass="centered"`` it is
  the LU for a strongly anisotropic coefficient, else PETSc; on several ranks in 2D
  PETSc with an LU of the whole matrix on every rank, and in 3D PETSc's algebraic
  multigrid at any ratio.
- ``"amg"`` (`AMGBackend`): algebraic multigrid (pyamg's classical Ruge--Stueben
  hierarchy) preconditioning CG for a symmetric operator and GMRES otherwise, on every
  rank; the preconditioner can be kept and reused for nearby operators (`AMGSolver`).
  Any mesh, conditions and embedded bodies; not a singular operator. Needs pyamg.
- ``"multigrid"`` (`patchwork.solvers.multigrid.MultigridBackend`): geometric
  multigrid over the refinement levels and a coarsened base level, preconditioning
  CG, on every rank. Any mesh and conditions, also the singular operators;
  the preconditioner of a variable-coefficient operator (`NodalPoisson.set_coefficient`).
- ``"distributed-multigrid"``
  (`patchwork.solvers.distributed_multigrid.DistributedMultigridBackend`): the same
  multigrid with its rows split over the ranks, without PETSc.

A backend states what it cannot solve (`Backend.unsupported`), and the
solve refuses such a system with that reason. A new backend subclasses
`Backend`.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

import cunumpy as xp
import numpy as np
import scipy
import scipy.sparse as sparse
import scipy.sparse.linalg
from methodcard import method
from threadpoolctl import ThreadpoolController

if TYPE_CHECKING:
    from patchwork.spaces.boundaries import Dirichlet, Neumann
    from patchwork.spaces.nodes import CompositeNodes


def coordinate_form(
    matrix: sparse.spmatrix,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rows, columns and values of the stored entries of ``matrix``."""
    csr = sparse.csr_matrix(matrix)
    num_rows = csr.indptr.size - 1
    rows = np.repeat(np.arange(num_rows, dtype=np.int64), np.diff(csr.indptr))
    return rows, csr.indices.astype(np.int64), np.asarray(csr.data, dtype=float)


class DeviceOperators:
    """A solver's host arrays and sparse matrices on the device, each copied once.

    ``array(key, host)`` is the device copy of ``host``; ``product(key,
    matrix, x)`` is ``matrix @ x`` for a CuPy ``x``, a segment sum over the
    stored entries. A copy is made again only when the host array or matrix
    under ``key`` is a new object (the owner rebuilt it), as
    `cunumpy.memory.DeviceCopies` keeps them.
    """

    def __init__(self) -> None:
        """No copies yet."""
        self._copies = xp.memory.DeviceCopies()
        self._forms: dict[Any, list[Any]] = {}

    def array(self, key: Any, host: Any) -> Any:
        """The device copy of ``host`` (an array or a tuple of them) kept under ``key``."""
        return self._copies.get(key, host)

    def product(self, key: Any, matrix: sparse.spmatrix, x: Any) -> Any:
        """``matrix @ x`` on the device, ``x`` a CuPy vector."""
        entry = self._forms.get(key)
        if entry is None or entry[0] is not matrix:
            form = coordinate_form(matrix)
            # one stored entry in every row (a uniform grid's load): nothing to sum
            single = np.array_equal(form[0], np.arange(np.shape(matrix)[0]))
            entry = [matrix, form, None, single]
            self._forms[key] = entry
        rows, columns, values = self._copies.get(key, entry[1])
        if entry[3]:
            return values * x[columns]
        if entry[2] is None:  # the summation plan of the rows, made on the device once
            entry[2] = xp.algorithms.SegmentPlan(rows, int(np.shape(matrix)[0]))
        return entry[2].sum(values * x[columns])


class Solver(Protocol):
    """What `Backend.setup` returns: a solver of one system."""

    def solve(self, right_hand_side: np.ndarray) -> np.ndarray:
        """The unknowns for this rank's rows of the right-hand side, on every rank."""
        ...


@dataclass(frozen=True)
class LinearSystem:
    """An assembled composite operator, as a backend receives it.

    Attributes:
        matrix: This rank's rows of the operator over the columns of the
            unknowns: all rows unless the backend is distributed.
        unknowns: Node numbers of the columns, in their order.
        rows: Node numbers of this rank's rows.
        nodes: The `CompositeNodes` of the mesh.
        faces: The condition of every part of the boundary (as
            `NodalPoisson` keeps them, with ``"inner"``).
        bodies: The number of embedded bodies.
        singular: Whether nothing fixes the potential (no Dirichlet face, no
            body): the operator then has the constants as its null space.
        symmetric: Whether the matrix is symmetric.
        comm: The communicator of the hierarchy.
        mass: The mass the operator was assembled with: ``"lumped"`` (the
            finite-difference stencil), ``"consistent"`` (the Q1 elements) or
            ``"centered"`` (an anisotropic coefficient at the cell centres).
        reaction: Whether the operator has a reaction term (`NodalPoisson.set_reaction`).
        anisotropy: The largest ratio of a cell's largest to its smallest eigenvalue of the
            coefficient, with ``mass="centered"`` (from above in 3D, within a factor of 2);
            1 with the other two.
        coefficient: The number the Laplacian is multiplied with: 1 without a coefficient,
            ``None`` if it varies over the cells or is not the same along every axis.
    """

    matrix: sparse.csr_matrix
    unknowns: np.ndarray
    rows: np.ndarray
    nodes: CompositeNodes
    faces: Mapping[str, Dirichlet | Neumann]
    bodies: int
    singular: bool
    symmetric: bool
    comm: Any
    mass: str = "lumped"
    reaction: bool = False
    anisotropy: float = 1.0
    coefficient: float | None = 1.0


class Backend:
    """A way to solve a `LinearSystem`; subclasses implement `setup`.

    A ``device`` backend's solver solves a CuPy right-hand side on the GPU
    (`patchwork.solvers.multigrid.MultigridBackend`).
    ``distributed`` backends get only the rows of the unknowns their rank owns
    (`CompositeNodes.node_ranks`), in a numbering in
    which every rank's unknowns are contiguous; the others get all rows on
    every rank. A backend is a configuration: one instance can set up any
    number of systems (e.g. one per regrid).
    """

    name: ClassVar[str] = ""
    distributed: bool = False
    #: Whether its solver takes a CuPy right-hand side and solves on the device;
    #: the others get it copied to the host and back.
    device: ClassVar[bool] = False

    def unsupported(self, system: LinearSystem) -> str | None:
        """Why this backend cannot solve ``system``; ``None`` if it can.

        By default every system but a singular one.
        """
        if system.singular:
            return (
                "the Poisson operator is singular: without a Dirichlet face or "
                "a fixed body the potential is only known up to a constant "
                f"(the {self.name!r} backend needs a nonsingular operator; "
                "'fft' solves for the solution of zero mean on a uniform mesh)"
            )
        return None

    def setup(self, system: LinearSystem) -> Solver:
        """Factorize or otherwise prepare the solve of ``system``."""
        raise NotImplementedError

    def __repr__(self) -> str:
        """The backend's name."""
        return f"{type(self).__name__}()"


class TridiagonalLU:
    """LAPACK's factorization of a tridiagonal matrix: LDL^T if symmetric, else LU.

    The operator of a line (1D, no periodic axis) is tridiagonal; the
    symmetric one (no embedded body) is positive definite, and its LDL^T solve
    (``pttrs``) is about three times as fast as the pivoted LU (``gttrs``).
    """

    def __init__(self, matrix: sparse.spmatrix) -> None:
        """Factorize the three diagonals of ``matrix``."""
        matrix = sparse.dia_matrix(matrix)
        lower, diagonal, upper = (matrix.diagonal(k).copy() for k in (-1, 0, 1))
        self.symmetric = bool(np.array_equal(lower, upper))
        factorize, self._solve = scipy.linalg.get_lapack_funcs(
            ("pttrf", "pttrs") if self.symmetric else ("gttrf", "gttrs"),
            dtype=np.float64,
        )
        if diagonal.size == 1:
            upper = np.zeros(1)  # the wrapper wants one entry though there is none
        if self.symmetric:
            *self._factors, info = factorize(diagonal, upper)
        else:
            *self._factors, info = factorize(lower, diagonal, upper)
        if info != 0:  # pragma: no cover - the operator is nonsingular
            raise np.linalg.LinAlgError(
                f"the tridiagonal factorization failed ({info})"
            )

    def solve(self, right_hand_side: np.ndarray) -> np.ndarray:
        """The solution for ``right_hand_side``."""
        solution, _ = self._solve(*self._factors, right_hand_side)
        return solution


def _tridiagonal(matrix: sparse.spmatrix) -> bool:
    """Whether every entry of ``matrix`` is on the diagonal or next to it."""
    matrix = sparse.coo_matrix(matrix)
    return bool(np.all(np.abs(matrix.row - matrix.col) <= 1))


#: The BLAS thread pools of the process (`one_blas_thread`), found on first use.
_THREADPOOLS: list[ThreadpoolController] = []


def one_blas_thread() -> Any:
    """A context that runs BLAS on one thread.

    For Krylov loops on vectors: their dot products, norms and small dense
    updates gain nothing from threads, and OpenBLAS's threads spin on the
    cores the solve's other threads need (OpenMP kernels, SuperLU, other
    ranks), slowing them by up to an order of magnitude.
    """
    if not _THREADPOOLS:
        _THREADPOOLS.append(ThreadpoolController())
    return _THREADPOOLS[0].limit(limits=1, user_api="blas")


LAG_MAX_ITERATIONS = 10
"""GMRES iterations a solve with kept factors may take before the operator is factorized again."""

LAG_RTOL = 1.0e-12
"""Residual, relative to the right-hand side, of a solve with kept factors.

Ten times the residual of the direct solve if that is larger.
"""


def _superlu(matrix: sparse.spmatrix) -> Any:
    """SciPy's SuperLU of ``matrix``: minimum degree on ``A + A^T``, diagonal pivots."""
    return scipy.sparse.linalg.splu(
        sparse.csc_matrix(matrix),
        permc_spec="MMD_AT_PLUS_A",
        options={"SymmetricMode": True},
    )


class LaggedLU:
    r"""SuperLU of an operator, kept as the preconditioner of the operators that follow it.

    `update` takes a new operator of the same unknowns (a new coefficient,
    `NodalPoisson.set_coefficient`, or reaction) without factorizing it: the
    next solves run GMRES on the new operator, preconditioned by the kept
    factors (from the right, so that it stops on the true residual), from
    their solution, to a residual of `LAG_RTOL` of the right-hand side (ten
    times the direct solve's, if that is larger). A nearby operator takes a few iterations, each a
    triangular solve and a product, far cheaper than a factorization (at
    257² nodes with an electrode a solve is about 4 ms, a factorization
    0.2 s). When a solve does not reach the tolerance in `LAG_MAX_ITERATIONS`
    iterations, the present operator is factorized and solved directly; so
    is an operator of another size. The factorized operator itself is solved
    by SuperLU alone.
    """

    def _factorize(self, matrix: sparse.csr_matrix) -> None:
        factor = _superlu(matrix)
        self._factor = factor
        self.matrix = matrix
        #: whether `matrix` is the factorized operator
        self.current = True
        self.factorizations += 1
        # the round-off of the direct solve, which a lagged one need not beat
        probe = np.random.default_rng(0).random(int(np.shape(matrix)[0]))
        direct = np.linalg.norm(matrix @ factor.solve(probe) - probe)
        self._tolerance = max(LAG_RTOL, 10.0 * direct / np.linalg.norm(probe))

    def __init__(self, matrix: sparse.spmatrix) -> None:
        """Factorize ``matrix``."""
        #: factorizations so far
        self.factorizations = 0
        #: iterations of the last solve with a kept factorization (0: direct)
        self.iterations = 0
        self._factorize(sparse.csr_matrix(matrix))

    def update(self, system: LinearSystem) -> None:
        """Take ``system.matrix`` from the next solve on; keep the factors if its size is the same."""
        matrix = sparse.csr_matrix(system.matrix)
        if matrix.shape != self.matrix.shape:
            self._factorize(matrix)
        else:
            self.matrix = matrix
            self.current = False

    def solve(self, right_hand_side: np.ndarray) -> np.ndarray:
        """The solution for ``right_hand_side`` (a vector, or one per column)."""
        b = np.asarray(right_hand_side, dtype=np.float64)
        if b.ndim == 2:
            return np.stack([self.solve(column) for column in b.T], axis=1)
        if self.current:
            self.iterations = 0
            return self._factor.solve(b)
        guess = self._factor.solve(b)
        count = 0

        def counter(_: Any) -> None:
            nonlocal count
            count += 1

        # right preconditioned, so that GMRES stops on the true residual (SciPy's
        # own preconditioning is from the left, its residual scaled by the factors)
        matrix, factor = self.matrix, self._factor
        residual = b - matrix @ guess
        operator = scipy.sparse.linalg.LinearOperator(
            np.shape(matrix),
            matvec=lambda v: matrix @ factor.solve(v),  # pyright: ignore[reportCallIssue]
            dtype=float,  # pyright: ignore[reportCallIssue]
        )
        with one_blas_thread():
            correction, info = scipy.sparse.linalg.gmres(
                operator,
                residual,
                rtol=0.0,
                atol=self._tolerance * float(np.linalg.norm(b)),
                restart=LAG_MAX_ITERATIONS,
                maxiter=1,
                callback=counter,
                callback_type="pr_norm",
            )
        self.iterations = count
        if info != 0:
            self._factorize(matrix)
            return self._factor.solve(b)
        return guess + factor.solve(correction)


@method(
    equations={
        "tridiagonal": r"A = L D L^\top \ (\texttt{pttrf/pttrs}, \text{ equal off-diagonals}), \qquad P A = L U \ (\texttt{gttrf/gttrs})",
        "sparse": r"P_r A P_c = L U, \qquad P_c \text{ minimum degree on the pattern of } A + A^\top",
    },
    assumptions=(
        "the whole matrix on every rank; a line without a periodic seam is tridiagonal",
        "SuperLU in symmetric mode: diagonal pivots, as the ordering assumes (the operator is diagonally dominant)",
        "refuses a singular operator (no Dirichlet face, no body)",
        "a new operator of the same unknowns keeps the factors: GMRES preconditioned by them, a new factorization past `LAG_MAX_ITERATIONS` iterations",
    ),
    references=(
        "[E. Anderson et al., LAPACK Users' Guide, 3rd ed., SIAM (1999)](https://netlib.org/lapack/lug/)",
        "X. S. Li, An overview of SuperLU: algorithms, implementation, and user interface, ACM Trans. Math. Softw. 31, 302 (2005); [SuperLU](https://portal.nersc.gov/project/sparse/superlu/)",
    ),
)
class LUBackend(Backend):
    """A direct LU factorization of the whole operator, on every rank.

    A tridiagonal operator (a line without a periodic seam) is factorized with
    LAPACK (`TridiagonalLU`), any other with SciPy's SuperLU. Its
    ordering is minimum degree on the pattern of ``A + A^T``, the mesh's own
    graph, with about half the fill of the default column ordering; the
    symmetric mode keeps the diagonal pivots that ordering assumes (the
    operator is diagonally dominant), a fifth faster than threshold pivoting.
    A new operator of the same unknowns (a new coefficient) is solved with the
    kept factors as GMRES's preconditioner until they no longer converge fast
    (`LaggedLU`).
    """

    name = "lu"

    def setup(self, system: LinearSystem) -> Solver:
        """Factorize the matrix."""
        # SciPy's wrapper of LAPACK's pivoted LU refuses fewer than three unknowns
        if _tridiagonal(system.matrix) and system.unknowns.size > 2:
            return TridiagonalLU(system.matrix)
        return LaggedLU(system.matrix)


class PetscBackend(Backend):
    """The rows distributed over the ranks and solved with PETSc (`PetscSystem`).

    Conjugate gradients for a symmetric operator, GMRES otherwise, with an
    algebraic multigrid preconditioner, to the relative residual ``rtol``.
    ``options`` are PETSc options without the dash and the prefix, e.g.
    ``{"pc_type": "gamg"}``; ``-<prefix>ksp_type`` and the like on the command
    line apply as well. Needs petsc4py.
    """

    name = "petsc"
    distributed = True

    def __init__(
        self,
        rtol: float = 1.0e-10,
        options: Mapping[str, Any] | None = None,
        prefix: str = "patchwork_nodal_",
    ) -> None:
        """Keep the tolerance and the options."""
        self.rtol = float(rtol)
        self.options = dict(options or {})
        self.prefix = prefix

    def setup(self, system: LinearSystem) -> Solver:
        """Build the distributed matrix and the Krylov solver."""
        from patchwork.solvers.distributed import PetscSystem

        return PetscSystem(
            system.matrix,
            system.comm,
            symmetric=system.symmetric,
            options=self.options,
            prefix=self.prefix,
            rtol=self.rtol,
        )

    def __repr__(self) -> str:
        """The backend with its tolerance and options."""
        return f"PetscBackend(rtol={self.rtol!r}, options={self.options!r})"


class AMGSolver:
    """A Krylov method preconditioned by one algebraic-multigrid V-cycle (pyamg).

    `solve` runs CG (``symmetric``) or GMRES on ``matrix`` to the relative residual
    ``rtol``; ``preconditioner`` is the V-cycle as a SciPy ``LinearOperator``, for callers
    that keep it for nearby operators (e.g. the Jacobians of a Newton iteration), and
    ``iterations`` the Krylov iterations of the last solve.
    """

    def __init__(
        self,
        matrix: sparse.spmatrix,
        *,
        symmetric: bool,
        rtol: float = 1.0e-10,
        max_iterations: int = 200,
    ) -> None:
        """Build the multigrid hierarchy of ``matrix``."""
        try:
            import pyamg
        except ImportError as error:  # pragma: no cover - depends on the environment
            raise ImportError(
                "the 'amg' backend needs pyamg (pip install patchwork-amr[amg])"
            ) from error
        self.matrix = sparse.csr_matrix(matrix)
        self.symmetric = bool(symmetric)
        self.rtol = float(rtol)
        self.max_iterations = int(max_iterations)
        self.hierarchy = pyamg.ruge_stuben_solver(self.matrix)
        self.preconditioner = self.hierarchy.aspreconditioner(cycle="V")
        self.iterations = 0

    def solve(self, right_hand_side: np.ndarray) -> np.ndarray:
        """The unknowns for a right-hand side; raises if the Krylov method fails."""
        b = np.asarray(right_hand_side, dtype=float)
        if not np.any(b):
            self.iterations = 0
            return np.zeros_like(b)
        count = [0]

        def counter(_: Any) -> None:
            count[0] += 1

        if self.symmetric:
            x, info = scipy.sparse.linalg.cg(
                self.matrix, b, rtol=self.rtol, maxiter=self.max_iterations,
                M=self.preconditioner, callback=counter,
            )  # fmt: skip
        else:
            x, info = scipy.sparse.linalg.gmres(
                self.matrix, b, rtol=self.rtol, restart=50,
                maxiter=max(1, self.max_iterations // 50), M=self.preconditioner,
                callback=counter, callback_type="pr_norm",
            )  # fmt: skip
        self.iterations = count[0]
        if info != 0:
            raise RuntimeError(
                f"the AMG-preconditioned Krylov solve did not reach rtol={self.rtol} "
                f"in {self.max_iterations} iterations"
            )
        return x


class AMGBackend(Backend):
    """Algebraic multigrid preconditioning a Krylov method (`AMGSolver`), on every rank.

    The whole operator on every rank, as `LUBackend`, but without its fill: the setup
    and the solve grow about linearly with the unknowns, which pays in 3D. The tolerance
    ``rtol`` is relative to the right-hand side. Needs pyamg.
    """

    name = "amg"

    def __init__(self, rtol: float = 1.0e-10, max_iterations: int = 200) -> None:
        """Keep the tolerance and the iteration limit."""
        self.rtol = float(rtol)
        self.max_iterations = int(max_iterations)

    def setup(self, system: LinearSystem) -> AMGSolver:
        """Build the multigrid hierarchy."""
        return AMGSolver(
            system.matrix,
            symmetric=system.symmetric,
            rtol=self.rtol,
            max_iterations=self.max_iterations,
        )

    def __repr__(self) -> str:
        """The backend with its tolerance."""
        return f"AMGBackend(rtol={self.rtol!r}, max_iterations={self.max_iterations!r})"


def _axis_kind(system: LinearSystem, axis: int) -> str | None:
    """``"periodic"``, ``"dirichlet"`` or ``"neumann"``; ``None`` for mixed faces."""
    from patchwork.spaces.boundaries import FACES, Dirichlet

    hierarchy = system.nodes.hierarchy
    if hierarchy.periodic[axis]:
        return "periodic"
    lower, upper = (
        system.faces[face] for face, where in FACES.items() if where[0] == axis
    )
    if type(lower) is not type(upper):
        return None
    return "dirichlet" if isinstance(lower, Dirichlet) else "neumann"


def _uniform_kinds(system: LinearSystem) -> tuple[str, ...]:
    """The kind of every axis, for a system with no mixed faces."""
    kinds = []
    for axis in range(system.nodes.ndim):
        kind = _axis_kind(system, axis)
        if kind is None:  # pragma: no cover - FFTBackend.unsupported refuses it
            raise ValueError(f"axis {axis} has different conditions on its faces")
        kinds.append(kind)
    return tuple(kinds)


def _kernel_threads() -> int:
    """The OpenMP threads of a kernel: the loaded runtime's, else ``OMP_NUM_THREADS``."""
    from cunumpy.threads import openmp_threads  # noqa: PLC0415

    threads = openmp_threads()
    if threads is None:
        setting = os.environ.get("OMP_NUM_THREADS", "").split(",")[0]
        threads = int(setting) if setting.isdigit() else (os.cpu_count() or 1)
    return threads


def _axis_eigenvectors(
    kind: str, unknowns: int, h: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The eigenvalues and the forward and backward matrices of one axis.

    The second difference over ``h**2`` on the unknowns of the axis: between
    Dirichlet faces, around a periodic axis, or between Neumann faces with the
    half volumes ``w`` of the end nodes (rows ``2, -2`` at the ends). With
    ``W = diag(w)``, ``W^(1/2) K W^(-1/2)`` is symmetric, ``Q diag(l) Q^T``;
    then ``K = B diag(l) F`` with ``F = Q^T W^(1/2)`` and ``B = W^(-1/2) Q``.
    """
    stencil = 2.0 * np.eye(unknowns) - np.eye(unknowns, k=1) - np.eye(unknowns, k=-1)
    weights = np.ones(unknowns)
    if kind == "periodic":
        stencil[0, -1] -= 1.0
        stencil[-1, 0] -= 1.0
    elif kind == "neumann":
        stencil[0, 1] = stencil[-1, -2] = -2.0
        weights[0] = weights[-1] = 0.5
    root = np.sqrt(weights)
    symmetric = root[:, None] * stencil / root[None, :] / h**2
    values, vectors = np.linalg.eigh(0.5 * (symmetric + symmetric.T))
    return values, vectors.T * root[None, :], vectors / root[:, None]


def _dense_diagonalization(
    shape: tuple[int, ...],
    kinds: tuple[str, ...],
    spacing: tuple[float, ...],
    volumes: np.ndarray,
) -> tuple:
    """The arguments of the ``diagonal_solve`` kernel after ``data``: 2D as ``(1, n0, n1)``."""
    axes = [
        _axis_eigenvectors(*axis) for axis in zip(kinds, shape, spacing, strict=True)
    ]
    if len(axes) == 2:
        axes.insert(0, (np.zeros(1), np.ones((1, 1)), np.ones((1, 1))))
    sizes = tuple(values.size for values, _, _ in axes)
    total = (
        axes[0][0][:, None, None]
        + axes[1][0][None, :, None]
        + axes[2][0][None, None, :]
    )
    # the constants (a zero eigenvalue on every axis) to round-off: dropped
    inverse = np.zeros(total.shape)
    np.divide(1.0, total, out=inverse, where=total > 1e-9 * total.max())
    (_, f0, b0), (_, f1, b1), (_, f2, b2) = axes
    contiguous = np.ascontiguousarray
    return (
        np.empty(int(np.prod(sizes))),
        contiguous(1.0 / volumes, dtype=float).reshape(-1),
        contiguous(f0).reshape(-1),
        contiguous(f1).reshape(-1),
        contiguous(f2.T).reshape(-1),
        inverse.reshape(-1),
        contiguous(b2.T).reshape(-1),
        contiguous(b1).reshape(-1),
        contiguous(b0).reshape(-1),
        np.array(sizes, dtype=np.int64),
    )


def _device_dst1(data: Any, axis: int) -> Any:
    """`scipy.fft.dst` of type 1 along ``axis`` of a CuPy array (CuPy has only types 2 and 3).

    The odd extension ``[0, x, 0, -x reversed]`` has the transform ``-i`` times the sine
    transform in its imaginary part.
    """
    import cupy as cp  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
    import cupyx.scipy.fft as cufft  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    data = cp.moveaxis(data, axis, -1)
    zeros = cp.zeros((*data.shape[:-1], 1), dtype=data.dtype)
    extended = cp.concatenate([zeros, data, zeros, -data[..., ::-1]], axis=-1)
    transformed = -cufft.rfft(extended, axis=-1).imag[..., 1 : data.shape[-1] + 1]
    return cp.moveaxis(transformed, -1, axis)


def _extension_eigenvalues(
    kind: str, cells: int, spacing: float, spectral: bool
) -> np.ndarray:
    """The eigenvalues of one axis for every frequency of the FFT over its extension (`_extension`)."""
    if kind == "periodic" and spectral:
        return (2.0 * np.pi * scipy.fft.fftfreq(cells, d=spacing)) ** 2
    points = cells if kind == "periodic" else 2 * cells
    return (4.0 / spacing**2) * np.sin(np.pi * np.arange(points) / points) ** 2


def _extension(
    shape: tuple[int, ...], kinds: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray, tuple[slice, ...]]:
    """The periodic extension of the unknowns that the Fourier transform diagonalizes.

    Odd between Dirichlet faces, ``[0, x, 0, -x reversed]``, even between Neumann faces,
    ``[x, x[-2:0:-1]]``, itself along a periodic axis: the number of the unknown at every
    point of the extension, its sign (zero on a Dirichlet face) and the unknowns' box.
    """
    numbers = np.arange(int(np.prod(shape)), dtype=np.int32).reshape(shape)
    signs = np.ones(shape)
    box = []
    for axis, (kind, n) in enumerate(zip(kinds, shape, strict=True)):
        if kind == "dirichlet":
            order = np.concatenate(([0], np.arange(n), [0], np.arange(n)[::-1]))
            sign = np.concatenate(([0.0], np.ones(n), [0.0], -np.ones(n)))
            box.append(slice(1, n + 1))
        else:
            order = np.arange(n)
            if kind == "neumann":
                order = np.concatenate((order, order[-2:0:-1]))
            sign = np.ones(order.size)
            box.append(slice(0, n))
        numbers = np.take(numbers, order, axis=axis)
        along = [1] * len(shape)
        along[axis] = sign.size
        signs = np.take(signs, order, axis=axis) * sign.reshape(along)
    return numbers, signs, tuple(box)


def _device_dct1(data: Any, axis: int) -> Any:
    """`scipy.fft.dct` of type 1 along ``axis`` of a CuPy array: the real part of the transform of the even extension."""
    import cupy as cp  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
    import cupyx.scipy.fft as cufft  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    data = cp.moveaxis(data, axis, -1)
    extended = cp.concatenate([data, data[..., -2:0:-1]], axis=-1)
    transformed = cufft.rfft(extended, axis=-1).real[..., : data.shape[-1]]
    return cp.moveaxis(transformed, -1, axis)


@method(
    equations={
        "scaled": r"V^{-1} A\,\phi = V^{-1} b, \qquad V^{-1} A = -\sum_a \delta^2_a \ \text{(the difference Laplacian)}",
        "dirichlet": r"\lambda_k = \frac{4}{h^2}\sin^2\frac{\pi k}{2n}, \quad k = 1, \dots, n-1 \ \text{(DST-I)}",
        "neumann": r"\lambda_k = \frac{4}{h^2}\sin^2\frac{\pi k}{2n}, \quad k = 0, \dots, n \ \text{(DCT-I)}",
        "periodic": r"\lambda_k = \frac{4}{h^2}\sin^2\frac{\pi k}{n}, \quad k = 0, \dots, n-1 \ \text{(FFT)}; \qquad \lambda_k = |2\pi\,\texttt{fftfreq}(n, h)|^2 \ (\texttt{spectral})",
        "solve": r"\hat\phi_\mathbf{k} = \frac{\hat b_\mathbf{k}}{\sum_a \lambda_{k_a}}, \qquad \hat\phi_\mathbf{0} = 0 \text{ where the sum vanishes}",
    },
    assumptions=(
        "one level that fills its rectangle, Cartesian, no bodies; both faces of a non-periodic axis of one kind",
        "a singular operator gives the solution of zero volume-weighted mean; `spectral=True` is not the assembled operator",
        r"$O(N \log N)$ per solve, no factorization",
        r"at most 64 unknowns per axis in 2D or 3D, on more than one thread: dense eigenvectors per axis instead of the transforms, $O(N n)$ on all threads",
    ),
)
class FFTSolver:
    """The FFT solve of one uniform system (see `FFTBackend`).

    The operator divided by the control volumes is the standard difference
    Laplacian, a sum over the axes of second differences, which the transforms
    of the axes diagonalize: the discrete Fourier transform on a periodic axis,
    the sine transform (DST-I) between Dirichlet faces and the cosine
    transform (DCT-I) between Neumann faces (whose nodes have half control
    volumes). ``solve`` divides the right-hand side by the volumes, transforms,
    divides by the eigenvalues and transforms back. A zero eigenvalue (the
    constants, when nothing fixes the potential) is dropped: the solution of
    zero mean, weighted by the volumes, for the right-hand side without its
    mean.

    On a small 2D or 3D box (at most `DENSE_AXIS_LIMIT` unknowns along every
    axis, not spectral, no ``workers``) with more than one OpenMP thread, the
    transforms are dense matrices instead: each axis's eigenvectors, from its
    symmetrized second difference, applied by the ``diagonal_solve`` kernel
    in one parallel region (the fast diagonalization method). It costs
    ``O(N n)`` against the transforms' ``O(N log n)``, but runs on all
    threads, where the transforms of a few points per axis stay on one: on
    31 x 32 x 32 unknowns 72 us on 20 threads against 280 for the
    transforms, and 400 against 270 on one thread.
    """

    #: The most unknowns along an axis for the dense matrices.
    DENSE_AXIS_LIMIT: ClassVar[int] = 64

    #: A CuPy right-hand side is solved on the device (`_solve_device`).
    device: ClassVar[bool] = True

    #: The most points of the extension along every axis at once (`_solve_extended`) with more
    #: than one non-periodic axis; above it the transforms go one axis after the other.
    EXTENSION_LIMIT: ClassVar[int] = 2**18

    def __init__(
        self,
        shape: tuple[int, ...],
        kinds: tuple[str, ...],
        cells: tuple[int, ...],
        spacing: tuple[float, ...],
        volumes: np.ndarray,
        spectral: bool = False,
        workers: int | None = None,
    ) -> None:
        """Precompute the inverse eigenvalues and the volumes."""
        self.shape = shape
        self.kinds = kinds
        self.workers = workers
        self._axes = (cells, spacing, spectral)
        periodic = [axis for axis, kind in enumerate(kinds) if kind == "periodic"]
        # real data stays real through the sine and cosine transforms and the
        # first periodic one (rfft); the other periodic axes are complex
        self._real_axis = periodic[-1] if periodic else None
        self._complex_axes = periodic[:-1]
        eigenvalues = np.zeros(())
        for axis, (kind, n, h) in enumerate(zip(kinds, cells, spacing, strict=True)):
            if kind == "periodic":
                if spectral:
                    values = (2.0 * np.pi * scipy.fft.fftfreq(n, d=h)) ** 2
                else:
                    values = (4.0 / h**2) * np.sin(np.pi * np.arange(n) / n) ** 2
                if axis == self._real_axis:
                    values = values[: n // 2 + 1]
            else:
                # n - 1 interior nodes (sine) or n + 1 nodes (cosine)
                k = np.arange(1, n) if kind == "dirichlet" else np.arange(n + 1)
                values = (4.0 / h**2) * np.sin(0.5 * np.pi * k / n) ** 2
            index: list[slice | None] = [None] * len(kinds)
            index[axis] = slice(None)
            eigenvalues = eigenvalues + values[tuple(index)]
        inverse = np.zeros(eigenvalues.shape)
        np.divide(1.0, eigenvalues, out=inverse, where=eigenvalues > 0.0)
        self._inverse = inverse
        self._inverse_volumes = (1.0 / volumes).reshape(shape)
        self._sine_axes = tuple(
            a for a, kind in enumerate(kinds) if kind == "dirichlet"
        )
        self._cosine_axes = tuple(
            a for a, kind in enumerate(kinds) if kind == "neumann"
        )
        # one thread unless asked: next to the compiled kernels, whose OpenMP threads
        # spin for tens of milliseconds after each one (cunumpy's GOMP_SPINCOUNT),
        # the transforms' threads find no free core (a 513^2 solve with a body in a
        # PIC-like loop: 15.5 ms on one thread, 18.5 on four)
        self._workers = workers
        self._on_device: tuple[Any, Any] | None = None
        self._extended: tuple[Any, ...] | None = None
        self._dense = None
        if (
            len(shape) in (2, 3)
            and not spectral
            and workers is None
            and max(shape) <= self.DENSE_AXIS_LIMIT
            and _kernel_threads() > 1
        ):
            self._dense = _dense_diagonalization(shape, kinds, spacing, volumes)

    @property
    def extends(self) -> bool:
        """Whether the device solves on the extension along all axes at once (`solve_box`)."""
        walls = sum(kind != "periodic" for kind in self.kinds)
        points = 2**walls * int(np.prod(self._axes[0]))
        return walls <= 1 or points <= self.EXTENSION_LIMIT

    def solve_box(self, right_hand_side: Any) -> Any:
        """The unknowns in their box ``shape`` for a CuPy right-hand side, a view (`extends`).

        One real FFT over all axes of the extension that is odd about Dirichlet and even
        about Neumann faces, the division by the eigenvalues, which keeps those
        symmetries, and the FFT back: a few launches, where a transform per axis
        takes several each. The launches, not the transforms, cost on a small grid.
        """
        import cupy as cp  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
        import cupyx.scipy.fft as cufft  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        if self._extended is None:
            numbers, scale, box = _extension(self.shape, self.kinds)
            scale *= self._inverse_volumes.reshape(-1)[numbers]
            eigenvalues = np.zeros(())
            for axis, kind in enumerate(self.kinds):
                cells, spacing, spectral = self._axes
                values = _extension_eigenvalues(
                    kind, cells[axis], spacing[axis], spectral
                )
                if axis == len(self.kinds) - 1:  # the half that a real FFT keeps
                    values = values[: values.size // 2 + 1]
                eigenvalues = np.add.outer(eigenvalues, values)
            inverse = np.zeros(eigenvalues.shape)
            np.divide(
                1.0 / numbers.size, eigenvalues, out=inverse, where=eigenvalues > 0.0
            )
            # periodic along every axis: the unknowns themselves, nothing to gather
            places = None if numbers.shape == self.shape else cp.asarray(numbers)
            self._extended = (places, cp.asarray(scale), cp.asarray(inverse), box)
        places, scale, inverse, box = self._extended
        data = cp.asarray(right_hand_side, dtype=float).reshape(-1)
        data = data.reshape(self.shape) if places is None else data[places]
        data = data * scale
        spectrum = cufft.rfftn(data, overwrite_x=True)
        spectrum *= inverse
        # the division by the number of points is in `inverse`
        data = cufft.irfftn(spectrum, s=data.shape, norm="forward", overwrite_x=True)
        return data[box]

    def _solve_device(self, right_hand_side: Any) -> Any:
        """`solve` for a CuPy right-hand side: the transforms of CuPy, the answer on the device.

        On the extension along all axes at once (`solve_box`), or, where that has too many
        points (`extends`), one axis after the other. The eigenvalues and volumes are copied
        to the device once. CuPy has the sine and cosine transforms of types 2 and 3 only;
        type 1 comes from the real FFT of the odd or even extension (`_device_dst1`,
        `_device_dct1`).
        """
        if self.extends:
            return self.solve_box(right_hand_side).reshape(-1)
        import cupy as cp  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
        import cupyx.scipy.fft as cufft  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        if self._on_device is None:
            self._on_device = (
                cp.asarray(self._inverse),
                cp.asarray(self._inverse_volumes),
            )
        inverse, inverse_volumes = self._on_device
        data = cp.asarray(right_hand_side, dtype=float).reshape(self.shape)
        data = data * inverse_volumes
        for axis, kind in enumerate(self.kinds):
            if kind == "dirichlet":
                data = _device_dst1(data, axis)
            elif kind == "neumann":
                data = _device_dct1(data, axis)
        if self._real_axis is not None:
            data = cufft.rfft(data, axis=self._real_axis)
        if self._complex_axes:
            data = cufft.fftn(data, axes=self._complex_axes)
        data = data * inverse
        if self._complex_axes:
            data = cufft.ifftn(data, axes=self._complex_axes)
        if self._real_axis is not None:
            data = cufft.irfft(
                data, n=self.shape[self._real_axis], axis=self._real_axis
            )
        for axis, kind in enumerate(self.kinds):
            if kind == "dirichlet":  # the inverse of type 1 is itself over 2 (n + 1)
                data = _device_dst1(data, axis) / (2 * (data.shape[axis] + 1))
            elif kind == "neumann":
                data = _device_dct1(data, axis) / (2 * (data.shape[axis] - 1))
        return data.reshape(-1)

    @property
    def dense(self) -> bool:
        """Whether `solve_in_place` is available (the dense eigenvector path)."""
        return self._dense is not None

    def solve_in_place(self, data: np.ndarray) -> None:
        """Replace the right-hand side ``data`` (float64, contiguous) by the unknowns.

        Only on the dense path (`dense`): no copy of the right-hand side.
        """
        from patchwork.kernels.diagonal_solve import kernel  # noqa: PLC0415

        assert self._dense is not None
        kernel(data, *self._dense)

    def solve(self, right_hand_side: np.ndarray) -> np.ndarray:
        """The unknowns for the right-hand side (of all rows)."""
        if xp.is_gpu(right_hand_side):
            return self._solve_device(right_hand_side)
        if self._dense is not None:
            from patchwork.kernels.diagonal_solve import kernel  # noqa: PLC0415

            data = np.array(right_hand_side, dtype=float).reshape(-1)
            kernel(data, *self._dense)
            return data
        workers = self._workers
        fft = scipy.fft
        data: Any = np.multiply(
            np.asarray(right_hand_side, dtype=float).reshape(self.shape),
            self._inverse_volumes,
        )
        # the axes of one kind in one call: fewer passes over the data
        if self._sine_axes:
            data = fft.dstn(
                data, type=1, axes=self._sine_axes, workers=workers, overwrite_x=True
            )
        if self._cosine_axes:
            data = fft.dctn(
                data, type=1, axes=self._cosine_axes, workers=workers, overwrite_x=True
            )
        if self._real_axis is not None:
            data = fft.rfft(data, axis=self._real_axis, workers=workers)
        if self._complex_axes:
            data = fft.fftn(
                data, axes=self._complex_axes, workers=workers, overwrite_x=True
            )
        data *= self._inverse
        if self._complex_axes:
            data = fft.ifftn(
                data, axes=self._complex_axes, workers=workers, overwrite_x=True
            )
        if self._real_axis is not None:
            data = fft.irfft(
                data,
                n=self.shape[self._real_axis],
                axis=self._real_axis,
                workers=workers,
            )
        if self._cosine_axes:
            data = fft.idctn(
                data, type=1, axes=self._cosine_axes, workers=workers, overwrite_x=True
            )
        if self._sine_axes:
            data = fft.idstn(
                data, type=1, axes=self._sine_axes, workers=workers, overwrite_x=True
            )
        return data.reshape(-1)


#: The most corrected rows (`CapacitanceSolver`) for which `AutoBackend` takes the
#: FFT with a body: its setup and the dense correction grow as their square and cube ...
CAPACITANCE_MAX_ROWS = 4000
#: ... and the most per square root of the unknowns, so that the dense solve costs less than
#: the multigrid it replaces (a disc in a square: 1 row per root, a ball in a cube: 1 to 2).
CAPACITANCE_MAX_ROWS_PER_ROOT = 16

#: Differences between the assembled rows and the box stencil below this, relative to
#: the stencil's largest entry, are round-off of the assembly, not a corrected row.
CAPACITANCE_ROUND_OFF = 1.0e-13


def _box_ranges(kinds: tuple[str, ...], cells: tuple[int, ...]) -> list[np.ndarray]:
    """The lattice coordinates of the box's unknowns along every axis.

    A periodic axis has no copy of its first node, a Dirichlet face no unknown.
    """
    bounds = {"periodic": (0, 0), "dirichlet": (1, 0), "neumann": (0, 1)}
    return [
        np.arange(bounds[kind][0], n + bounds[kind][1])
        for kind, n in zip(kinds, cells, strict=True)
    ]


def _box_numbers(nodes: CompositeNodes, ranges: list[np.ndarray]) -> np.ndarray | None:
    """The node numbers of the box's points in C order; ``None`` if a point is no node."""
    lattice = np.asarray(nodes.lattice, dtype=np.int64)
    extent = lattice.max(axis=0) + 1
    lookup = np.full(int(np.prod(extent)), -1, dtype=np.int64)
    lookup[np.ravel_multi_index(lattice.T, extent)] = np.arange(lattice.shape[0])
    grids = np.meshgrid(*ranges, indexing="ij")
    if any(int(axis.max()) >= int(n) for axis, n in zip(ranges, extent, strict=True)):
        return None
    numbers = lookup[np.ravel_multi_index([g.ravel() for g in grids], extent)]
    return None if (numbers < 0).any() else numbers


def _box_operator(
    kinds: tuple[str, ...],
    shape: tuple[int, ...],
    spacing: tuple[float, ...],
    volumes: np.ndarray,
) -> sparse.csr_matrix:
    """The operator `FFTSolver` inverts: the volumes times the difference Laplacian.

    The second differences of the axes as in `_axis_eigenvectors` (around a periodic
    axis; rows ``2, -2`` at Neumann faces), summed as Kronecker products.
    """
    total = sparse.csr_matrix((int(np.prod(shape)),) * 2)
    for axis, (kind, n, h) in enumerate(zip(kinds, shape, spacing, strict=True)):
        stencil = sparse.lil_matrix((n, n))
        stencil.setdiag(2.0)
        stencil.setdiag(-1.0, 1)
        stencil.setdiag(-1.0, -1)
        if kind == "periodic" and n > 1:
            stencil[0, n - 1] -= 1.0
            stencil[n - 1, 0] -= 1.0
        elif kind == "neumann":
            stencil[0, 1] = stencil[n - 1, n - 2] = -2.0
        factors = [sparse.identity(m, format="csr") for m in shape]
        factors[axis] = sparse.csr_matrix(stencil) / h**2
        term = factors[0]
        for factor in factors[1:]:
            term = sparse.kron(term, factor, format="csr")
        total = total + term
    return sparse.csr_matrix(sparse.diags(volumes) @ total)


def _torus_green(
    kinds: tuple[str, ...], cells: tuple[int, ...], spacing: tuple[float, ...]
) -> tuple[np.ndarray, tuple[int, ...]]:
    """The difference Laplacian's Green's function on the torus of the reflected box.

    A Dirichlet or Neumann axis of ``n`` cells is reflected into a period of ``2 n``;
    a periodic axis keeps its period ``n``. The constants are left out (zero mean).
    """
    periods = tuple(
        int(n) if kind == "periodic" else 2 * int(n)
        for kind, n in zip(kinds, cells, strict=True)
    )
    eigenvalues = np.zeros(())
    for axis, (period, h) in enumerate(zip(periods, spacing, strict=True)):
        values = (4.0 / h**2) * np.sin(np.pi * np.arange(period) / period) ** 2
        index: list[slice | None] = [None] * len(periods)
        index[axis] = slice(None)
        eigenvalues = eigenvalues + values[tuple(index)]
    inverse = np.zeros(eigenvalues.shape)
    np.divide(1.0, eigenvalues, out=inverse, where=eigenvalues > 0.0)
    return np.real(scipy.fft.ifftn(inverse)), periods


def _box_green(
    kinds: tuple[str, ...],
    cells: tuple[int, ...],
    spacing: tuple[float, ...],
    targets: np.ndarray,
    sources: np.ndarray,
) -> np.ndarray:
    """``L^-1[targets, sources]`` of the box's difference Laplacian ``L``, by images.

    ``targets`` and ``sources`` are lattice coordinates. A source has an odd image
    across the faces of a Dirichlet axis and an even one across those of a Neumann
    axis (none if it lies on the face); the torus Green's function
    (`_torus_green`) summed over the images, with their signs, is the box's. With a
    Dirichlet axis the signs sum to zero, so the constants left out of the torus
    Green's function cancel.
    """
    green, periods = _torus_green(kinds, cells, spacing)
    flat = green.reshape(-1)
    result = np.zeros((targets.shape[0], sources.shape[0]))
    options = []
    for axis, (kind, n) in enumerate(zip(kinds, cells, strict=True)):
        if kind == "periodic":
            options.append(((1, 1.0, None),))
        else:
            sign = -1.0 if kind == "dirichlet" else 1.0
            # an even image of a node on the face is the node itself: not counted twice
            on_face = (sources[:, axis] == 0) | (sources[:, axis] == n)
            options.append(((1, 1.0, None), (-1, sign, on_face)))
    for combination in itertools.product(*options):
        offset = np.zeros(result.shape, dtype=np.int64)
        weight = np.ones(sources.shape[0])
        for axis, (direction, sign, skip) in enumerate(combination):
            difference = targets[:, axis, None] - direction * sources[None, :, axis]
            offset = offset * periods[axis] + np.mod(difference, periods[axis])
            weight = weight * sign
            if skip is not None:
                weight = np.where(skip, 0.0, weight)
        result += flat[offset] * weight[None, :]
    return result


class CapacitanceSolver:
    r"""The FFT solve of a box with embedded bodies: the box's stencil corrected on a few rows.

    The bodies' operator ``A`` is the box stencil ``A0`` (`FFTSolver`) on every row
    but the cut ones next to a body. Extended to the whole box, with the stencil's rows
    on the nodes that are not unknowns (inside the bodies) and a zero right-hand
    side there, ``M = A0 + E Delta`` differs from ``A0`` in the ``k`` rows ``E``
    selects, and its solution on the unknowns is ``A``'s. Woodbury's identity

    $$M^{-1} = G - G E\,(I + \Delta G E)^{-1} \Delta G, \qquad G = A_0^{-1},$$

    costs two FFT solves and a dense ``k x k`` solve per solve. The capacitance
    matrix ``I + Delta G E`` needs ``G`` at the stencil neighbours of the corrected
    rows only, from the method of images (`_box_green`): one FFT of the reflected box
    and ``O(k^2)`` lookups, no factorization.
    """

    #: A CuPy right-hand side is copied to the host and back.
    device: ClassVar[bool] = False

    def __init__(
        self,
        fft: FFTSolver,
        positions: np.ndarray,
        rows: np.ndarray,
        delta: sparse.csr_matrix,
        kinds: tuple[str, ...],
        cells: tuple[int, ...],
        spacing: tuple[float, ...],
        lattice: np.ndarray,
        volumes: np.ndarray,
    ) -> None:
        """Form and factorize the capacitance matrix of the corrected ``rows``.

        ``positions`` are the unknowns' places in the box, ``delta`` the corrected
        rows minus the stencil's (``k x box``), ``lattice`` the box points' lattice
        coordinates and ``volumes`` their control volumes.
        """
        self.fft = fft
        self.positions = positions
        self.rows = rows
        self.delta = delta
        self.size = int(lattice.shape[0])
        k = rows.size
        neighbours = np.unique(delta.indices)
        reduced = sparse.csr_matrix(delta[:, neighbours])
        capacitance = np.eye(k)
        block = max(1, (1 << 22) // max(neighbours.size, 1))
        for start in range(0, k, block):
            sources = rows[start : start + block]
            green = _box_green(
                kinds, cells, spacing, lattice[neighbours], lattice[sources]
            )
            green /= volumes[sources][None, :]
            capacitance[:, start : start + block] += reduced @ green
        self._factors = scipy.linalg.lu_factor(capacitance, check_finite=False)

    def solve(self, right_hand_side: np.ndarray) -> np.ndarray:
        """The unknowns for the right-hand side of the unknowns."""
        if xp.is_gpu(right_hand_side):
            return xp.to_cupy(self.solve(xp.to_numpy(right_hand_side)))
        extended = np.zeros(self.size)
        extended[self.positions] = right_hand_side
        solution = self.fft.solve(extended)
        weights = scipy.linalg.lu_solve(
            self._factors, self.delta @ solution, check_finite=False
        )
        correction = np.zeros(self.size)
        correction[self.rows] = weights
        solution -= self.fft.solve(correction)
        return solution[self.positions]


class FFTBackend(Backend):
    """Fast transforms on a uniform mesh: `FFTSolver`.

    The mesh is one level that fills its box (a uniform grid); on every axis
    that is not periodic, both faces are Dirichlet or both are Neumann (any
    values). The singular operators (every axis periodic or Neumann) are
    solved too, for the solution of zero mean. The cost of a solve is
    ``O(N log N)`` and there is no factorization. A coefficient must be one
    number everywhere. Embedded bodies (Dirichlet
    or Neumann, in 2D and 3D, on one rank, with a Dirichlet axis) are taken by
    `CapacitanceSolver`: the box's FFT solve corrected on the rows next to the
    bodies, two solves each time (a 513^2 box with a disc: 15 ms against the
    LU's 32, 1025^2: 83 against 140; setup without a factorization).

    ``spectral=True`` (every axis periodic) replaces the eigenvalues of the
    difference Laplacian by those of the exact one, ``|k|**2``: a spectral
    solve, which is not the assembled operator. ``workers`` is passed to
    `scipy.fft` (threads per transform).
    """

    name = "fft"

    def __init__(self, spectral: bool = False, workers: int | None = None) -> None:
        """Keep the options."""
        self.spectral = bool(spectral)
        self.workers = workers

    def unsupported(self, system: LinearSystem) -> str | None:
        """A non-uniform mesh, a varying coefficient, a body, mixed faces or a distributed system."""
        nodes = system.nodes
        hierarchy = nodes.hierarchy
        if system.bodies:
            if self.spectral:
                return "spectral=True takes no embedded bodies"
            if nodes.ndim < 2:
                return "the 'fft' backend takes embedded bodies in 2D and 3D"
            if system.comm is not None and system.comm.Get_size() > 1:
                return "the 'fft' backend takes embedded bodies on one rank"
        if system.reaction:
            return (
                "the 'fft' backend diagonalizes the Laplacian alone: no reaction term"
            )
        if system.coefficient is None:
            return "the 'fft' backend needs a coefficient that is one number everywhere"
        if system.mass != "lumped" and nodes.ndim > 1:
            return (
                "the 'fft' backend diagonalizes the lumped (finite-difference) stencil"
            )
        if hierarchy.max_level > 0:
            return "the 'fft' backend needs a uniform mesh: one level, no patches"
        if getattr(hierarchy, "graded", False):
            return "the 'fft' backend needs a uniform mesh: no graded axis"
        if getattr(hierarchy, "mapped", False):
            return "the 'fft' backend needs a uniform mesh: no coordinate map"
        if nodes.cell_patch.size != int(np.prod(hierarchy.level_shape(0))):
            return "the 'fft' backend needs a domain that fills its box"
        if getattr(hierarchy, "geometry", "cartesian") != "cartesian":
            return "the 'fft' backend needs Cartesian coordinates"
        kinds = [_axis_kind(system, axis) for axis in range(nodes.ndim)]
        if None in kinds:
            return (
                "the 'fft' backend needs the same kind of condition (Dirichlet "
                "or Neumann) on both faces of an axis that is not periodic"
            )
        if self.spectral and set(kinds) != {"periodic"}:
            return "spectral=True needs every axis periodic"
        if system.bodies and "dirichlet" not in kinds:
            return (
                "the 'fft' backend corrects for embedded bodies on a box with a "
                "Dirichlet axis (the box stencil must be nonsingular)"
            )
        return None

    def setup(self, system: LinearSystem) -> Solver:
        """The eigenvalues of the operator and the layout of the unknowns.

        With embedded bodies the FFT solve of the whole box, corrected on the
        rows next to the bodies (`CapacitanceSolver`).
        """
        if system.bodies:
            parts = self.capacitance_parts(system)
            if isinstance(parts, str):
                raise ValueError(parts)
            return CapacitanceSolver(**parts)
        nodes = system.nodes
        hierarchy = nodes.hierarchy
        cells = tuple(int(n) for n in hierarchy.level_shape(0))
        kinds = _uniform_kinds(system)
        # the unknowns of every axis on the lattice, in C order
        ranges = _box_ranges(kinds, cells)
        expected = np.stack(
            [axis.ravel() for axis in np.meshgrid(*ranges, indexing="ij")], axis=1
        )
        found = nodes.lattice[system.unknowns]
        if not np.array_equal(found, expected):  # pragma: no cover - by numbering
            raise RuntimeError("the unknowns are not the nodes of a uniform box")
        return FFTSolver(
            shape=tuple(axis.size for axis in ranges),
            kinds=kinds,
            cells=cells,
            spacing=tuple(float(h) for h in hierarchy.spacing(0)),
            # a constant coefficient multiplies the operator as the volumes do
            volumes=nodes.volumes[system.unknowns] * system.coefficient,
            spectral=self.spectral,
            workers=self.workers,
        )

    def _capacitance_parts(self, system: LinearSystem) -> dict[str, Any] | str:
        """`capacitance_parts`, built."""
        nodes = system.nodes
        hierarchy = nodes.hierarchy
        cells = tuple(int(n) for n in hierarchy.level_shape(0))
        kinds = _uniform_kinds(system)
        spacing = tuple(float(h) for h in hierarchy.spacing(0))
        ranges = _box_ranges(kinds, cells)
        shape = tuple(axis.size for axis in ranges)
        box = _box_numbers(nodes, ranges)
        if box is None:
            return "the nodes do not cover the box"
        place = np.full(nodes.lattice.shape[0], -1, dtype=np.int64)
        place[box] = np.arange(box.size)
        positions = place[system.unknowns]
        if (positions < 0).any() or not np.array_equal(system.rows, system.unknowns):
            return "the unknowns are not nodes of the box"
        volumes = np.asarray(nodes.volumes, dtype=float)[box]
        stencil = _box_operator(kinds, shape, spacing, volumes)
        # the bodies' rows on the unknowns, the stencil's on the other nodes
        matrix = sparse.coo_matrix(system.matrix)
        outside = np.ones(box.size)
        outside[positions] = 0.0
        extended = (
            sparse.csr_matrix(
                (matrix.data, (positions[matrix.row], positions[matrix.col])),
                shape=stencil.shape,
            )
            + sparse.diags(outside) @ stencil
        )
        delta = sparse.csr_matrix(extended - stencil)
        scale = float(abs(stencil).max())
        delta.data[np.abs(delta.data) <= CAPACITANCE_ROUND_OFF * scale] = 0.0
        delta.eliminate_zeros()
        rows = np.flatnonzero(np.diff(delta.indptr))
        fft = FFTSolver(
            shape=shape,
            kinds=kinds,
            cells=cells,
            spacing=spacing,
            volumes=volumes,
            workers=self.workers,
        )
        return {
            "fft": fft,
            "positions": positions,
            "rows": rows,
            "delta": sparse.csr_matrix(delta[rows]),
            "kinds": kinds,
            "cells": cells,
            "spacing": spacing,
            "lattice": np.asarray(nodes.lattice, dtype=np.int64)[box],
            "volumes": volumes,
        }

    def capacitance_parts(self, system: LinearSystem) -> dict[str, Any] | str:
        """The arguments of `CapacitanceSolver` for a box with bodies, or why there are none.

        The bodies' rows are compared with the box stencil (`_box_operator`); the
        rows that differ by more than round-off are corrected. Kept for the
        system last asked about, so that `AutoBackend` builds them once.
        """
        cached = getattr(self, "_parts", None)
        if cached is not None and cached[0] is system.matrix:
            return cached[1]
        parts = self._capacitance_parts(system)
        self._parts = (system.matrix, parts)
        return parts

    def __repr__(self) -> str:
        """The backend with its options."""
        return f"FFTBackend(spectral={self.spectral!r}, workers={self.workers!r})"


#: The most unknowns for which ``"auto"`` keeps the direct LU on a refined mesh.
AUTO_LU_UNKNOWNS = 2000
#: The anisotropy of a coefficient above which ``"auto"`` takes the LU in 2D.
AUTO_LU_ANISOTROPY = 10.0
#: The same in 3D, where the LU fills in and PETSc still converges at 1000 (64^3 cells, 5 s) ...
AUTO_LU_ANISOTROPY_3D = 1.0e3
#: ... and the most unknowns of a 3D mesh for which it does (48^3 cells: 60 s and 7 GB).
AUTO_LU_UNKNOWNS_3D = 40_000


class AutoBackend(Backend):
    """The fastest exact backend by size and rank count.

    On one rank: the tridiagonal LU on a line, the FFT where it applies (with
    its body correction above `AUTO_LU_UNKNOWNS` unknowns), the LU on a refined mesh up to
    `AUTO_LU_UNKNOWNS` unknowns, else the geometric multigrid, matrix-free on a refined
    Cartesian mesh and with its rows split over the ranks (`"distributed-multigrid"`)
    otherwise. A coefficient with
    ``mass="centered"`` gets the LU where the algebraic multigrids fail: in 2D above
    an anisotropy of `AUTO_LU_ANISOTROPY`, in 3D above `AUTO_LU_ANISOTROPY_3D` up to
    `AUTO_LU_UNKNOWNS_3D` unknowns; else PETSc. On several ranks in 2D, PETSc solves it with
    an LU of the whole matrix on every rank (``pc_type="redundant"``). On several ranks the
    operator is assembled in the distributed numbering, so it only takes a
    distributed backend: `"distributed-multigrid"` for every system the
    geometric multigrid supports, mapped patches included, else PETSc. When PETSc or
    pyamg is missing, `resolve` falls back to the available distributed path
    and its reason says so.
    """

    name = "auto"
    distributed = True

    def __init__(self) -> None:
        """The direct candidates."""
        self.fft = FFTBackend()
        self.lu = LUBackend()
        #: Why `resolve` chose the backend of the last system; for messages and tests.
        self.reason = ""

    def _direct(self, system: LinearSystem) -> tuple[Backend, str] | None:
        """The direct backend on one rank, or ``None`` to go iterative."""
        if self.lu.unsupported(system) is None and _tridiagonal(system.matrix):
            return self.lu, "tridiagonal LU on a line"
        if self.fft.unsupported(system) is None:
            if not system.bodies:
                return self.fft, "FFT on a uniform box"
            if system.unknowns.size <= AUTO_LU_UNKNOWNS:
                return self.lu, "LU (small box with bodies)"
            # against the multigrid on one core: 6 to 30 times faster from 2000
            # to 60000 unknowns in 2D and 3D, with a faster setup
            parts = self.fft.capacitance_parts(system)
            most = min(
                CAPACITANCE_MAX_ROWS,
                CAPACITANCE_MAX_ROWS_PER_ROOT * system.unknowns.size**0.5,
            )
            if isinstance(parts, str) or parts["rows"].size > most:
                return None
            return self.fft, "FFT with its body correction"
        if system.nodes.ndim == 1:
            return self.lu, "LU on a line"
        if system.mass == "centered" and self.lu.unsupported(system) is None:
            # the algebraic multigrids do not converge for strong anisotropy
            from patchwork.solvers.distributed import has_petsc  # noqa: PLC0415

            if system.nodes.ndim == 2:
                strong = system.anisotropy > AUTO_LU_ANISOTROPY
            else:
                strong = (
                    system.anisotropy > AUTO_LU_ANISOTROPY_3D
                    and system.unknowns.size <= AUTO_LU_UNKNOWNS_3D
                )
            if strong:
                return self.lu, "LU (strongly anisotropic coefficient)"
            if not has_petsc():
                return self.lu, "LU (no PETSc for mass='centered')"
        if (
            system.unknowns.size <= AUTO_LU_UNKNOWNS
            and self.lu.unsupported(system) is None
        ):
            return self.lu, "LU (small operator)"
        return None

    def resolve(self, system: LinearSystem) -> tuple[Backend, str]:
        """The backend ``system`` gets and why it was chosen."""
        comm = system.comm
        ranks = 1 if comm is None else int(comm.Get_size())
        # with all rows on every rank each solves by itself
        size = ranks if self.distributed else 1
        if size == 1:
            direct = self._direct(system)
            if direct is not None:
                return direct
        from patchwork.solvers.distributed_multigrid import (  # noqa: PLC0415
            DistributedMultigridBackend,
        )

        multigrid = DistributedMultigridBackend()
        reason = multigrid.unsupported(system)
        if reason is None:
            if size == 1:
                return multigrid, "distributed-multigrid on one rank (large mesh)"
            return multigrid, f"distributed-multigrid on {size} ranks"
        from patchwork.solvers.multigrid import MultigridBackend  # noqa: PLC0415

        if not self.distributed and MultigridBackend().unsupported(system) is None:
            return MultigridBackend(), f"multigrid: {reason}"
        # geometric multigrid refuses it (mass='centered'): PETSc on several ranks
        from patchwork.solvers.distributed import has_petsc  # noqa: PLC0415

        if has_petsc() and size == ranks:
            if (
                size > 1
                and system.mass == "centered"
                and system.nodes.ndim == 2
                and system.anisotropy
                > AUTO_LU_ANISOTROPY  # of all cells, on every rank
            ):
                # an exact solve on every rank: neither the algebraic multigrid nor an
                # additive Schwarz method keeps its iterations at a strong anisotropy
                options = {"pc_type": "redundant", "ksp_type": "gmres"}
                return (
                    PetscBackend(options=options),
                    "PETSc with an LU on every rank (strongly anisotropic coefficient)",
                )
            return PetscBackend(), f"{reason}; auto falls back to PETSc"
        if size == 1:
            try:
                import pyamg  # noqa: F401, PLC0415
            except ImportError:
                pass
            else:
                return AMGBackend(), f"{reason}; auto falls back to AMG (pyamg)"
        raise ValueError(
            f"{reason}; auto falls back to PETSc, which is not available "
            "(install petsc4py for backend='petsc' or 'auto' where geometric "
            "multigrid cannot solve)"
        )

    def choose(self, system: LinearSystem) -> Backend:
        """The backend ``system`` gets."""
        backend, reason = self.resolve(system)
        self.reason = reason
        return backend

    def unsupported(self, system: LinearSystem) -> str | None:
        """What the chosen backend cannot solve."""
        return self.choose(system).unsupported(system)

    def setup(self, system: LinearSystem) -> Solver:
        """Set up the chosen backend."""
        return self.choose(system).setup(system)


#: The backends by name, as ``backend=`` takes them.
BACKENDS: dict[str, type[Backend]] = {
    backend.name: backend
    for backend in (LUBackend, PetscBackend, FFTBackend, AutoBackend, AMGBackend)
}

#: Backends whose module registers them in `BACKENDS` on import, by name; imported
#: on the first lookup so the import does not have to come first.
LAZY_BACKENDS: dict[str, str] = {
    "multigrid": "patchwork.solvers.multigrid",
    "distributed-multigrid": "patchwork.solvers.distributed_multigrid",
}


def backend_of(backend: str | Backend) -> Backend:
    """A backend from its name (with its default options), or the backend itself."""
    if isinstance(backend, Backend):
        return backend
    if backend not in BACKENDS and backend in LAZY_BACKENDS:
        import_module(LAZY_BACKENDS[backend])
    if backend not in BACKENDS:
        raise ValueError(
            f"backend must be one of {sorted(BACKENDS)} or a Backend, got {backend!r}"
        )
    return BACKENDS[backend]()
