"""A sparse system distributed by rows over the ranks, solved with PETSc.

The composite solvers (``NodalPoisson(backend="petsc")``) build on several
ranks only the local nodes and leaf cells of each rank's patches and their
halos (`DistributedNodes`), number the owned nodes in rank blocks from a
prefix sum, assemble only the rows of the unknowns that rank owns, in a global
numbering in which each rank's unknowns are contiguous, and hand them to a
`PetscSystem`: a PETSc ``MPIAIJ`` matrix with exactly those rows and a
Krylov solver with an algebraic multigrid preconditioner (BoomerAMG from hypre
when PETSc has it, PETSc's own GAMG otherwise). The solution is then gathered to
every rank, as the gathered (SuperLU) path returns it, or kept where it is
(`PetscSystem.solve_local`, for `BlockPoisson`).

The solver reads PETSc's options database under its prefix (``patchwork_``
by default), so ``-patchwork_ksp_type`` and the like on the command line, or
``options`` here, override the defaults. If the Krylov method does not
converge, the solve is repeated once with GMRES and block Jacobi (ILU on each
rank's block), which is slower but robust; if that fails too, it raises.

petsc4py is an optional dependency (``pip install patchwork-amr[petsc]``);
this module imports it only when a system is built.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import scipy.sparse as sparse
import scope_profiler as sp
from maybempi import petsc_comm
from methodcard import method

from patchwork._profiling import PROFILE_TAGS

#: How far the true residual may lie above the tolerance on the preconditioned one.
RESIDUAL_FACTOR = 1.0e3

#: Options of the fallback solve, after the first one diverged.
FALLBACK = {
    "ksp_type": "gmres",
    "ksp_gmres_restart": 100,
    "pc_type": "bjacobi",
    "sub_pc_type": "ilu",
    "ksp_max_it": 10000,
}


def petsc() -> Any:
    """``petsc4py.PETSc``, initialized; an ImportError that says how to get it."""
    try:
        from petsc4py import PETSc  # pyright: ignore[reportMissingImports]
    except ImportError as error:
        raise ImportError(
            'backend="petsc" needs petsc4py: `pip install patchwork-amr[petsc]` '
            "(or `conda install -c conda-forge petsc4py`)"
        ) from error
    return PETSc


def has_petsc() -> bool:
    """Whether petsc4py can be imported."""
    try:
        petsc()
    except ImportError:
        return False
    return True


def _has_package(PETSc: Any, name: str) -> bool:  # noqa: N803
    """Whether PETSc was built with an external package (e.g. ``"hypre"``)."""
    try:
        return bool(PETSc.Sys.hasExternalPackage(name))
    except AttributeError:  # an older petsc4py
        return False


@method(
    equations={
        "krylov": r"\text{CG if symmetric, else GMRES}, \qquad \|r_k\| \le \texttt{rtol}\,\|b\| \ (10^{-10}), \quad \texttt{ksp\_max\_it} = 2000",
        "preconditioner": r"M^{-1} = \text{BoomerAMG (hypre) if available, else GAMG}",
        "fallback": r"\text{on divergence: GMRES}(100) + \text{block Jacobi with ILU per block, from } x_0 = 0, \ 10^4 \text{ iterations}",
    },
    assumptions=(
        "each rank assembles the rows of the unknowns it owns, contiguous in the global numbering, into an `MPIAIJ` matrix",
        "the previous solution is the initial guess (`reset()` zeroes it); the residual norm is PETSc's default for the method",
        r"a solution is accepted only if its true residual is below $10^3\,(\texttt{rtol}\,\|b\| + \epsilon\,\|A\|_\infty \|x\|)$; otherwise the fallback, then an error",
        "options in code override the command line, which overrides the defaults; the solution is scattered to every rank (`solve`) or kept on its rows (`solve_local`)",
    ),
    references=(
        "[S. Balay et al., PETSc/TAO Users Manual, ANL-21/39](https://publications.anl.gov/anlpubs/2023/04/181821.pdf)",
        "[Dalcin, Paz, Kler and Cosimo, Adv. Water Resour. 34, 1124 (2011)](https://doi.org/10.1016/j.advwatres.2011.04.013): petsc4py",
        "[Henson and Yang, Appl. Numer. Math. 41, 155 (2002)](https://doi.org/10.1016/S0168-9274(01)00115-5): BoomerAMG",
        "[PCGAMG](https://petsc.org/main/manualpages/PC/PCGAMG)",
    ),
)
class PetscSystem:
    """Rows of a square sparse system on every rank, solved together with PETSc.

    ``rows`` holds this rank's rows, ``(k, N)`` with columns in the global
    numbering, where rank ``r`` owns rows ``offsets[r]:offsets[r + 1]`` (its
    ``k``). ``comm`` is the communicator of all ranks that take part (an mpi4py
    communicator or maybempi's serial one). ``symmetric`` picks conjugate
    gradients, otherwise GMRES. ``options`` are PETSc options without the
    leading dash and prefix, e.g. ``{"pc_type": "gamg", "ksp_rtol": 1e-8}``.
    Collective over ``comm``.

    Attributes:
        iterations: The Krylov iterations of the last solve.
        fell_back: Whether the last solve needed the fallback solver.
    """

    def _solver(self, defaults: dict[str, Any], options: dict[str, Any]) -> Any:
        """A KSP from the defaults, the options database and ``options``, set up."""
        PETSc = petsc()  # noqa: N806
        database = PETSc.Options()
        added = []
        for key, value in {**defaults, **options}.items():
            name = self._prefix + key
            # the command line overrides the defaults, `options` override both
            if key in options or not database.hasName(name):
                database.setValue(name, value)
                added.append(name)
        try:
            ksp = PETSc.KSP().create(comm=self.comm)
            ksp.setOptionsPrefix(self._prefix)
            ksp.setOperators(self.matrix)
            ksp.setFromOptions()
            ksp.setInitialGuessNonzero(True)
            # the solvers inside the preconditioner (sub_, mg_levels_, ...) read their
            # options only here
            ksp.setUp()
            ksp.setUpOnBlocks()
        finally:
            for name in added:
                database.delValue(name)
        return ksp

    @sp.profile("patchwork.petsc_setup", tags=PROFILE_TAGS)
    def __init__(
        self,
        rows: sparse.csr_matrix,
        comm: Any,
        *,
        symmetric: bool = False,
        options: Mapping[str, Any] | None = None,
        prefix: str = "patchwork_",
        rtol: float = 1.0e-10,
    ) -> None:
        """Build the matrix and the solver; the preconditioner is set up here too."""
        PETSc = petsc()  # noqa: N806 - PETSc's own name
        self.comm = petsc_comm(comm)  # COMM_SELF for maybempi's serial stand-in
        size = self.comm.getSize()
        rows = sparse.csr_matrix(rows)
        rows.sum_duplicates()
        rows.sort_indices()
        local, total = np.shape(rows)
        counts = comm.allgather(local) if size > 1 else [local]
        self.offsets = np.concatenate(([0], np.cumsum(counts)))
        if self.offsets[-1] != total:
            raise ValueError(
                f"the ranks hold {self.offsets[-1]} rows of a system of {total} unknowns"
            )
        integer, scalar = PETSc.IntType, PETSc.ScalarType
        self.matrix = PETSc.Mat().createAIJ(
            size=((local, total), (local, total)),
            csr=(
                rows.indptr.astype(integer),
                rows.indices.astype(integer),
                rows.data.astype(scalar),
            ),
            comm=self.comm,
        )
        self.matrix.assemble()
        if symmetric:
            self.matrix.setOption(PETSc.Mat.Option.SYMMETRIC, True)
        self._x, self._b = self.matrix.createVecs()
        self._x.set(0.0)
        self._gather: Any = None  # the scatter to every rank, made on the first `solve`

        defaults: dict[str, Any] = {
            "ksp_type": "cg" if symmetric else "gmres",
            "ksp_rtol": rtol,
            "ksp_atol": 0.0,
            "ksp_max_it": 2000,
            "pc_type": "hypre" if _has_package(PETSc, "hypre") else "gamg",
        }
        if defaults["pc_type"] == "hypre":
            defaults["pc_hypre_type"] = "boomeramg"
        self._rtol = float(dict(options or {}).get("ksp_rtol", rtol))
        self._matrix_norm = self.matrix.norm(PETSc.NormType.NORM_INFINITY)
        self._prefix = prefix
        self.ksp = self._solver(defaults, dict(options or {}))
        self.iterations = 0
        self.fell_back = False

    def _solved(self) -> bool:
        """Whether the true residual confirms the solution, which the Krylov method does not.

        PETSc stops on the preconditioned residual, and with a poor preconditioner that is
        small for a wrong solution. The bound is loose: a residual `RESIDUAL_FACTOR` times
        the tolerance, or the round-off of the product of the matrix and the solution.
        """
        residual = self._b.duplicate()
        self.matrix.mult(self._x, residual)
        residual.axpy(-1.0, self._b)
        roundoff = np.finfo(float).eps * self._matrix_norm * self._x.norm()
        bound = RESIDUAL_FACTOR * (self._rtol * self._b.norm() + roundoff)
        # `<=` is false for a solution with NaN
        return bool(residual.norm() <= bound)

    def reset(self) -> None:
        """Start the next solve from zero instead of the previous solution."""
        self._x.set(0.0)

    @sp.profile("patchwork.petsc_solve", tags=PROFILE_TAGS)
    def solve_local(self, right_hand_side: np.ndarray) -> np.ndarray:
        """Solve for this rank's rows of the right-hand side; this rank's rows of the solution.

        Nothing is gathered: memory stays proportional to the rows a rank
        holds. The previous solution is the initial guess. Collective.
        """
        b = self._b.getArray()
        b[...] = np.asarray(right_hand_side, dtype=float)
        self._b.stateIncrease()  # PETSc keeps the norm of a vector written like this
        self.fell_back = False
        self.ksp.solve(self._b, self._x)
        reason = self.ksp.getConvergedReason()
        iterations = self.ksp.getIterationNumber()
        solved = reason > 0 and self._solved()
        if reason > 0 and not solved:
            # often only somewhat above the bound (strong anisotropy): go on from there
            self.ksp.setTolerances(rtol=1.0e-2 * self._rtol)
            self.ksp.solve(self._b, self._x)
            self.ksp.setTolerances(rtol=self._rtol)
            iterations += self.ksp.getIterationNumber()
            solved = self._solved()
        if not solved:
            self.fell_back = True
            fallback = self._solver({**FALLBACK, "ksp_rtol": self._rtol}, {})
            self._x.set(0.0)
            fallback.solve(self._b, self._x)
            second = fallback.getConvergedReason()
            if second < 0 or not self._solved():
                raise RuntimeError(
                    f"PETSc did not converge (reason {reason}, then {second} with "
                    "GMRES and block Jacobi; a positive reason is a small preconditioned "
                    "residual that the true one does not confirm)"
                )
            self.iterations = fallback.getIterationNumber()
        else:
            self.iterations = iterations
        return self._x.getArray().copy()

    def solve(self, right_hand_side: np.ndarray) -> np.ndarray:
        """Solve for this rank's rows of the right-hand side; the solution on every rank.

        `solve_local`, then the solution gathered to every rank. Collective.
        """
        self.solve_local(right_hand_side)
        if self._gather is None:
            self._gather, self._everywhere = petsc().Scatter.toAll(self._x)
        self._gather.scatter(self._x, self._everywhere)
        return self._everywhere.getArray().copy()
