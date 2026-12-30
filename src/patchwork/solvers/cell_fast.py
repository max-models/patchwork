"""Compiled structured-cell assembly and matrix-free geometric multigrid.

This is the fast path of `CellOperator` for a single nested central patch per
level on an isotropic uniform 2D Cartesian hierarchy: the operator is assembled
on the dense patch grids by `cell_level_setup` and applied matrix-free by
`cell_level_apply`; `cell_solve` runs a right-preconditioned BiCGStab whose
preconditioner is a V-cycle of rediscretised nested-patch and coarsened levels.
A float32 V-cycle is used while the outer Krylov iteration and the fine
operator stay in float64, so the answer meets the float64 tolerance and the
memory and solve budgets.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import nullcontext
from typing import Any

import numpy as np
from scipy.linalg import blas, cholesky_banded
from threadpoolctl import ThreadpoolController

from patchwork.kernels.cell_hierarchy_coeff import kernel as hierarchy_kernel
from patchwork.kernels.cell_level_apply import kernel as level_apply_kernel
from patchwork.kernels.cell_level_setup import kernel as level_setup_kernel
from patchwork.kernels.cell_solve import kernel as solve_kernel
from patchwork.kernels.cell_solve.cell_solve_numpy import coarsest_solve
from patchwork.kernels.cell_transfer import kernel as transfer_kernel
from patchwork.kernels.cell_vector import kernel as vector_kernel
from patchwork.kernels.csr_apply import kernel as csr_apply
from patchwork.kernels.csr_smooth import kernel as csr_smooth
from patchwork.solvers.warm_start import SolutionHistory
from patchwork.spaces.boundaries import Dirichlet, Neumann

_ddot: Any = getattr(blas, "ddot")  # noqa: B009
_daxpy: Any = getattr(blas, "daxpy")  # noqa: B009
_dnrm2: Any = getattr(blas, "dnrm2")  # noqa: B009

SIDE_BITS = (("x_lower", 1), ("x_upper", 2), ("y_lower", 4), ("y_upper", 8))


def _scalar(value: Any) -> float | None:
    """A finite real constant value, or None for callables, arrays and complex."""
    if callable(value):
        return None
    try:
        array = np.asarray(value)
    except Exception:  # noqa: BLE001
        return None
    if array.ndim != 0 or np.iscomplexobj(array):
        return None
    result = float(array)
    if not math.isfinite(result):
        return None
    return result


def parse_conditions(
    faces: Mapping[str, Any],
) -> tuple[int, list[tuple[int, str, float]]] | None:
    """The Dirichlet bit mask and scalar boundary constants of a CellOperator."""
    mask = 0
    specs: list[tuple[int, str, float]] = []
    for name, bit in SIDE_BITS:
        condition = faces.get(name)
        if isinstance(condition, Dirichlet):
            value = _scalar(condition.value)
            if value is None:
                return None
            mask |= bit
            specs.append((bit, "D", value))
        elif isinstance(condition, Neumann):
            value = _scalar(condition.gradient)
            if value is None:
                return None
            specs.append((bit, "N", value))
        else:
            return None
    return mask, specs


def uniform_sizes(n: int) -> list[int]:
    """The cells per axis of the levels below the base patch; the last is solved directly."""
    sizes: list[int] = []
    while n > 4 and n % 2 == 0:
        n //= 2
        sizes.append(n)
    return sizes


def band_factor(diag: np.ndarray, sx: np.ndarray, sy: np.ndarray, n: int) -> np.ndarray:
    """The factors ``L D L^T`` of the 5-point matrix of ``n x n`` cells, for `coarsest_solve`.

    Row ``j`` holds ``1 / D_j`` and the ``n`` entries of column ``j`` of ``L`` below its
    unit diagonal, in single precision.
    """
    m = n * n
    matrix = np.zeros((m, n + 1))  # row j: the entries (j, j) to (j + n, j)
    matrix[:, 0] = diag
    matrix[:, 1] = -sy.astype(float)
    matrix[n - 1 :: n, 1] = 0.0
    matrix[: m - n, n] = -sx[: m - n].astype(float)
    try:
        factor = cholesky_banded(matrix.T, lower=True, check_finite=False).T
        pivots = factor[:, 0] ** 2
        factor = factor / factor[:, :1]
    except np.linalg.LinAlgError:
        # a negative reaction, or one that the float32 diagonal rounds away
        least = float(np.finfo(np.float32).eps) * float(np.abs(diag).max())
        factor, pivots = np.zeros_like(matrix), np.empty(m)
        rest = np.zeros((n + 1, n + 1))  # what is left of the next rows and columns
        for j in range(m):
            column = rest[:, 0] + matrix[j]
            pivot = column[0]
            if abs(pivot) < least:
                pivot = math.copysign(least, pivot)
            pivots[j] = pivot
            factor[j] = column / pivot
            rest[:-1, :-1] = rest[1:, 1:] - np.outer(factor[j, 1:], column[1:])
    factor[:, 0] = 1.0 / pivots
    return factor.astype(np.float32)


def central_nested_eligible(
    hierarchy: Any,
    *,
    embedded: Any,
    component: str,
    reaction: np.ndarray | float,
) -> bool:
    """Whether the hierarchy is a nested central 2D square-patch hierarchy."""
    if embedded:
        return False
    if component != "scalar" or hierarchy.ndim != 2:
        return False
    if hierarchy.refinement_ratio != 2:
        return False
    if hierarchy.mapped or hierarchy.graded or hierarchy.cylindrical:
        return False
    if any(bool(flag) for flag in hierarchy.periodic):
        return False
    n = int(hierarchy.base_shape[0])
    if int(hierarchy.base_shape[1]) != n or n % 4 or n < 4:
        return False
    bounds = hierarchy.bounds
    width_x = float(bounds[0][1]) - float(bounds[0][0])
    width_y = float(bounds[1][1]) - float(bounds[1][0])
    dx, dy = width_x / n, width_y / n
    if abs(dx - dy) > 1.0e-13 * max(abs(dx), abs(dy), 1.0):
        return False
    max_level = int(hierarchy.max_level)
    if len(hierarchy.patches) != max_level + 1:
        return False
    for level in range(max_level + 1):
        patches = hierarchy.patches_at_level(level)
        if len(patches) != 1:
            return False
        patch = patches[0]
        if tuple(int(v) for v in patch.shape) != (n, n):
            return False
        size = n * (1 << level)
        lo = (size - n) // 2
        expected = ((lo, lo + n), (lo, lo + n))
        if tuple(tuple(int(v) for v in pair) for pair in patch.box) != expected:
            return False
    values = np.asarray(reaction)
    if np.iscomplexobj(values) or values.size != 1:
        return False
    return True


#: The iterations after which `CompiledCellSolver` gives up and `CellOperator` goes on
#: with the general multigrid: it needs about 20 where a jump of the coefficient
#: brings the compiled one to this.
MAX_COMPILED_ITERATIONS = 60


#: Up to this many cells per axis the coarsest level is solved with its dense inverse, above
#: with a banded factor, which costs ``2 n^3`` operations instead of ``n^4``: as long at 15,
#: 5 times less at 41, 30 times less at 57.
DENSE_COARSEST_CELLS = 16

#: The same with a negative reaction. The factor of an indefinite matrix has no pivoting and
#: loses up to two digits: at 180 x 180 cells and a reaction of -1000 the solve broke down
#: with it. The inverse of 64 x 64 cells takes 64 MB, so larger levels have the factor.
DENSE_INDEFINITE_CELLS = 64

#: The residual, in units of the rounding error of its terms, at which a multigrid
#: solve ends although it is above ``rtol``. An LU leaves about 0.3 to 0.5.
ROUNDING = 4.0


#: The OpenMP pools of the process, found once the kernels are loaded.
_OPENMP: list[ThreadpoolController] = []


def _threads(count: int | None) -> Any:
    """A context in which the kernels run on ``count`` threads; as they are for ``None``."""
    if count is None:
        return nullcontext()
    if not _OPENMP:
        solve_kernel.selected()  # loads the OpenMP library with the kernel
        _OPENMP.append(ThreadpoolController())
    return _OPENMP[0].limit(limits=count, user_api="openmp")


class NotConvergedError(RuntimeError):
    """The compiled solver did not reach its tolerance."""


class ZeroDiagonalError(NotConvergedError):
    """The smoother has no diagonal: a negative reaction cancels it, or the row is empty."""


#: Up to this share of the reaction the diagonal counts as cancelled by it: what the
#: float32 levels leave of a difference that is zero.
CANCELLED_DIAGONAL = 1.0e-5


#: The largest coarsest operator inverted densely by `CompiledCellCycle`; above it the
#: cycle uses the V-cycle's sparse factorization.
DENSE_CYCLE_COARSEST = 256


def _csr_arrays(matrix: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A CSR matrix as contiguous 32-bit pointers and indices with double values."""
    csr = matrix.tocsr()
    return (
        np.ascontiguousarray(csr.indptr, dtype=np.int32),
        np.ascontiguousarray(csr.indices, dtype=np.int32),
        np.ascontiguousarray(csr.data, dtype=np.float64),
    )


class CompiledCellCycle:
    """A Chebyshev cell multigrid V-cycle in the compiled CSR kernels.

    The levels and transfers are those of a `VCycle` with ``smoother="chebyshev"``
    and point-Jacobi smoothing on every level (no line smoother). `csr_smooth` runs
    the Chebyshev steps, `csr_apply` the residuals, restrictions and prolongations,
    on the cycle's threads; a small coarsest operator is inverted densely and a
    larger one solved by the V-cycle's sparse factorization. Values stay in double
    precision.
    """

    def __init__(self, vcycle: Any) -> None:
        """Copy the operators, transfers and smoother intervals of ``vcycle``."""
        tests = [level.chebyshev and level._lines is None for level in vcycle.levels]
        if not all(tests):
            raise ValueError("the compiled cycle needs Chebyshev point smoothing")
        self.num_levels = vcycle.num_levels
        self.threads = vcycle.num_threads
        operators = [level.matrix for level in vcycle.levels]
        operators.append(vcycle._coarsest_operator)
        self.matrices = [_csr_arrays(matrix) for matrix in operators]
        self.prolongations = [
            _csr_arrays(interpolation) for interpolation in vcycle.interpolations
        ]
        self.restrictions = [
            _csr_arrays(interpolation.T) for interpolation in vcycle.interpolations
        ]
        self.inverse_diagonal = [
            np.ascontiguousarray(level.inverse_diagonal, dtype=np.float64)
            for level in vcycle.levels
        ]
        self.theta: list[float] = []
        self.step_counts = [int(level.steps) for level in vcycle.levels]
        self.coefficients: list[list[tuple[float, float]]] = []
        for level in vcycle.levels:
            theta = 0.5 * (level.upper + level.lower)
            delta = 0.5 * (level.upper - level.lower)
            sigma = theta / delta
            rho = 1.0 / sigma
            steps: list[tuple[float, float]] = []
            for _ in range(1, level.steps):
                rho_next = 1.0 / (2.0 * sigma - rho)
                steps.append((rho_next * rho, 2.0 * rho_next / delta))
                rho = rho_next
            self.theta.append(theta)
            self.coefficients.append(steps)
        size = int(np.shape(vcycle._coarsest_operator)[0])
        self.coarse: np.ndarray | None = None
        self._coarsest_solve = None
        if size <= DENSE_CYCLE_COARSEST:
            self.coarse = np.ascontiguousarray(
                np.linalg.inv(vcycle._coarsest_operator.toarray()), dtype=np.float64
            )
        else:
            self._coarsest_solve = vcycle._coarsest_solve
        sizes = [int(np.shape(matrix)[0]) for matrix in operators]
        self.x = [np.zeros(size) for size in sizes]
        self.step = [np.zeros(size) for size in sizes[:-1]]
        self.right_hand_side = [np.zeros(size) for size in sizes]
        self.residual = [np.zeros(size) for size in sizes[:-1]]

    def _smooth(self, level: int, zero: bool) -> None:
        """Chebyshev smoothing of ``right_hand_side[level]`` into ``x[level]``."""
        if self.step_counts[level] < 1:
            if zero:
                self.x[level].fill(0.0)
            return
        pointers, index, values = self.matrices[level]
        inverse = self.inverse_diagonal[level]
        right = self.right_hand_side[level]
        step = self.step[level]
        solution = self.x[level]
        csr_smooth(
            pointers,
            index,
            values,
            inverse,
            0.0,
            1.0 / self.theta[level],
            int(zero),
            self.threads,
            right,
            step,
            solution,
        )
        for keep, scale in self.coefficients[level]:
            csr_smooth(
                pointers,
                index,
                values,
                inverse,
                keep,
                scale,
                0,
                self.threads,
                right,
                step,
                solution,
            )

    def cycle(self, right_hand_side: np.ndarray) -> np.ndarray:
        """One V-cycle from zero for ``right_hand_side``."""
        self.right_hand_side[0][:] = right_hand_side
        last = self.num_levels - 1
        for level in range(last):
            self._smooth(level, zero=True)
            pointers, index, values = self.matrices[level]
            residual = self.residual[level]
            np.copyto(residual, self.right_hand_side[level])
            csr_apply(
                pointers,
                index,
                values,
                1.0,
                -1.0,
                self.threads,
                self.x[level],
                residual,
            )
            pointers, index, values = self.restrictions[level]
            csr_apply(
                pointers,
                index,
                values,
                0.0,
                1.0,
                self.threads,
                residual,
                self.right_hand_side[level + 1],
            )
        if self.coarse is not None:
            np.matmul(self.coarse, self.right_hand_side[last], out=self.x[last])
        else:
            assert self._coarsest_solve is not None
            self.x[last][:] = self._coarsest_solve(self.right_hand_side[last])
        for level in range(last - 1, -1, -1):
            pointers, index, values = self.prolongations[level]
            csr_apply(
                pointers,
                index,
                values,
                1.0,
                1.0,
                self.threads,
                self.x[level + 1],
                self.x[level],
            )
            self._smooth(level, zero=False)
        return self.x[0].copy()


class CompiledCellSolver:
    """Structured cell assembly and compiled multigrid preconditioner.

    The finest level has ``p`` dense patches of ``n x n`` cells (the patch
    levels ``0..p-1``); dropping the finest patch gives the next composite
    level, and the base patch is coarsened uniformly by two while its extent
    is even and larger than four cells. The coarsest level is solved directly:
    with its dense inverse up to `DENSE_COARSEST_CELLS` cells per axis (with a negative
    reaction `DENSE_INDEFINITE_CELLS`), with a banded factor above.
    """

    # Assembly ------------------------------------------------------------------#
    def _make_ring(self) -> np.ndarray:
        n = self.n
        ring = np.ones((n, n), dtype=bool)
        lo, hi = n // 4, 3 * n // 4
        ring[lo:hi, lo:hi] = False
        return ring

    def _setup_into(
        self,
        coeff: np.ndarray,
        p: int,
        boundary_mask: int,
        compute_inv: int,
        sx: np.ndarray,
        sy: np.ndarray,
        diag: np.ndarray,
        inv: np.ndarray,
        n: int,
        vol0: float,
    ) -> None:
        level_setup_kernel(
            coeff,
            sx,
            sy,
            diag,
            inv,
            n,
            p,
            vol0,
            self.reaction,
            self.arithmetic,
            int(self.symmetric),
            boundary_mask,
            int(compute_inv),
        )

    def _check_rows(self, diag: np.ndarray) -> None:
        n = self.n
        nc = n * n
        zero = 0
        for layer in range(self.npatches):
            view = diag[layer * nc : (layer + 1) * nc].reshape((n, n))
            values = view[self._ring] if layer < self.npatches - 1 else view
            # the couplings of a cell add up to the diagonal without the reaction
            limit = CANCELLED_DIAGONAL * max(-self.reaction, 0.0)
            cancelled = np.abs(values) <= limit * self.vol0 * 0.25**layer
            zero += int(np.count_nonzero(cancelled))
        if zero:
            raise ZeroDiagonalError(f"the diagonal of {zero} unknowns is zero")

    def _compact_cf(self, coeff: np.ndarray, p: int) -> np.ndarray:
        """The compact fine/coarse coefficient pairs of every coarse-fine face."""
        n = self.n
        if p < 2:
            return np.zeros(0, dtype=coeff.dtype)
        view = coeff[: p * n * n].reshape((p, n, n))
        lo, hi = n // 4, 3 * n // 4
        t = np.arange(n)
        m = t // 2
        cj = lo + m
        ci = lo + m
        out = np.empty((p - 1, n, 4, 2), dtype=coeff.dtype)
        for layer in range(p - 1):
            fine = view[layer + 1]
            coarse = view[layer]
            out[layer, :, 0, 0] = fine[0, :]
            out[layer, :, 0, 1] = coarse[lo - 1, cj]
            out[layer, :, 1, 0] = fine[n - 1, :]
            out[layer, :, 1, 1] = coarse[hi, cj]
            out[layer, :, 2, 0] = fine[:, 0]
            out[layer, :, 2, 1] = coarse[ci, lo - 1]
            out[layer, :, 3, 0] = fine[:, n - 1]
            out[layer, :, 3, 1] = coarse[ci, hi]
        return np.ascontiguousarray(out).ravel()

    def _side_coeff(self, coeff_d: np.ndarray) -> np.ndarray:
        """The base-level coefficients on the four sides of the domain."""
        n = self.n
        view = coeff_d[: n * n].reshape((n, n))
        sides = np.empty((4, n), dtype=np.float64)
        sides[0] = view[0, :]
        sides[1] = view[n - 1, :]
        sides[2] = view[:, 0]
        sides[3] = view[:, n - 1]
        return sides

    def _build_coarse_inverse(self) -> None:
        last = self.levels[-1]
        n = last["n"]
        m = last["dense"]
        diag = last["diag"]
        sx = last["sx"]
        sy = last["sy"]
        if last["band"]:
            last["coarse_inv"][:] = band_factor(diag, sx, sy, n).ravel()
            return
        matrix = np.zeros((m, m), dtype=np.float64)
        rows = np.arange(m)
        matrix[rows, rows] = diag.astype(np.float64)
        for i in range(n):
            for j in range(n):
                fid = i * n + j
                if i + 1 < n:
                    nid = fid + n
                    s = float(sx[fid])
                    matrix[fid, nid] -= s
                    matrix[nid, fid] -= s
                if j + 1 < n:
                    nid = fid + 1
                    s = float(sy[fid])
                    matrix[fid, nid] -= s
                    matrix[nid, fid] -= s
        if m:
            try:
                inverse = np.linalg.inv(matrix)
            except np.linalg.LinAlgError:
                # no fixed side and a reaction that the float32 diagonal rounds away: without
                # the constant the solve may not converge, and the general solver takes over
                inverse = np.linalg.pinv(matrix)
            last["coarse_inv"][:] = inverse.astype(np.float32).ravel()
        else:  # pragma: no cover - the hierarchy always has cells
            last["coarse_inv"][:] = 0.0

    def _update_boundary_rhs(self) -> None:
        n = self.n
        ids_parts: list[np.ndarray] = []
        coeff_parts: list[np.ndarray] = []
        # ndarray C order: dense id = i*n + j (i=x, j=y)
        for bit, kind, value in self.condition_specs:
            if bit == 1:  # x_lower: i = 0
                idx = np.arange(n, dtype=np.int64)
                side = 0
            elif bit == 2:  # x_upper: i = n - 1
                idx = (n - 1) * n + np.arange(n, dtype=np.int64)
                side = 1
            elif bit == 4:  # y_lower: j = 0
                idx = np.arange(n, dtype=np.int64) * n
                side = 2
            else:  # y_upper: j = n - 1
                idx = np.arange(n, dtype=np.int64) * n + (n - 1)
                side = 3
            factor = 2.0 * value if kind == "D" else self.dx * value
            if factor == 0.0:
                continue
            ids_parts.append(idx)
            coeff_parts.append(self._side_values[side] * factor)
        if ids_parts:
            self.boundary_idx = np.concatenate(ids_parts)
            self.boundary_val = np.concatenate(coeff_parts)
        else:
            self.boundary_idx = np.zeros(0, dtype=np.int64)
            self.boundary_val = np.zeros(0, dtype=np.float64)

    def _build(self, diffusion: np.ndarray) -> None:
        n, p = self.n, self.npatches
        nc = n * n
        counts = [
            nc - (n // 2) * (n // 2) if layer < p - 1 else nc for layer in range(p)
        ]
        offsets = np.zeros(p + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(counts, dtype=np.int64)
        if diffusion.shape != (int(offsets[-1]),):
            raise ValueError(
                f"expected {int(offsets[-1])} leaf cells, got {diffusion.shape}"
            )
        coeff_d = np.empty(p * nc, dtype=np.float64)
        hierarchy_kernel(diffusion, coeff_d, n, p, offsets)
        coeff_f = np.empty(p * nc, dtype=np.float32)
        coeff_f[:] = coeff_d
        self._leaf_offsets = offsets
        self._ring = self._make_ring()
        self.m = int(p * nc)
        self.n_leaf = int(offsets[-1])
        self._side_values = self._side_coeff(coeff_d)
        cf_d = self._compact_cf(coeff_d, p)
        cf_f = self._compact_cf(coeff_f, p)
        cf_stride = 8 * n
        # outer double operator
        self.outer_cf = cf_d
        outer_sx = np.empty(p * nc, dtype=np.float64)
        outer_sy = np.empty(p * nc, dtype=np.float64)
        self._setup_into(
            coeff_d[: p * nc],
            p,
            self.boundary_mask,
            2,
            outer_sx,
            outer_sy,
            outer_sx,
            outer_sx,
            n,
            self.vol0,
        )
        self.outer_sx, self.outer_sy = outer_sx, outer_sy

        # Work out the packed float32 layout of all preconditioner levels.
        specs: list[dict[str, Any]] = []
        uniform_ns = uniform_sizes(n)
        cursor = 0

        def allocate(size: int) -> int:
            nonlocal cursor
            off = cursor
            cursor += int(size)
            return off

        for level_p in range(p, 0, -1):
            dense = level_p * nc
            cf_len = cf_stride * (level_p - 1)
            entry: dict[str, Any] = {
                "kind": "composite",
                "n": n,
                "P": level_p,
                "dense": dense,
                "sx": allocate(dense),
                "sy": allocate(dense),
                "diag": allocate(dense),
                "cf": allocate(cf_len),
                "buf0": allocate(dense),
                "buf1": allocate(dense),
                "rhs": None if not specs else allocate(dense),
            }
            specs.append(entry)
        for un in uniform_ns:
            dense = un * un
            entry = {
                "kind": "uniform",
                "n": un,
                "P": 1,
                "dense": dense,
                "sx": allocate(dense),
                "sy": allocate(dense),
                "diag": allocate(dense),
                "cf": allocate(0),
                "buf0": allocate(dense),
                "buf1": allocate(dense),
                "rhs": allocate(dense),
            }
            specs.append(entry)
        last_dense = specs[-1]["dense"]
        most = DENSE_INDEFINITE_CELLS if self.reaction < 0 else DENSE_COARSEST_CELLS
        band = specs[-1]["n"] if specs[-1]["n"] > most else 0
        cinv_size = last_dense * (band + 1 if band else last_dense)
        last_cinv = allocate(cinv_size)
        packed = np.empty(cursor, dtype=np.float32)
        meta = np.zeros((len(specs), 16), dtype=np.int64)

        def view(off: int, size: int) -> np.ndarray:
            return packed[off : off + size]

        levels: list[dict[str, Any]] = []
        for layer, entry in enumerate(specs):
            dense = entry["dense"]
            sx = view(entry["sx"], dense)
            sy = view(entry["sy"], dense)
            diag = view(entry["diag"], dense)
            inv = diag
            cf_len = 0 if entry["kind"] == "uniform" else cf_stride * (entry["P"] - 1)
            cf = view(entry["cf"], cf_len)
            if entry["kind"] == "composite":
                self._setup_into(
                    coeff_f[:dense],
                    entry["P"],
                    self.boundary_mask,
                    False,
                    sx,
                    sy,
                    diag,
                    inv,
                    n,
                    self.vol0,
                )
                cf[:] = cf_f[:cf_len]
                level_dict: dict[str, Any] = {
                    "kind": "composite",
                    "n": n,
                    "P": entry["P"],
                    "dense": dense,
                    "vol0": self.vol0,
                    "cf": cf,
                    "sx": sx,
                    "sy": sy,
                    "diag": diag,
                    "inv": inv,
                    "buf0": view(entry["buf0"], dense),
                    "buf1": view(entry["buf1"], dense),
                    "rhs": (
                        view(entry["rhs"], dense)
                        if entry["rhs"] is not None
                        else np.zeros(0, dtype=np.float32)
                    ),
                }
            else:
                un = entry["n"]
                level_dict = {
                    "kind": "uniform",
                    "n": un,
                    "P": 1,
                    "dense": dense,
                    "vol0": self.vol0 * float(4 ** (layer - (p - 1))),
                    "cf": cf,
                    "sx": sx,
                    "sy": sy,
                    "diag": diag,
                    "inv": inv,
                    "buf0": view(entry["buf0"], dense),
                    "buf1": view(entry["buf1"], dense),
                    "rhs": view(entry["rhs"], dense),
                }
            if layer == len(specs) - 1:
                level_dict["coarse_inv"] = view(last_cinv, cinv_size)
                level_dict["band"] = band
            levels.append(level_dict)
            meta[layer] = (
                0 if entry["kind"] == "composite" else 1,
                entry["n"],
                entry["P"],
                dense,
                entry["sx"],
                entry["sy"],
                entry["diag"],
                entry["diag"],
                entry["cf"],
                entry["buf0"],
                entry["buf1"],
                entry["rhs"] if entry["rhs"] is not None else 0,
                last_cinv if layer == len(specs) - 1 else 0,
                last_dense if layer == len(specs) - 1 else 0,
                band if layer == len(specs) - 1 else 0,
                0,
            )
        # Set up the uniform coefficients from the base (last composite) patch.
        prev_coeff = coeff_f[:nc].copy()
        cur_n = n
        cur_vol = self.vol0
        for level in levels:
            if level["kind"] != "uniform":
                continue
            un = level["n"]
            grid = prev_coeff.reshape((cur_n, cur_n))
            coarse = (
                grid[0::2, 0::2]
                + grid[1::2, 0::2]
                + grid[0::2, 1::2]
                + grid[1::2, 1::2]
            ) * np.float32(0.25)
            coeff = np.ascontiguousarray(coarse, dtype=np.float32).ravel()
            cur_vol *= 4.0
            level["vol0"] = cur_vol
            self._setup_into(
                coeff,
                1,
                self.boundary_mask,
                False,
                level["sx"],
                level["sy"],
                level["diag"],
                level["diag"],
                un,
                cur_vol,
            )
            prev_coeff = coeff
            cur_n = un
        # Zero the inactive holes of every level buffer (active data is filled by
        # the kernels; the holes stay zero so vector norms and outer products see 0).
        for layer, level in enumerate(levels):
            ln = level["n"]
            if level["kind"] == "composite" and level["P"] > 1:
                lo, hi = ln // 4, 3 * ln // 4
                for key in ("buf0", "buf1", "rhs"):
                    if layer == 0 and key == "rhs":
                        continue
                    rr = level[key].reshape((level["P"], ln, ln))
                    for patch in range(level["P"] - 1):
                        rr[patch, lo:hi, lo:hi] = 0
        self._check_rows(levels[0]["diag"])
        self._packed = packed
        self._meta = meta.ravel()
        self._stats = np.zeros(4, dtype=np.float64)
        self.levels = levels
        self._update_boundary_rhs()
        self._build_coarse_inverse()

    def __init__(
        self,
        hierarchy: Any,
        cells: Any,
        diffusion: np.ndarray,
        reaction: float,
        faces: Mapping[str, Any],
        coarse_fine: str,
        mean: str,
        *,
        rtol: float = 1.0e-10,
        max_iterations: int = 200,
        smoothing_steps: int = 1,
        restart: int = 4,
        omega: float = 0.82,
        num_threads: int | None = None,
        warm_start: int = 0,
    ) -> None:
        """Assemble the levels and multigrid buffers.

        ``num_threads`` is the team of the kernels, by default OpenMP's own: with other ranks
        on the same cores that is a thread per core in each of them.
        """
        parsed = parse_conditions(faces)
        if parsed is None:
            raise ValueError(
                "the compiled cell solver needs constant boundary conditions"
            )
        self.hierarchy = hierarchy
        self.cells = cells
        self.n = int(hierarchy.base_shape[0])
        self.max_level = int(hierarchy.max_level)
        self.npatches = self.max_level + 1
        self.reaction = float(reaction)
        self.arithmetic = 1 if mean == "arithmetic" else 0
        self.symmetric = bool(coarse_fine == "symmetric" or self.npatches <= 1)
        self.rtol = float(rtol)
        self.max_iterations = min(int(max_iterations), MAX_COMPILED_ITERATIONS)
        self.smoothing_steps = int(smoothing_steps)
        self.extra_smoothing = 0
        self.restart = max(1, int(restart))
        self.omega = float(omega)
        bounds = hierarchy.bounds
        self.dx = (float(bounds[0][1]) - float(bounds[0][0])) / self.n
        self.vol0 = self.dx * self.dx
        self.boundary_mask, self.condition_specs = parsed
        self.iterations = 0
        self.residuals: list[float] = []
        self.last_residual = 0.0
        self.updates = 0
        #: The solutions that the next solve starts from (``warm_start``).
        self.history = SolutionHistory(warm_start)
        #: Whether the last solve took none of its own iterations: the guess was enough.
        self.warm = False
        self._workspace_ready = False
        self.num_threads = num_threads
        with _threads(num_threads):
            self._build(diffusion)
        # Small mutable handle kept for reuse-copy semantics.
        self.vcycle = self

    def _active_mask(self) -> np.ndarray:
        """A temporary dense boolean mask of the active cells."""
        n, p = self.n, self.npatches
        nc = n * n
        mask = np.empty(p * nc, dtype=bool)
        for layer in range(p):
            view = mask[layer * nc : (layer + 1) * nc].reshape((n, n))
            view[:] = self._ring if layer < p - 1 else True
        return mask

    def update(
        self,
        *,
        diffusion: np.ndarray | None = None,
        reaction: float | None = None,
        boundary_mask: int | None = None,
        condition_specs: list[tuple[int, str, float]] | None = None,
    ) -> None:
        """Reassemble on the same layout after a coefficient or condition change."""
        if diffusion is None:
            raise ValueError(
                "the compiled cell solver needs the leaf diffusion to reassemble"
            )
        if reaction is not None:
            self.reaction = float(reaction)
        if condition_specs is not None:
            self.condition_specs = condition_specs
        if boundary_mask is not None:
            self.boundary_mask = int(boundary_mask)
        self.history.clear()
        with _threads(self.num_threads):
            self._build(diffusion)
        self.updates += 1

    def set_conditions(
        self,
        condition_specs: list[tuple[int, str, float]],
        boundary_mask: int,
    ) -> None:
        """Refresh the boundary constants without reassembling the matrix."""
        self.condition_specs = condition_specs
        self.boundary_mask = boundary_mask
        self._update_boundary_rhs()

    # Kernels -------------------------------------------------------------------#
    def _apply_level(
        self,
        level: dict[str, Any],
        x: np.ndarray,
        b: np.ndarray,
        out: np.ndarray,
        mode: int,
        omega: float = 0.0,
    ) -> None:
        level_apply_kernel(
            level["cf"],
            level["sx"],
            level["sy"],
            level["diag"],
            level["inv"],
            x,
            b,
            out,
            level["n"],
            level["P"],
            self.arithmetic,
            int(self.symmetric),
            mode,
            omega,
        )

    def _outer_diag_full(self) -> np.ndarray:
        """Reconstruct the outer diagonal (with its coarse-fine terms) on demand."""
        n, p = self.n, self.npatches
        diag = np.ones((p, n, n), dtype=np.float64)
        sxv = self.outer_sx.reshape((p, n, n))
        syv = self.outer_sy.reshape((p, n, n))
        for layer in range(p):
            vol = self.vol0 * (0.25**layer)
            d = np.full((n, n), self.reaction * vol, dtype=np.float64)
            d += sxv[layer]
            d += syv[layer]
            if n > 1:
                d[1:, :] += sxv[layer, :-1, :]
                d[:, 1:] += syv[layer, :, :-1]
            if layer == 0:
                if self.boundary_mask & 1:
                    d[0, :] += 2.0 * self._side_values[0]
                if self.boundary_mask & 2:
                    d[-1, :] += 2.0 * self._side_values[1]
                if self.boundary_mask & 4:
                    d[:, 0] += 2.0 * self._side_values[2]
                if self.boundary_mask & 8:
                    d[:, -1] += 2.0 * self._side_values[3]
            diag[layer] = d
        if p < 2:
            return diag.ravel()
        lo, hi = n // 4, 3 * n // 4
        t = np.arange(n)
        m = t // 2
        cj = lo + m
        ci = lo + m
        lower = (t & 1) == 0
        cf = self.outer_cf.reshape((p - 1, n, 4, 2))
        for layer in range(p - 1):
            fine = diag[layer + 1]
            coarse = diag[layer]
            for side in range(4):
                af = cf[layer, :, side, 0]
                ac = cf[layer, :, side, 1]
                total = af + ac
                if self.arithmetic:
                    S = 0.5 * (af + ac)
                else:
                    safe = np.where(total > 0, total, 1.0)
                    S = np.where(total > 0, 2.0 * af * ac / safe, 0.0)
                if side == 0:
                    fi, fj = np.zeros(n, int), t
                    ci_, cj_ = np.full(n, lo - 1), cj
                    bi, bj = np.full(n, lo - 1), cj - 1
                    ai, aj = np.full(n, lo - 1), cj + 1
                elif side == 1:
                    fi, fj = np.full(n, n - 1), t
                    ci_, cj_ = np.full(n, hi), cj
                    bi, bj = np.full(n, hi), cj - 1
                    ai, aj = np.full(n, hi), cj + 1
                elif side == 2:
                    fi, fj = t, np.zeros(n, int)
                    ci_, cj_ = ci, np.full(n, lo - 1)
                    bi, bj = ci - 1, np.full(n, lo - 1)
                    ai, aj = ci + 1, np.full(n, lo - 1)
                else:
                    fi, fj = t, np.full(n, n - 1)
                    ci_, cj_ = ci, np.full(n, hi)
                    bi, bj = ci - 1, np.full(n, hi)
                    ai, aj = ci + 1, np.full(n, hi)
                if self.symmetric:
                    Ssym = (2.0 / 3.0) * S
                    wc = 15.0 / 16.0
                    wb = np.where(lower, 5.0 / 32.0, -3.0 / 32.0)
                    wa = np.where(lower, -3.0 / 32.0, 5.0 / 32.0)
                    np.add.at(fine, (fi, fj), Ssym)
                    np.add.at(coarse, (ci_, cj_), Ssym * wc * wc)
                    np.add.at(coarse, (bi, bj), Ssym * wb * wb)
                    np.add.at(coarse, (ai, aj), Ssym * wa * wa)
                else:
                    np.add.at(fine, (fi, fj), (1.0 / 3.0) * S)
                    np.add.at(coarse, (ci_, cj_), 0.5 * S)
        return diag.ravel()

    def _apply_outer(self, x: np.ndarray, out: np.ndarray) -> None:
        diag = self._outer_diag_full()
        level_apply_kernel(
            self.outer_cf,
            self.outer_sx,
            self.outer_sy,
            diag,
            diag,
            x,
            x,
            out,
            self.n,
            self.npatches,
            self.arithmetic,
            int(self.symmetric),
            0,
            0.0,
        )

    def _vcycle(self, idx: int, b: np.ndarray) -> np.ndarray:
        level = self.levels[idx]
        if idx + 1 == len(self.levels):
            out = level["buf0"]
            out[:] = coarsest_solve(
                level["coarse_inv"], level["dense"], level["band"], b
            )
            return out
        x = level["buf0"]
        work = level["buf1"]
        extra = 1 if idx >= 2 and self.smoothing_steps > 0 else 0
        nu = self.smoothing_steps + extra
        if nu >= 1:
            self._apply_level(level, b, b, x, 3, self.omega)
            for _ in range(1, nu):
                self._apply_level(level, x, b, work, 2, self.omega)
                x, work = work, x
        else:
            x.fill(0.0)
        self._apply_level(level, x, b, work, 1)
        child = self.levels[idx + 1]
        child_b = child["rhs"]
        if child["kind"] == "composite":
            transfer_kernel(
                work, child_b, level["n"], level["P"], 1, self.boundary_mask
            )
        else:
            transfer_kernel(work, child_b, level["n"], 1, 3, self.boundary_mask)
        child_x = self._vcycle(idx + 1, child_b)
        if child["kind"] == "composite":
            transfer_kernel(child_x, x, level["n"], level["P"], 4, self.boundary_mask)
        else:
            transfer_kernel(child_x, x, level["n"], 1, 5, self.boundary_mask)
        self._apply_level(level, x, b, work, 2, self.omega)
        for _ in range(extra):
            self._apply_level(level, work, b, x, 2, self.omega)
            x, work = work, x
        return work

    def _ensure_workspace(self) -> None:
        if self._workspace_ready:
            return
        m = self.m
        self._x = np.empty(m, dtype=np.float64)
        self._r = np.empty(m, dtype=np.float64)
        self._p = np.empty(m, dtype=np.float64)
        self._v = np.empty(m, dtype=np.float64)
        self._z = np.empty(m, dtype=np.float64)
        self._t = np.empty(m, dtype=np.float64)
        self._b = np.empty(m, dtype=np.float64)
        n = self.n
        if self.npatches > 1:
            lo, hi = n // 4, 3 * n // 4
            for vector in (self._r, self._p, self._v, self._z, self._t):
                view = vector.reshape((self.npatches, n, n))
                for layer in range(self.npatches - 1):
                    view[layer, lo:hi, lo:hi] = 0.0
        self._workspace_ready = True

    def _precondition(self, source: np.ndarray, target: np.ndarray) -> None:
        if getattr(self, "_b_f", None) is None:
            self._b_f = np.empty(self.m, dtype=np.float32)
        self._b_f[:] = source
        result = self._vcycle(0, self._b_f)
        target[:] = result

    # Solve ---------------------------------------------------------------------#
    def scale_leaf(self, values: np.ndarray) -> np.ndarray:
        """Multiply leaf source values by their cell volumes in place."""
        for level in range(self.npatches):
            start = int(self._leaf_offsets[level])
            stop = int(self._leaf_offsets[level + 1])
            values[start:stop] *= self.vol0 * (0.25**level)
        return values

    def _leaf_to_dense(self, values: np.ndarray, dense: np.ndarray) -> None:
        n = self.n
        nc = n * n
        source = np.asarray(values, dtype=np.float64)
        for layer in range(self.npatches):
            start = int(self._leaf_offsets[layer])
            stop = int(self._leaf_offsets[layer + 1])
            view = dense[layer * nc : (layer + 1) * nc].reshape((n, n))
            if layer < self.npatches - 1:
                view[self._ring] = source[start:stop]
            else:
                view[:] = source[start:stop].reshape((n, n))

    def _dense_to_leaf(self, dense: np.ndarray) -> np.ndarray:
        n = self.n
        nc = n * n
        out = np.empty(self.n_leaf, dtype=np.float64)
        for layer in range(self.npatches):
            start = int(self._leaf_offsets[layer])
            stop = int(self._leaf_offsets[layer + 1])
            view = dense[layer * nc : (layer + 1) * nc].reshape((n, n))
            if layer < self.npatches - 1:
                out[start:stop] = view[self._ring]
            else:
                out[start:stop] = view.ravel()
        return out

    def prepare_rhs(self, load: np.ndarray, *, boundary: bool = True) -> np.ndarray:
        """Fill the dense right-hand side workspace from a leaf load ``V f``.

        Without ``boundary`` the prescribed values are left out.
        """
        self._ensure_workspace()
        rhs = self._b
        rhs.fill(0.0)
        self._leaf_to_dense(load, rhs)
        if boundary and self.boundary_idx.size:
            np.add.at(rhs, self.boundary_idx, self.boundary_val)
        return rhs

    def prepare_leaf_rhs(self, source: np.ndarray) -> np.ndarray:
        """Fill the right-hand side directly from a leaf cell field ``f``."""
        self._ensure_workspace()
        rhs = self._b
        rhs.fill(0.0)
        n = self.n
        nc = n * n
        for level in range(self.npatches):
            start = int(self._leaf_offsets[level])
            stop = int(self._leaf_offsets[level + 1])
            dense_off = level * nc
            view = rhs[dense_off : dense_off + nc].reshape((n, n))
            scaled = np.asarray(source[start:stop], dtype=np.float64) * (
                self.vol0 * (0.25**level)
            )
            if level < self.npatches - 1:
                view[self._ring] = scaled
            else:
                view[:] = scaled.reshape((n, n))
        if self.boundary_idx.size:
            np.add.at(rhs, self.boundary_idx, self.boundary_val)
        return rhs

    def _gmres_right(self, b: np.ndarray, budget: int) -> np.ndarray:
        """Right-preconditioned restarted GMRES, the breakdown fallback."""
        m = self.m
        restart = 4
        V = [np.zeros(m, dtype=np.float64) for _ in range(restart + 1)]
        x = self._x
        r = self._r
        z = self._z
        bnorm = float(_dnrm2(b))
        self._apply_outer(x, r)
        np.subtract(b, r, out=r)
        done = 0
        while done < budget:
            beta = float(_dnrm2(r))
            relative = beta / bnorm if bnorm else 0.0
            self.last_residual = relative
            if relative <= self.rtol:
                return x
            V[0][:] = r
            V[0] *= 1.0 / beta
            g = [0.0] * (restart + 1)
            g[0] = beta
            H = [[0.0] * restart for _ in range(restart + 1)]
            cs = [0.0] * restart
            sn = [0.0] * restart
            k = 0
            while k < restart and done < budget:
                self._precondition(V[k], z)
                self._apply_outer(z, V[k + 1])
                for i in range(k + 1):
                    h = float(_ddot(V[i], V[k + 1]))
                    H[i][k] = h
                    if h != 0.0:
                        _daxpy(V[i], V[k + 1], a=-h)
                hnext = float(_dnrm2(V[k + 1]))
                H[k + 1][k] = hnext
                if hnext > 1.0e-300:
                    V[k + 1] *= 1.0 / hnext
                for i in range(k):
                    temp = cs[i] * H[i][k] + sn[i] * H[i + 1][k]
                    H[i + 1][k] = -sn[i] * H[i][k] + cs[i] * H[i + 1][k]
                    H[i][k] = temp
                denom = math.hypot(H[k][k], H[k + 1][k])
                if denom < 1.0e-300:
                    denom = 1.0e-300
                cs[k] = H[k][k] / denom
                sn[k] = H[k + 1][k] / denom
                H[k][k] = denom
                H[k + 1][k] = 0.0
                g_next = -sn[k] * g[k]
                g[k] = cs[k] * g[k]
                g[k + 1] = g_next
                done += 1
                self.iterations += 1
                k += 1
                if abs(g[k]) <= self.rtol * bnorm:
                    break
            y = [0.0] * k
            for i in range(k - 1, -1, -1):
                value = g[i]
                for q in range(i + 1, k):
                    value -= H[i][q] * y[q]
                diag = H[i][i]
                y[i] = value / diag if diag != 0.0 else 0.0
            corr = self._p
            corr.fill(0.0)
            for i in range(k):
                if y[i] != 0.0:
                    _daxpy(V[i], corr, a=y[i])
            self._precondition(corr, z)
            _daxpy(z, x, a=1.0)
            self._apply_outer(x, r)
            np.subtract(b, r, out=r)
            self.last_residual = float(_dnrm2(r)) / bnorm if bnorm else 0.0
            self.residuals.append(self.last_residual)
            if self.last_residual <= self.rtol:
                return x
        raise NotConvergedError(
            f"the multigrid solve did not converge in {self.max_iterations} "
            f"iterations (relative residual {self.last_residual:.2e})"
        )

    def _attainable(self) -> float:
        """The relative residual that rounding leaves in the solution, a direct solve's.

        ``|A| |x|`` is ``2 D |x| - A |x|`` with the diagonal ``D``, up to the few positive
        couplings at the coarse-fine faces.
        """
        size = np.abs(self._x)
        product = np.zeros_like(size)
        self._apply_outer(size, product)
        terms = 2.0 * self._outer_diag_full() * size - product + np.abs(self._b)
        error = ROUNDING * float(np.finfo(float).eps) * float(np.linalg.norm(terms))
        return error / float(np.linalg.norm(self._b))

    def _solve_prepared(self) -> np.ndarray:
        self._ensure_workspace()
        solve_kernel(
            self._packed,
            self._meta,
            self.outer_sx,
            self.outer_sy,
            self.outer_cf,
            self._side_values.ravel(),
            self._b,
            self._x,
            self._r,
            self._p,
            self._v,
            self._z,
            self._t,
            self._stats,
            self.m,
            self.n,
            self.npatches,
            len(self.levels),
            self.arithmetic,
            int(self.symmetric),
            self.max_iterations,
            self.rtol,
            self.omega,
            self.smoothing_steps,
            self.extra_smoothing,
            self.reaction,
            self.vol0,
            self.boundary_mask,
        )
        self.iterations = int(round(float(self._stats[0])))
        self.last_residual = float(self._stats[1])
        self.residuals = [self.last_residual]
        converged, reason = self._stats[2] >= 0.5, int(self._stats[3])
        if reason == 2:  # the residual stopped falling above the tolerance
            converged = self.last_residual <= self._attainable()
        if not converged:
            if reason == 1 and self.iterations < self.max_iterations:
                self._gmres_right(self._b, self.max_iterations - self.iterations)
            else:
                raise NotConvergedError(
                    f"the multigrid solve did not converge in {self.max_iterations} "
                    f"iterations (relative residual {self.last_residual:.2e})"
                )
        return self._dense_to_leaf(self._x)

    def _solve_warm(self) -> np.ndarray:
        """`_solve_prepared` from the solutions kept in `history`."""
        self._ensure_workspace()
        whole, rtol = self._b, self.rtol
        norm = float(np.linalg.norm(whole))
        if norm == 0.0 or not np.isfinite(norm):
            return self._solve_prepared()
        self.iterations, self.residuals = 0, []
        self.last_residual = 0.0
        self.warm = True

        def product(x: np.ndarray) -> np.ndarray:
            image = np.zeros_like(x)
            self._apply_outer(x, image)
            return image

        def krylov(rest: np.ndarray, size: float) -> np.ndarray:
            self.warm = False
            self._b, self.rtol = rest, rtol * (norm / size)
            try:
                self._solve_prepared()
            finally:
                self._b, self.rtol = whole, rtol
                self.last_residual *= size / norm
                self.residuals = [self.last_residual]
            return self._x

        return self._dense_to_leaf(
            self.history.solve(whole, norm, rtol, product, krylov)
        )

    def solve_prepared(self) -> np.ndarray:
        """Solve the right-hand side in `prepare_rhs`; return the leaf solution."""
        self.warm = False
        with _threads(self.num_threads):
            if self.history.size:
                return self._solve_warm()
            return self._solve_prepared()

    def solve_leaf(self, load: np.ndarray) -> np.ndarray:
        """Solve for a leaf-cell integrated load ``V f``; the leaf solution."""
        self.prepare_rhs(load)
        return self.solve_prepared()

    def _true_residual(self, b: np.ndarray, x: np.ndarray) -> float:
        """The norm of ``b - A x`` over the whole dense layout."""
        self._apply_outer(x, self._t)
        np.subtract(b, self._t, out=self._t)
        return float(np.linalg.norm(self._t))

    def _bicgstab(self, b: np.ndarray) -> np.ndarray:
        """Right-preconditioned BiCGStab from zero, in double precision."""
        m = self.m
        x = self._x
        r = self._r
        p = self._p
        v = self._v
        z = self._z
        t = self._t
        x.fill(0.0)
        self.iterations = 0
        self.residuals = []
        self.last_residual = 1.0
        bnorm = float(np.linalg.norm(b))
        if bnorm == 0.0:
            self.last_residual = 0.0
            return x
        r[:] = b
        rho = 1.0
        alpha = 1.0
        omega = 1.0
        failed = False
        while self.iterations < self.max_iterations:
            self.iterations += 1
            rho_new = float(_ddot(b, r))
            if not np.isfinite(rho_new) or rho_new == 0.0:
                failed = True
                break
            if self.iterations == 1:
                p[:] = r
            else:
                if omega == 0.0 or not np.isfinite(omega):
                    failed = True
                    break
                beta = (rho_new / rho) * (alpha / omega)
                if not np.isfinite(beta):
                    failed = True
                    break
                vector_kernel(r, p, v, p, beta, -beta * omega, 0.0, m, 0)
            self._precondition(p, z)
            self._apply_outer(z, v)
            denom = float(_ddot(b, v))
            if denom == 0.0 or not np.isfinite(denom):
                failed = True
                break
            alpha = rho_new / denom
            # x += alpha z; r becomes the intermediate residual s.
            if alpha != 0.0:
                _daxpy(z, x, a=alpha)
            vector_kernel(r, v, t, r, -alpha, 0.0, 0.0, m, 1)
            # q = M^{-1} s in z, t = A q.
            self._precondition(r, z)
            self._apply_outer(z, t)
            tt = float(_ddot(t, t))
            if tt == 0.0 or not np.isfinite(tt):
                failed = True
                break
            ts = float(_ddot(t, r))
            omega = ts / tt
            if not np.isfinite(omega):
                failed = True
                break
            if omega != 0.0:
                _daxpy(z, x, a=omega)
            vector_kernel(r, t, t, r, -omega, 0.0, 0.0, m, 1)
            rho = rho_new
            if omega == 0.0:
                failed = True
                break
            rnorm = float(np.linalg.norm(r))
            if rnorm <= self.rtol * bnorm:
                t_norm = self._true_residual(b, x)
                self.residuals.append(t_norm / bnorm)
                self.last_residual = t_norm / bnorm
                if t_norm <= self.rtol * bnorm:
                    return x
                # Drop the accumulated residual and restart from the true one.
                r[:] = t
                p.fill(0.0)
                v.fill(0.0)
                rho = alpha = omega = 1.0
        if self.last_residual > self.rtol:
            if failed and self.iterations < self.max_iterations:
                return self._gmres_right(b, self.max_iterations - self.iterations)
            t_norm = self._true_residual(b, x)
            self.last_residual = t_norm / bnorm
            self.residuals.append(self.last_residual)
            raise NotConvergedError(
                f"the multigrid solve did not converge in {self.max_iterations} "
                f"iterations (relative residual {self.last_residual:.2e})"
            )
        return x

    def apply_leaf(self, u: np.ndarray) -> np.ndarray:
        """The assembled operator applied to a leaf-cell vector."""
        self._ensure_workspace()
        dense = np.zeros(self.m, dtype=np.float64)
        self._leaf_to_dense(u, dense)
        out = np.empty(self.m, dtype=np.float64)
        with _threads(self.num_threads):
            self._apply_outer(dense, out)
        return self._dense_to_leaf(out)

    def constant_leaf(self) -> np.ndarray:
        """The boundary constant on the leaf cells."""
        result = np.zeros(self.n_leaf, dtype=np.float64)
        if not self.boundary_idx.size:
            return result
        active_indices = np.flatnonzero(self._active_mask())
        positions = np.searchsorted(active_indices, self.boundary_idx)
        np.add.at(result, positions, self.boundary_val)
        return result
