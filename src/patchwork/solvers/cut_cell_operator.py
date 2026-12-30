r"""Conservative cut-cell diffusion with small-cell redistribution.

`CutCellOperator` solves

$$
-\nabla\cdot(a\nabla u) + c\,u = f
$$

on the fluid part of a Cartesian patch hierarchy, with the cut-cell volume
fractions, face apertures and body-interface measures of `CutCellGeometry`.
Tiny cut cells (fluid fraction below ``min_fraction``, the AMReX EB small-cell
threshold) are merged conservatively into their best-connected fluid neighbour
before the linear system is assembled; the merged control volume keeps the sum
of the fluid volumes, sources and interface measures, which bounds the
condition number for slivers down to round-off.  ``redistribution="none"``
keeps one unknown per fluid cell for comparison with the raw cut-cell operator.

The spatial discretisation is a cell-centred finite-volume scheme:

* across an internal face the normal flux is the two-point difference plus a
  tangential correction from least-squares cell gradients, so non-orthogonal
  cut-cell faces and hanging coarse-fine faces are second order; an abrupt
  diffusion jump between the two cells uses the two-side resistance
  ``d_i/a_i + d_j/a_j`` instead of the midpoint mean;
* on a cut body face, Dirichlet values are imposed in 1D/2D through the vector
  interface area ``int n_body dA`` and the distance along its normal, and in
  3D through the interface quadrature samples and the reconstructed gradient
  (the surface patch has two tangential directions there); Neumann values use
  the interface samples, with the derivative along ``n_body`` pointing out of
  the body into the fluid;
* domain faces use the usual `Dirichlet`/`Neumann` conditions on their open
  (fluid) parts; periodic axes take none and a body touching a domain face
  keeps both the domain condition on the open domain face and the body
  condition on the interface; where bodies coincide or overlap the last
  listed condition wins.

On a non-cut Cartesian grid the assembly reduces to the usual symmetric
five-point (seven-point) operator.  The gradient-corrected cut/coarse-fine
stencils make the general matrix unsymmetric, as AMReX's EB stencils are;
``coarse_fine="symmetric"`` turns the gradient corrections off (and uses the
scalar interface coupling) so that the matrix is exactly symmetric, at the
cost of first order across non-orthogonal coarse-fine/cut faces.  Complex
reaction ``c`` and complex boundary values fall back to a complex LU
factorization, while the diffusion coefficient is real and non-negative.

The solved cell values reconstruct merged small cells linearly from the group
centroid with the same least-squares gradient; the unknowns of the matrix are
the group values.  `solve` returns values on all leaf cells (body cells are
zero), `matrix` and `apply` act on the group unknowns, and
`group_values`/`group_to_cells` convert between the two.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg

from patchwork.mesh.embedded import (
    EmbeddedBody,
    _periodic_body,
    embedded_body,
)
from patchwork.spaces.boundaries import (
    FACES,
    INNER,
    Dirichlet,
    EmbeddedDirichlet,
    EmbeddedFloating,
    EmbeddedNeumann,
    Neumann,
    faces_of,
)
from patchwork.spaces.cells import CellValue
from patchwork.spaces.cut_cells import CutCellGeometry

_HAS_PETSC = importlib.util.find_spec("petsc4py") is not None

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import AMRHierarchy

Condition = Dirichlet | Neumann | EmbeddedDirichlet | EmbeddedNeumann | EmbeddedFloating


def _condition_is_floating(condition: Condition) -> bool:
    return isinstance(condition, EmbeddedFloating)


def _condition_is_fixed_dirichlet(condition: Condition) -> bool:
    return isinstance(condition, (Dirichlet, EmbeddedDirichlet))


def _condition_is_dirichlet(condition: Condition) -> bool:
    return isinstance(condition, (Dirichlet, EmbeddedDirichlet, EmbeddedFloating))


def _condition_is_neumann(condition: Condition) -> bool:
    return isinstance(condition, (Neumann, EmbeddedNeumann))


def _condition_value_field(condition: Condition) -> Any:
    if isinstance(condition, (Dirichlet, EmbeddedDirichlet)):
        return condition.value
    return 0.0


def _condition_gradient_field(condition: Condition) -> Any:
    if isinstance(condition, (Neumann, EmbeddedNeumann)):
        return condition.gradient
    raise TypeError(f"{type(condition).__name__} has no gradient field")


_BACKENDS = (
    "lu",
    "gmres",
    "iterative",
    "petsc",
    "amg",
    "multigrid",
    "auto",
    "distributed",
)


class _GmresSolver:
    """SciPy GMRES with an ILU (or diagonal) preconditioner."""

    def __init__(self, matrix: sparse.spmatrix, rtol: float, maxiter: int) -> None:
        matrix = sparse.csc_matrix(matrix)
        self.matrix = matrix
        self.rtol = float(rtol)
        self.maxiter = int(maxiter)
        self.iterations = 0
        self.residual = 0.0
        shape = np.shape(matrix)
        try:
            ilu = scipy.sparse.linalg.spilu(matrix, drop_tol=1e-4, fill_factor=10.0)
            self.preconditioner = scipy.sparse.linalg.LinearOperator(
                shape,
                matvec=ilu.solve,  # pyright: ignore[reportCallIssue]
                dtype=matrix.dtype,  # pyright: ignore[reportCallIssue]
            )
        except Exception:
            diagonal = matrix.diagonal()
            safe = np.where(np.abs(diagonal) > 0.0, diagonal, 1.0)
            inverse = np.where(np.abs(diagonal) > 0.0, 1.0 / safe, 0.0)

            def apply(vector: np.ndarray) -> np.ndarray:
                return inverse * vector

            self.preconditioner = scipy.sparse.linalg.LinearOperator(
                shape,
                matvec=apply,  # pyright: ignore[reportCallIssue]
                dtype=matrix.dtype,  # pyright: ignore[reportCallIssue]
            )

    def solve(self, right_hand_side: np.ndarray) -> np.ndarray:
        right = np.asarray(right_hand_side)
        count = 0

        def counter(_: Any) -> None:
            nonlocal count
            count += 1

        solution, info = scipy.sparse.linalg.gmres(
            self.matrix,
            right,
            rtol=self.rtol,
            atol=0.0,
            restart=min(100, max(1, np.shape(self.matrix)[0])),
            maxiter=self.maxiter,
            M=self.preconditioner,
            callback=counter,
            callback_type="pr_norm",
        )
        self.iterations = count
        residual = self.matrix @ solution - right
        self.residual = float(
            np.linalg.norm(residual) / max(np.linalg.norm(right), 1e-300)
        )
        if info != 0 and self.residual > 10.0 * self.rtol:
            raise RuntimeError(
                f"GMRES did not converge: info={info}, relative residual={self.residual:.3e}"
            )
        return solution


class _PetscSolver:
    """PETSc Krylov solver on a serial AIJ matrix (GAMG for amg/multigrid)."""

    def __init__(
        self, matrix: sparse.spmatrix, kind: str, rtol: float, maxiter: int
    ) -> None:
        from patchwork.solvers.distributed import petsc

        PETSc = petsc()  # noqa: N806 - PETSc's own name
        self._petsc = PETSc
        matrix = sparse.csr_matrix(matrix)
        if np.iscomplexobj(matrix.data):
            raise TypeError("PETSc backend is real-valued; use backend='gmres'")
        self.matrix = matrix
        self.kind = kind
        self.rtol = float(rtol)
        self.maxiter = int(maxiter)
        self.iterations = 0
        self.residual = 0.0
        A = PETSc.Mat().createAIJ(
            size=np.shape(matrix),
            csr=(
                matrix.indptr.astype(PETSc.IntType),
                matrix.indices.astype(PETSc.IntType),
                matrix.data.astype(float),
            ),
        )
        A.assemble()
        self._matrix = A
        ksp = PETSc.KSP().create()
        ksp.setOperators(A)
        ksp.setType("gmres")
        ksp.setTolerances(rtol=self.rtol, atol=0.0, max_it=self.maxiter)
        pc = ksp.getPC()
        pc.setType("gamg" if kind in ("amg", "multigrid") else "ilu")
        ksp.setFromOptions()
        self._ksp = ksp

    def solve(self, right_hand_side: np.ndarray) -> np.ndarray:
        PETSc = self._petsc
        right = np.asarray(right_hand_side, dtype=float)
        b = PETSc.Vec().createWithArray(right.copy())
        x = b.duplicate()
        self._ksp.solve(b, x)
        solution = x.array.copy()
        self.iterations = int(self._ksp.getIterationNumber())
        residual = self.matrix @ solution - right
        self.residual = float(
            np.linalg.norm(residual) / max(np.linalg.norm(right), 1e-300)
        )
        b.destroy()
        x.destroy()
        return solution


class _DistributedGMRES:
    """Row-distributed GMRES: each rank multiplies its row block and allgathers."""

    def __init__(
        self,
        matrix: sparse.spmatrix,
        comm: Any,
        rtol: float,
        maxiter: int,
    ) -> None:
        matrix = sparse.csr_matrix(matrix)
        self.matrix = matrix
        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        count = np.shape(matrix)[0]
        self.local_rows = np.arange(
            self.rank * count // self.size,
            (self.rank + 1) * count // self.size,
        )
        self.local_matrix = matrix[self.local_rows]
        self.rtol = float(rtol)
        self.maxiter = int(maxiter)
        self.iterations = 0
        self.residual = 0.0
        diagonal = matrix.diagonal()
        safe = np.where(np.abs(diagonal) > 0.0, diagonal, 1.0)
        inverse = np.where(np.abs(diagonal) > 0.0, 1.0 / safe, 0.0)
        dtype = matrix.dtype
        self._preconditioner = scipy.sparse.linalg.LinearOperator(
            np.shape(matrix),
            matvec=lambda vector: inverse * vector,  # pyright: ignore[reportCallIssue]
            dtype=dtype,  # pyright: ignore[reportCallIssue]
        )

    def solve(self, right_hand_side: np.ndarray) -> np.ndarray:
        count = np.shape(self.matrix)[0]
        if count == 0:
            return np.zeros(0)
        if self.size == 1:
            solver = _GmresSolver(self.matrix, self.rtol, self.maxiter)
            solution = solver.solve(right_hand_side)
            self.iterations = solver.iterations
            self.residual = solver.residual
            return solution
        right = np.asarray(right_hand_side)
        if np.iscomplexobj(right) or np.iscomplexobj(self.matrix.data):
            dtype = complex
        else:
            dtype = float
        current = 0

        def matvec(vector: np.ndarray) -> np.ndarray:
            vector = np.asarray(vector)
            local = self.local_matrix @ vector
            pieces = self.comm.allgather(local)
            return np.concatenate(pieces).astype(dtype, copy=False)

        def counter(_: Any) -> None:
            nonlocal current
            current += 1

        operator = scipy.sparse.linalg.LinearOperator(
            np.shape(self.matrix),
            matvec=matvec,  # pyright: ignore[reportCallIssue]
            dtype=dtype,  # pyright: ignore[reportCallIssue]
        )
        solution, info = scipy.sparse.linalg.gmres(
            operator,
            right,
            rtol=self.rtol,
            atol=0.0,
            restart=min(50, max(1, count)),
            maxiter=self.maxiter,
            M=self._preconditioner,
            callback=counter,
            callback_type="pr_norm",
        )
        solution = self.comm.bcast(solution, root=0)
        self.iterations = current
        residual = matvec(solution) - right
        self.residual = float(
            np.linalg.norm(residual) / max(np.linalg.norm(right), 1e-300)
        )
        if info != 0 and self.residual > 10.0 * self.rtol:
            raise RuntimeError(
                "distributed GMRES did not converge: "
                f"info={info}, relative residual={self.residual:.3e}"
            )
        return solution


def _real_if_possible(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if np.iscomplexobj(array) and np.all(np.imag(array) == 0.0):
        return np.real(array).copy()
    return array


def _evaluate_cell(
    value: CellValue,
    points: np.ndarray,
    count: int,
    name: str,
) -> np.ndarray:
    """Evaluate a cell value at ``points`` (callable) or broadcast an array."""
    if callable(value):
        result = value(*points.T)
    else:
        result = value
    array = np.asarray(result)
    if array.ndim == 0:
        return np.full(count, array)
    if array.shape != (count,):
        raise ValueError(
            f"{name} must be a scalar or have shape ({count},), got {array.shape}"
        )
    return array.copy()


def _evaluate_boundary(
    value: Any,
    points: np.ndarray,
    name: str,
) -> np.ndarray:
    """Evaluate a boundary field at ``(N, ndim)`` points as a complex array."""
    count = points.shape[0]
    if count == 0:
        return np.zeros(0, dtype=complex)
    result = value(*points.T) if callable(value) else value
    array = np.asarray(result)
    if array.ndim == 0:
        return np.full(count, complex(array), dtype=complex)
    if array.shape == (count,):
        return np.asarray(array, dtype=complex)
    raise ValueError(
        f"{name} must be a scalar or return shape ({count},), got {array.shape}"
    )


def _harmonic(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Harmonic mean, zero where both coefficients vanish."""
    total = a + b
    safe = np.where(total > 0.0, total, 1.0)
    return np.where(total > 0.0, 2.0 * a * b / safe, 0.0)


def _mean(a: np.ndarray, b: np.ndarray, mode: str) -> np.ndarray:
    if mode == "harmonic":
        return _harmonic(a, b)
    return 0.5 * (a + b)


def _face_name(axis: int, side: int) -> str:
    """The domain face name for a rectangular boundary face."""
    return next(face for face, where in FACES.items() if where == (axis, int(side)))


def _union_body(bodies: Sequence[EmbeddedBody]) -> EmbeddedBody:
    """The closed union of adapted bodies, with a min level set when all have one."""
    if len(bodies) == 1:
        return bodies[0]
    ndim = bodies[0].ndim
    lower = tuple(
        float(min(body.lower_bound[axis] for body in bodies)) for axis in range(ndim)
    )
    upper = tuple(
        float(max(body.upper_bound[axis] for body in bodies)) for axis in range(ndim)
    )
    lipschitz_values = [body.lipschitz for body in bodies]
    lipschitz = (
        None
        if any(value is None for value in lipschitz_values)
        else float(max(lipschitz_values))  # type: ignore[arg-type]
    )
    if all(body.has_level_set for body in bodies):

        def level(points: np.ndarray) -> np.ndarray:
            values = np.stack([body.level_set(points) for body in bodies], axis=0)
            return np.min(values, axis=0)

        def contains_level(points: np.ndarray) -> np.ndarray:
            return level(points) <= 0.0

        return EmbeddedBody(
            ndim,
            lower,
            upper,
            contains_level,
            level_set=level,
            lipschitz=lipschitz,
            name="union",
            level_set_exact=all(body.level_set_exact for body in bodies),
        )

    def contains(points: np.ndarray) -> np.ndarray:
        mask = np.zeros(points.shape[1], dtype=bool)
        for body in bodies:
            mask |= body.contains_points(points)
        return mask

    return EmbeddedBody(ndim, lower, upper, contains, name="union")


def _locate_surface_point(
    body: EmbeddedBody,
    start: np.ndarray,
    direction: np.ndarray,
    max_distance: float,
) -> tuple[np.ndarray, float] | None:
    """First surface point from ``start`` along ``-direction`` and its distance.

    Uses the level set when available (a sampled bracket and bisection) and
    membership sampling otherwise.  Returns ``None`` when no crossing is found.
    """
    start = np.asarray(start, dtype=float)
    vector = np.asarray(direction, dtype=float)
    length = float(np.linalg.norm(vector))
    if not np.isfinite(length) or length <= 0.0 or max_distance <= 0.0:
        return None
    normal = vector / length
    point_column = start[:, None]
    if bool(body.contains_points(point_column)[0]):
        # Start inside the body: search outward along a fixed coordinate axis.
        axis = np.zeros(start.size)
        axis[0] = 1.0
        if bool(body.contains_points((start + max_distance * axis)[:, None])[0]):
            axis = -axis
        motion = axis
        inside_start = True
    else:
        motion = -normal
        inside_start = False
    if body.has_level_set:
        f0 = float(np.asarray(body.level_set(point_column))[0])
        if not inside_start and f0 <= 0.0:
            return None
        candidates: list[float] = []
        if f0 > 0.0:
            candidates.append(f0)
            step = max(f0, 0.05 * max_distance)
            for _ in range(64):
                candidates.append(step)
                if step >= max_distance:
                    break
                step *= 1.5
        else:
            candidates.extend(
                float(value) for value in np.linspace(0.0, max_distance, 129)[1:]
            )
        t_values = np.asarray(
            sorted({t for t in candidates if 0.0 < t <= max_distance}), dtype=float
        )
        if t_values.size == 0:
            return None
        points = start[:, None] + t_values[None, :] * motion[:, None]
        values = np.asarray(body.level_set(points), dtype=float)
        inside = values <= 0.0
        if not np.any(inside):
            return None
        first = int(np.argmax(inside))
        high = float(t_values[first])
        low = 0.0 if first == 0 else float(t_values[first - 1])
        f_low = float(np.asarray(body.level_set((start + low * motion)[:, None]))[0])
        for _ in range(52):
            mid = 0.5 * (low + high)
            f_mid = float(
                np.asarray(body.level_set((start + mid * motion)[:, None]))[0]
            )
            if (f_low <= 0.0) == (f_mid <= 0.0):
                low, f_low = mid, f_mid
            else:
                high = mid
            if high - low <= 1e-14 * max(1.0, high):
                break
        t = 0.5 * (low + high)
        return start + t * motion, t
    t_grid = np.linspace(0.0, max_distance, 129)
    points = start[:, None] + t_grid[None, :] * motion[:, None]
    inside = np.asarray(body.contains_points(points), dtype=bool)
    if not np.any(inside):
        return None
    first = int(np.argmax(inside))
    high = float(t_grid[first])
    low = 0.0 if first == 0 else float(t_grid[first - 1])
    a_inside = bool(
        np.asarray(body.contains_points((start + low * motion)[:, None]))[0]
    )
    for _ in range(48):
        mid = 0.5 * (low + high)
        mid_inside = bool(
            np.asarray(body.contains_points((start + mid * motion)[:, None]))[0]
        )
        if mid_inside == a_inside:
            low = mid
        else:
            high = mid
    t = 0.5 * (low + high)
    return start + t * motion, t


class CutCellOperator:
    r"""Solve cut-cell diffusion on the fluid cells of a hierarchy.

    Parameters:
        hierarchy: A Cartesian 1D, 2D or 3D, a cylindrical (r-z) or a mapped
            `AMRHierarchy`.
        body: A simgeometry shape, an `EmbeddedBody`, or a sequence of them.
            A sequence gives their union; ``boundary`` gives one condition or
            one per body, and the last listed body's condition wins where
            bodies coincide or overlap.
        geometry: An existing `CutCellGeometry` to reuse (instead of ``body``).
        boundary: The embedded boundary condition: `Dirichlet(value)`,
            `Neumann(gradient)`, `EmbeddedDirichlet`, `EmbeddedNeumann` or
            `EmbeddedFloating(inside, source)` (one or one per body part).  The
            Neumann derivative is along the normal pointing out of the body
            into the fluid.  A floating body adds one uniform-potential
            unknown; its row is the net diffusive flux into the body, set to
            ``source`` (zero for an isolated conductor).  Default
            ``Dirichlet(0.0)``.
        faces: Conditions on the domain faces and ``"inner"`` edges, as in
            `CellOperator`; an omitted face is grounded Dirichlet, periodic
            faces take none.
        diffusion: ``a``, real and non-negative, as a cell value (number,
            array over leaf cells or callable of cell coordinates).
        reaction: ``c``, real or complex, as a cell value.
        mean: Face diffusion mean, ``"harmonic"`` (default) or
            ``"arithmetic"``.
        coarse_fine: ``"conservative"`` (default) keeps the second-order
            gradient-corrected face fluxes; ``"symmetric"`` drops the gradient
            corrections (and uses the scalar interface coupling) so the matrix
            is exactly symmetric, as an energy check at the cost of accuracy
            on non-orthogonal coarse-fine and cut faces.
        min_fraction: Fluid volume fraction at or below which a cut cell is
            merged into its best-connected fluid neighbour (default ``1e-3``).
        redistribution: ``"merge"`` (default; conservative AMReX-like
            small-cell state redistribution) or ``"none"`` (raw cut-cell
            operator, one unknown per fluid cell).
        order, samples: Quadrature order and line samples for
            `CutCellGeometry` when it is built.
        backend: Solver backend: ``"lu"`` (default, SuperLU on one rank),
            ``"gmres"`` (SciPy GMRES with ILU/diagonal preconditioning),
            ``"iterative"`` (alias of GMRES), ``"petsc"`` (PETSc GMRES with
            ILU), ``"amg"``/``"multigrid"`` (PETSc GAMG, falling back to GMRES
            when PETSc is absent), ``"auto"`` (LU up to 2048 unknowns, else
            GMRES; distributed GMRES on more than one rank) or ``"distributed"``
            (row-split GMRES with collective row products).  On more than one
            rank ``"auto"`` and the non-LU backends use the row-split distributed
            GMRES; ``"lu"`` repeats the global factorization on every rank.
        rtol, maxiter: Relative tolerance and iteration cap of the iterative
            backends.
        factorize: Factorize at construction; otherwise on first solve.
        check_connected: Refuse cut cells whose sampled fluid part has more
            than one connected component (not supported by the single-unknown
            discretisation); default ``True``.

    Attributes:
        geometry: The `CutCellGeometry`.
        cells: The `CompositeCells` of the hierarchy.
        fluid, solid: Boolean masks over the leaf cells.
        group_of_cell: Group number of every leaf cell, ``-1`` for body cells.
        group_volumes, group_centroids: Fluid volume and centroid per group.
        group_representative: Largest-volume leaf cell of every group.
        matrix: The operator on group unknowns (CSC), including reaction.
        stiffness: Diffusion and boundary terms on group unknowns (CSR),
            without reaction.
        constant: The boundary-value contribution to the right-hand side per
            group.
        reaction_weight: Integrated reaction ``sum(c_i V_i)`` per group.
        num_groups, num_floating, num_unknowns: Group unknowns, floating-body
            unknowns and their sum (the matrix order).
        backend_requested, backend_used: Backend asked for and the one actually
            used (``"gmres-fallback"`` when PETSc/GAMG was absent or refused a
            complex matrix).
        solver_info: Backend name, iteration count and relative residual of
            the last solve (and the local row numbers for ``"distributed"``).
    """

    @staticmethod
    def _face_conditions(
        hierarchy: AMRHierarchy, faces: Mapping[str, Condition] | None
    ) -> dict[str, Condition]:
        known = faces_of(hierarchy.ndim)
        unknown = set(faces or ()) - set(known) - {INNER}
        if unknown:
            raise ValueError(
                f"unknown faces {sorted(unknown)}; expected {[*known, INNER]}"
            )
        result: dict[str, Condition] = {}
        for face, (axis, _side) in known.items():
            if hierarchy.periodic[axis]:
                if faces and face in faces:
                    raise ValueError(f"{face} is periodic: it takes no condition")
                continue
            condition = (faces or {}).get(face, Dirichlet(0.0))
            if not isinstance(condition, (Dirichlet, Neumann)):
                raise TypeError(
                    f"face {face} condition must be Dirichlet or Neumann, "
                    f"got {type(condition).__name__}"
                )
            result[face] = condition
        inner = (faces or {}).get(INNER, Dirichlet(0.0))
        if not isinstance(inner, (Dirichlet, Neumann)):
            raise TypeError(
                "inner boundary condition must be Dirichlet or Neumann, "
                f"got {type(inner).__name__}"
            )
        result[INNER] = inner
        return result

    # Topology and groups --------------------------------------------------#
    def _collect_raw_faces(self) -> None:
        """Collect open internal faces between fluid cells."""
        geom = self.geometry
        raw_faces: list[dict[str, Any]] = []
        for axis in range(self._ndim):
            faces = geom.faces(axis)
            low = np.asarray(faces["low"], dtype=np.int64)
            high = np.asarray(faces["high"], dtype=np.int64)
            vector = np.asarray(faces["open_vector"], dtype=float)
            area = np.linalg.norm(vector, axis=1)
            full_area = np.asarray(faces["area"], dtype=float)
            keep = (
                (area > 0.0)
                & (area > 1e-14 * np.maximum(full_area, 1e-300))
                & self.fluid[low]
                & self.fluid[high]
            )
            normal = np.zeros_like(vector)
            np.divide(vector, np.where(area > 0.0, area, 1.0)[:, None], out=normal)
            raw_faces.append(
                {
                    "axis": axis,
                    "low": low[keep],
                    "high": high[keep],
                    "area": area[keep],
                    "normal": normal[keep],
                    "centroid": np.asarray(faces["centroid"])[keep].copy(),
                }
            )
        self._raw_faces = raw_faces

    def _build_groups(self) -> None:
        """Merge small cut cells into their best-connected fluid neighbours."""
        geom = self.geometry
        n = self.cells.num_cells
        parent = np.arange(n, dtype=np.int64)

        def find(cell: int) -> int:
            while parent[cell] != cell:
                parent[cell] = parent[parent[cell]]
                cell = int(parent[cell])
            return cell

        def union(cell: int, other: int) -> None:
            a, b = find(cell), find(other)
            if a != b:
                if geom.fluid_volume[a] < geom.fluid_volume[b]:
                    a, b = b, a
                parent[b] = a

        if self.redistribution == "merge" and self._min_fraction > 0.0:
            small = (
                self.fluid
                & (geom.volume_fraction <= self._min_fraction)
                & (geom.volume_fraction > 0.0)
            )
            best_area = np.zeros(n)
            best_neighbor = np.full(n, -1, dtype=np.int64)
            for faces in self._raw_faces:
                low = faces["low"]
                high = faces["high"]
                area = faces["area"]
                for side, other in ((low, high), (high, low)):
                    candidate = small[side] & (area > best_area[side])
                    if np.any(candidate):
                        cells_side = side[candidate]
                        best_area[cells_side] = area[candidate]
                        best_neighbor[cells_side] = other[candidate]
            for cell in np.flatnonzero(small):
                neighbor = int(best_neighbor[cell])
                if neighbor >= 0 and self.fluid[neighbor]:
                    union(int(cell), neighbor)
        roots: dict[int, int] = {}
        group_of_cell = np.full(n, -1, dtype=np.int64)
        for cell in np.flatnonzero(self.fluid):
            root = find(int(cell))
            if root not in roots:
                roots[root] = len(roots)
            group_of_cell[cell] = roots[root]
        self.group_of_cell = group_of_cell
        self._group_of_cell = group_of_cell
        count = len(roots)
        self.num_groups = count
        members: list[list[int]] = [[] for _ in range(count)]
        for cell in np.flatnonzero(self.fluid):
            members[int(group_of_cell[cell])].append(int(cell))
        self.groups = [np.asarray(values, dtype=np.int64) for values in members]
        volumes = np.zeros(count)
        centroids = np.zeros((count, self._ndim))
        representatives = np.zeros(count, dtype=np.int64)
        for g, cells in enumerate(self.groups):
            weights = geom.fluid_volume[cells]
            total = float(np.sum(weights))
            volumes[g] = total
            centroids[g] = (
                np.sum(weights[:, None] * geom.centroids[cells], axis=0) / total
                if total > 0.0
                else self.cells.centers[cells[0]]
            )
            representatives[g] = cells[int(np.argmax(weights))]
        self.group_volumes = volumes
        self.group_centroids = centroids
        self.group_representative = representatives
        mapped: list[dict[str, Any]] = []
        for faces in self._raw_faces:
            low = faces["low"]
            high = faces["high"]
            gi = group_of_cell[low]
            gj = group_of_cell[high]
            keep = gi != gj
            mapped.append(
                {
                    "axis": faces["axis"],
                    "low": low[keep],
                    "high": high[keep],
                    "gi": gi[keep],
                    "gj": gj[keep],
                    "area": faces["area"][keep],
                    "normal": faces["normal"][keep],
                    "centroid": faces["centroid"][keep],
                }
            )
        adjacency: list[set[int]] = [set() for _ in range(count)]
        for faces in self._raw_faces:
            gi = group_of_cell[faces["low"]]
            gj = group_of_cell[faces["high"]]
            keep = gi != gj
            for a, b in zip(gi[keep], gj[keep], strict=True):
                adjacency[int(a)].add(int(b))
                adjacency[int(b)].add(int(a))
        self._group_adjacency = adjacency

        def flatten(key: str, dtype: Any = np.int64) -> np.ndarray:
            parts = [np.asarray(face[key], dtype=dtype) for face in mapped]
            parts = [part for part in parts if part.size]
            return np.concatenate(parts) if parts else np.zeros(0, dtype=dtype)

        self._internal_axis = (
            np.concatenate(
                [
                    np.full(len(face["gi"]), face["axis"], dtype=np.int64)
                    for face in mapped
                    if len(face["gi"])
                ]
            )
            if any(len(face["gi"]) for face in mapped)
            else np.zeros(0, dtype=np.int64)
        )
        self._internal_gi = flatten("gi")
        self._internal_gj = flatten("gj")
        self._internal_low = flatten("low")
        self._internal_high = flatten("high")
        self._internal_area = flatten("area", float)
        self._internal_normal = (
            np.concatenate(
                [
                    np.asarray(face["normal"], dtype=float)
                    for face in mapped
                    if len(face["normal"])
                ]
            )
            if any(len(face["normal"]) for face in mapped)
            else np.zeros((0, self._ndim), dtype=float)
        )
        self._internal_centroid = (
            np.concatenate(
                [
                    np.asarray(face["centroid"], dtype=float)
                    for face in mapped
                    if len(face["centroid"])
                ]
            )
            if any(len(face["centroid"]) for face in mapped)
            else np.zeros((0, self._ndim), dtype=float)
        )
        self._sizes = np.asarray(self.cells.sizes, dtype=float)
        self._char_length = np.min(self._sizes, axis=1)
        self.free = np.flatnonzero(self.fluid)
        self.solid_cells = np.flatnonzero(self.solid)

    def _prepare_face_geometry(self) -> None:
        """Geometric normal/tangential decomposition of internal faces."""
        count = self._internal_gi.size
        ndim = self._ndim
        if count == 0:
            self._face_coef = np.zeros(0)
            self._face_vec = np.zeros((0, ndim))
            self._face_vec_jump = np.zeros((0, ndim))
            self._face_nd = np.zeros(0)
            self._face_distance_low = np.zeros(0)
            self._face_distance_high = np.zeros(0)
            return
        X = self.group_centroids
        gi = self._internal_gi
        gj = self._internal_gj
        d = X[gj] - X[gi]
        d2 = np.einsum("ij,ij->i", d, d)
        normal = self._internal_normal
        nd = np.einsum("ij,ij->i", normal, d)
        char_low = self._char_length[self._internal_low]
        char_high = self._char_length[self._internal_high]
        char = np.minimum(char_low, char_high)
        coef = np.zeros(count)
        vec = np.zeros((count, ndim))
        good = (d2 > (1e-12 * np.maximum(char, 1e-14)) ** 2) & (nd > 0.0)
        coef[good] = nd[good] / d2[good]
        vec[good] = normal[good] - coef[good, None] * d[good]
        if np.any(~good):
            distance = 0.5 * (
                self._sizes[self._internal_low[~good], self._internal_axis[~good]]
                + self._sizes[self._internal_high[~good], self._internal_axis[~good]]
            )
            if self.hierarchy.mapped:
                span = np.sqrt(d2[~good])
                distance = np.where(span > 0.0, span, distance)
            coef[~good] = 1.0 / np.maximum(distance, 1e-14)
            vec[~good] = 0.0
        # distances from the group centroids to the face centroid for abrupt
        # coefficient jumps across the face (1D exact resistance; conservative
        # harmonic-type flux in multi-D)
        face_point = self._internal_centroid.copy()
        if not self.hierarchy.mapped:
            for axis in range(ndim):
                if self.hierarchy.periodic[axis]:
                    period = float(
                        self.hierarchy.upper_bound[axis]
                        - self.hierarchy.lower_bound[axis]
                    )
                    midpoint = 0.5 * (X[gi, axis] + X[gj, axis])
                    face_point[:, axis] += period * np.round(
                        (midpoint - face_point[:, axis]) / period
                    )
        from_low = face_point - X[gi]
        from_high = X[gj] - face_point
        distance_low = np.einsum("ij,ij->i", normal, from_low)
        distance_high = np.einsum("ij,ij->i", normal, from_high)
        face_good = (
            (d2 > (1e-12 * np.maximum(char, 1e-14)) ** 2)
            & (nd > 0.0)
            & (distance_low > 0.0)
            & (distance_high > 0.0)
        )
        distance_low = np.where(face_good, distance_low, 0.5 * char)
        distance_high = np.where(face_good, distance_high, 0.5 * char)
        safe_nd = np.where(face_good, nd, 1.0)
        vec_jump = np.zeros((count, ndim))
        vec_jump[face_good] = (
            normal[face_good] - d[face_good] / safe_nd[face_good, None]
        )
        if np.any(~face_good):
            distance = 0.5 * (
                self._sizes[
                    self._internal_low[~face_good], self._internal_axis[~face_good]
                ]
                + self._sizes[
                    self._internal_high[~face_good], self._internal_axis[~face_good]
                ]
            )
            if self.hierarchy.mapped:
                span = np.sqrt(d2[~face_good])
                distance = np.where(span > 0.0, span, distance)
            safe_nd[~face_good] = distance
            vec_jump[~face_good] = 0.0
        self._face_nd = safe_nd
        self._face_distance_low = distance_low
        self._face_distance_high = distance_high
        self._face_coef = coef
        self._face_vec = vec
        self._face_vec_jump = vec_jump

    def _check_fluid_pieces(self) -> None:
        """Refuse cut cells whose sampled fluid part has several components."""
        geom = self.geometry
        ndim = self._ndim
        cut = np.flatnonzero(geom.cut_cells & self.fluid)
        if cut.size == 0:
            return
        resolution = 5 if ndim <= 2 else 4
        nodes = np.linspace(0.025, 0.975, resolution)
        indices = np.asarray(list(np.ndindex(*([resolution] * ndim))), dtype=np.int64)
        fraction = np.zeros((indices.shape[0], ndim))
        for axis in range(ndim):
            fraction[:, axis] = nodes[indices[:, axis]]
        lower, upper = geom._cell_bounds()
        for cell in cut:
            points = lower[cell] + fraction * (upper[cell] - lower[cell])
            fluid = ~geom.body.contains_points(points.T)
            if int(np.sum(fluid)) <= 1:
                continue
            grid = fluid.reshape((resolution,) * ndim)
            visited = np.zeros_like(grid)
            start_flat = int(np.flatnonzero(fluid)[0])
            start = tuple(int(v) for v in indices[start_flat])
            stack = [start]
            visited[start] = True
            while stack:
                here = stack.pop()
                for axis in range(ndim):
                    for step in (-1, 1):
                        neighbor = list(here)
                        neighbor[axis] += step
                        if not 0 <= neighbor[axis] < resolution:
                            continue
                        key = tuple(neighbor)
                        if grid[key] and not visited[key]:
                            visited[key] = True
                            stack.append(key)
            if int(np.sum(visited)) < int(np.sum(grid)):
                raise NotImplementedError(
                    f"cut cell {int(cell)} has disconnected fluid pieces; "
                    "refine the mesh or use separate bodies (the single-unknown "
                    "cut-cell operator does not support disconnected pieces)"
                )

    # Diffusion and reaction ----------------------------------------------#
    def _evaluate_diffusion(self) -> np.ndarray:
        values = _evaluate_cell(
            self._diffusion_spec,
            self.geometry.centroids,
            self.cells.num_cells,
            "diffusion",
        )
        if np.iscomplexobj(values):
            if np.any(np.imag(values) != 0.0):
                raise ValueError("the diffusion coefficient must be real")
            values = np.real(values)
        values = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("the diffusion coefficient must be finite")
        if np.any(values < 0.0):
            raise ValueError("the diffusion coefficient must not be negative")
        return values

    def _evaluate_reaction(self) -> np.ndarray:
        values = _evaluate_cell(
            self._reaction_spec,
            self.geometry.centroids,
            self.cells.num_cells,
            "reaction",
        )
        return _real_if_possible(np.asarray(values))

    def _set_reaction_values(self) -> None:
        count = self.num_groups
        values = self.reaction_cells
        fluid = self.fluid
        groups = self._group_of_cell[fluid]
        weighted = values[fluid] * self.geometry.fluid_volume[fluid]
        if np.iscomplexobj(weighted):
            weights = np.bincount(
                groups, weights=np.real(weighted), minlength=count
            ) + 1j * np.bincount(groups, weights=np.imag(weighted), minlength=count)
        else:
            weights = np.bincount(groups, weights=weighted, minlength=count)
        self.reaction_weight = _real_if_possible(np.asarray(weights))

    # Embedded interface records -----------------------------------------#
    def _condition_ids(self) -> np.ndarray:
        """Condition id for every leaf cell with an interface."""
        geom = self.geometry
        n = self.cells.num_cells
        ids = np.zeros(n, dtype=np.int64)
        if len(self._body_conditions) == 1:
            return ids
        S = geom.interface_vector
        A = geom.interface_area
        centroid = geom.interface_centroid
        has = self.fluid & ((A > 0.0) | (np.linalg.norm(S, axis=1) > 0.0))
        for cell in np.flatnonzero(has):
            point = centroid[cell][:, None]
            best = 0
            best_value = np.inf
            for part, part_id in zip(
                self._body_parts, self._body_part_condition, strict=True
            ):
                if part.has_level_set:
                    value = abs(float(np.asarray(part.level_set(point))[0]))
                else:
                    value = 0.0 if bool(part.contains_points(point)[0]) else np.inf
                if value <= best_value:
                    best_value = value
                    best = int(part_id)
            ids[cell] = best
        return ids

    def _build_interface_records(self) -> None:
        geom = self.geometry
        ndim = self._ndim
        S_cell = np.asarray(geom.interface_vector, dtype=float)
        A_cell = np.asarray(geom.interface_area, dtype=float)
        if not geom.body.has_level_set:
            A_cell = np.linalg.norm(S_cell, axis=1)
        centres = np.asarray(geom.interface_centroid, dtype=float)
        condition_cell = self._condition_ids()
        largest_size = np.max(self.cells.sizes, axis=1)
        scales = np.where(
            largest_size > 0.0,
            self.cells.volumes / np.maximum(largest_size, 1e-300),
            1.0,
        )
        threshold = 1.0e-10 * scales
        S_norm = np.linalg.norm(S_cell, axis=1)
        volume_fraction = self.geometry.volume_fraction
        has = self.fluid & (
            (A_cell > 0.0)
            | ((volume_fraction < 1.0) & (S_norm > threshold))
            | ((volume_fraction == 1.0) & (S_norm > 1.0e-4 * scales))
        )

        # Aggregate the cells with an interface per (group, condition).
        cells_with = np.flatnonzero(has)
        cell_index: dict[tuple[int, int], int] = {}
        bucket_cells: list[np.ndarray] = []
        bucket_weights: list[np.ndarray] = []
        bucket_S: list[np.ndarray] = []
        bucket_area: list[np.ndarray] = []
        bucket_moment: list[np.ndarray] = []
        if cells_with.size:
            group_of = self._group_of_cell[cells_with]
            cond_of = condition_cell[cells_with].astype(np.int64)
            order = np.lexsort((cond_of, group_of))
            sorted_cells = cells_with[order]
            sorted_group = group_of[order]
            sorted_cond = cond_of[order]
            change = (sorted_group[1:] != sorted_group[:-1]) | (
                sorted_cond[1:] != sorted_cond[:-1]
            )
            starts = np.concatenate(([0], np.flatnonzero(change) + 1))
            ends = np.concatenate((starts[1:], [sorted_cells.size]))
            cell_weights = np.where(A_cell > 0.0, A_cell, 1.0)
            S_sorted = S_cell[sorted_cells]
            A_sorted = A_cell[sorted_cells]
            moment_sorted = A_sorted[:, None] * centres[sorted_cells]
            sums_S = np.add.reduceat(S_sorted, starts, axis=0)
            sums_area = np.add.reduceat(A_sorted, starts)
            sums_moment = np.add.reduceat(moment_sorted, starts, axis=0)
            weights_sorted = cell_weights[sorted_cells]
            for number, (first, last) in enumerate(zip(starts, ends, strict=True)):
                key = (int(sorted_group[first]), int(sorted_cond[first]))
                cell_index[key] = number
                bucket_cells.append(sorted_cells[first:last])
                bucket_weights.append(weights_sorted[first:last])
                bucket_S.append(sums_S[number])
                bucket_area.append(sums_area[number])
                bucket_moment.append(sums_moment[number])

        # Attach the surface quadrature samples per (group, condition).
        sample_cell = np.asarray(geom.interface_sample_cell, dtype=np.int64)
        sample_points = np.asarray(geom.interface_sample_point, dtype=float)
        sample_normals = np.asarray(geom.interface_sample_normal, dtype=float)
        sample_weights = np.asarray(geom.interface_sample_weight, dtype=float)
        sample_by_key: dict[
            tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        if sample_cell.size:
            keep_sample = self.fluid[sample_cell]
            chosen_cells = sample_cell[keep_sample]
            if chosen_cells.size:
                sample_group = self._group_of_cell[chosen_cells]
                sample_cond = condition_cell[chosen_cells].astype(np.int64)
                sample_order = np.lexsort((sample_cond, sample_group))
                ordered_group = sample_group[sample_order]
                ordered_cond = sample_cond[sample_order]
                sample_change = (ordered_group[1:] != ordered_group[:-1]) | (
                    ordered_cond[1:] != ordered_cond[:-1]
                )
                sample_starts = np.concatenate(([0], np.flatnonzero(sample_change) + 1))
                sample_ends = np.concatenate((sample_starts[1:], [chosen_cells.size]))
                ordered_points = sample_points[keep_sample][sample_order]
                ordered_normals = sample_normals[keep_sample][sample_order]
                ordered_weights = sample_weights[keep_sample][sample_order]
                for first, last in zip(sample_starts, sample_ends, strict=True):
                    key = (int(ordered_group[first]), int(ordered_cond[first]))
                    sample_by_key[key] = (
                        ordered_points[first:last],
                        ordered_normals[first:last],
                        ordered_weights[first:last],
                    )

        keys = sorted(set(cell_index) | set(sample_by_key))
        records: list[dict[str, Any]] = []
        for key in keys:
            if key not in cell_index:
                continue
            number = cell_index[key]
            g, cid = key
            cells = bucket_cells[number]
            if cells.size == 0:
                continue
            S = bucket_S[number]
            area = float(bucket_area[number])
            Sn = float(np.linalg.norm(S))
            centroid = (
                bucket_moment[number] / area
                if area > 0.0
                else self.group_centroids[g].copy()
            )
            X = self.group_centroids[g]
            first_cell = int(cells[0])
            cell_size = float(np.min(self.cells.sizes[first_cell]))
            max_distance = max(
                4.0 * cell_size,
                4.0 * float(np.linalg.norm(self._sizes[first_cell])),
            )
            condition = self._body_conditions[cid]
            cond_body = self._condition_bodies[cid]
            cell_threshold = float(threshold[first_cell])
            normal = np.zeros(ndim)
            pb = centroid.copy()
            distance = 0.0
            use_gradient_flux = bool(
                ndim > 2
                and Sn > cell_threshold
                and not _condition_is_floating(condition)
                and self.coarse_fine != "symmetric"
            )
            # The surface point and distance feed only the two-point flux of
            # Dirichlet/floating bodies; the 3D gradient flux and Neumann
            # bodies never read them, so skip their root search.
            needs_surface = _condition_is_dirichlet(condition) and not use_gradient_flux

            fallback = float(np.linalg.norm(X - centroid))
            if fallback <= 1.0e-6 * max(cell_size, 1e-300):
                fallback = 0.25 * cell_size
            if Sn > cell_threshold:
                normal = S / Sn
                if needs_surface:
                    located = _locate_surface_point(cond_body, X, normal, max_distance)
                    if located is not None:
                        pb, distance = located
                    else:
                        distance = fallback
                else:
                    distance = fallback
            else:
                if cond_body.has_level_set:
                    phi = float(np.asarray(cond_body.level_set(X[:, None]))[0])
                    if phi > 0.0:
                        step = 1.0e-4 * max(cell_size, 1.0e-14)
                        gradient = np.zeros(ndim)
                        for axis in range(ndim):
                            plus = X.copy()
                            minus = X.copy()
                            plus[axis] += step
                            minus[axis] -= step
                            gradient[axis] = (
                                float(np.asarray(cond_body.level_set(plus[:, None]))[0])
                                - float(
                                    np.asarray(cond_body.level_set(minus[:, None]))[0]
                                )
                            ) / (2.0 * step)
                        glen = float(np.linalg.norm(gradient))
                        if glen > 0.0:
                            normal = gradient / glen
                            if needs_surface:
                                located = _locate_surface_point(
                                    cond_body, X, normal, max_distance
                                )
                                if located is not None:
                                    pb, distance = located
                if needs_surface and distance <= 0.0:
                    distance = fallback
                    pb = centroid.copy()
                elif distance <= 0.0:
                    distance = fallback
            if needs_surface:
                if Sn > cell_threshold:
                    k_geom = Sn / max(distance, 1.0e-14 * max(cell_size, 1e-300))
                else:
                    k_geom = area / max(distance, 1.0e-14 * max(cell_size, 1e-300))
            else:
                k_geom = 0.0
            record: dict[str, Any] = {
                "g": g,
                "cond_id": cid,
                "cells": cells,
                "weights": bucket_weights[number],
                "S": S,
                "area": area,
                "centroid": centroid,
                "normal": normal,
                "pb": pb,
                "distance": distance,
                "k_geom": float(k_geom),
                "use_gradient_flux": use_gradient_flux,
            }
            sample = sample_by_key.get(key)
            if sample is not None:
                (
                    record["sample_points"],
                    record["sample_normals"],
                    record["sample_weights"],
                ) = sample
            else:
                record["sample_points"] = np.zeros((0, ndim))
                record["sample_normals"] = np.zeros((0, ndim))
                record["sample_weights"] = np.zeros(0)
            records.append(record)
        self._interface_records = records

    # Domain boundary records ---------------------------------------------#
    def _build_domain_records(self) -> None:
        geom = self.geometry
        batches: list[dict[str, Any]] = []
        for axis in range(self._ndim):
            boundary = geom.boundary(axis)
            cell = np.asarray(boundary["cell"], dtype=np.int64)
            side = np.asarray(boundary["side"], dtype=np.int64)
            rectangle = np.asarray(boundary["rectangle"], dtype=bool)
            vector = np.asarray(boundary["open_vector"], dtype=float)
            open_area = np.linalg.norm(vector, axis=1)
            area = np.asarray(boundary["area"], dtype=float)
            centroid = np.asarray(boundary["centroid"], dtype=float)
            keep = (
                (open_area > 0.0)
                & (open_area > 1e-14 * np.maximum(area, 1e-300))
                & self.fluid[cell]
            )
            cell = cell[keep]
            side = side[keep]
            rectangle = rectangle[keep]
            open_area = open_area[keep]
            vector = vector[keep]
            centroid = centroid[keep]
            if cell.size == 0:
                continue
            groups = self._group_of_cell[cell]
            for side_value in (0, 1):
                selected = side == side_value
                if not np.any(selected):
                    continue
                sub_cells = cell[selected]
                sub_groups = groups[selected]
                sub_rect = rectangle[selected]
                sub_area = open_area[selected]
                sub_vector = vector[selected]
                sub_points = centroid[selected]
                names = np.full(sub_cells.size, INNER, dtype=object)
                names[sub_rect] = _face_name(axis, side_value)
                for face_name in np.unique(names):
                    mine = names == face_name
                    face_key = str(face_name)
                    if face_key not in self._faces:
                        continue
                    sign = 1.0 if side_value == 1 else -1.0
                    normal = sign * sub_vector[mine]
                    normal = (
                        normal
                        / np.maximum(np.linalg.norm(normal, axis=1), 1e-300)[:, None]
                    )
                    batch = {
                        "face": face_key,
                        "condition": self._faces[face_key],
                        "groups": sub_groups[mine].copy(),
                        "cells": sub_cells[mine].copy(),
                        "areas": sub_area[mine].copy(),
                        "points": sub_points[mine].copy(),
                        "normals": np.asarray(normal, dtype=float).copy(),
                    }
                    batches.append(batch)
        # geometric decomposition from the group centroid to each boundary point
        for batch in batches:
            groups = batch["groups"]
            points = batch["points"]
            normals = batch["normals"]
            d = points - self.group_centroids[groups]
            d2 = np.einsum("ij,ij->i", d, d)
            nd = np.einsum("ij,ij->i", normals, d)
            char = self._char_length[batch["cells"]]
            coef = np.zeros(groups.size)
            vec = np.zeros((groups.size, self._ndim))
            good = (d2 > (1e-12 * np.maximum(char, 1e-14)) ** 2) & (nd > 0.0)
            coef[good] = nd[good] / d2[good]
            vec[good] = normals[good] - coef[good, None] * d[good]
            if np.any(~good):
                coef[~good] = 1.0 / np.maximum(0.5 * char[~good], 1e-14)
                vec[~good] = 0.0
            batch["coef_dir"] = coef
            batch["vec"] = vec
        self._domain_batches = batches

    # Least-squares gradients ---------------------------------------------#
    def _build_gradient(self) -> None:
        """Build least-squares gradients and their constant boundary terms."""
        # interface records must exist before boundary observations; build
        # them here if this is the first pass after domain records
        if not self._interface_records:
            self._build_interface_records()
        ng = self.num_groups
        ndim = self._ndim
        X = self.group_centroids
        chars = np.full(ng, np.inf)
        fluid_cells = np.flatnonzero(self.fluid)
        cell_char = np.min(self.cells.sizes, axis=1)
        np.minimum.at(chars, self._group_of_cell[fluid_cells], cell_char[fluid_cells])
        chars = np.where(np.isfinite(chars), chars, 0.0)

        # neighbour observations: one row per (group, adjacent group)
        adjacency = self._group_adjacency
        counts = np.fromiter(
            (len(entries) for entries in adjacency), dtype=np.int64, count=ng
        )
        src = np.repeat(np.arange(ng, dtype=np.int64), counts)
        dst = np.fromiter(
            (other for entries in adjacency for other in sorted(entries)),
            dtype=np.int64,
            count=int(counts.sum()),
        )
        delta = X[dst] - X[src]
        distance = np.einsum("ij,ij->i", delta, delta)
        near = distance > 0.0
        src, dst, delta, distance = (
            src[near],
            dst[near],
            delta[near],
            distance[near],
        )
        weight = 1.0 / distance

        # The normal matrix of every group, its neighbour right-hand side and
        # the boundary observations, assembled in bulk.
        others = np.zeros((ng, ndim, ndim))
        sumd = np.zeros((ng, ndim))
        if src.size:
            for comp in range(ndim):
                weighted = weight * delta[:, comp]
                sumd[:, comp] = np.bincount(src, weights=weighted, minlength=ng)
                for other in range(ndim):
                    others[:, comp, other] = np.bincount(
                        src, weights=weighted * delta[:, other], minlength=ng
                    )

        def add_dirichlet(
            groups: np.ndarray, points: np.ndarray, key: tuple[str, Any, str]
        ) -> None:
            if groups.size == 0:
                return
            direction = points - X[groups]
            r2 = np.einsum("ij,ij->i", direction, direction)
            keep = r2 > 0.0
            if not np.any(keep):
                return
            g = groups[keep]
            d = direction[keep]
            w = 1.0 / r2[keep]
            for comp in range(ndim):
                weighted = w * d[:, comp]
                sumd[:, comp] += np.bincount(g, weights=weighted, minlength=ng)
                for other in range(ndim):
                    others[:, comp, other] += np.bincount(
                        g, weights=weighted * d[:, other], minlength=ng
                    )
            obs_groups.append(g)
            obs_a.append(d)
            obs_w.append(w)
            obs_points.append(points[keep])
            code = key_codes.setdefault(key, len(key_codes))
            obs_codes.append(np.full(g.size, code, dtype=np.int64))
            obs_dirichlet.append(np.ones(g.size, dtype=bool))

        def add_neumann(
            groups: np.ndarray,
            points: np.ndarray,
            normals: np.ndarray,
            factors: np.ndarray,
            key: tuple[str, Any, str],
        ) -> None:
            if groups.size == 0:
                return
            direction = points - X[groups]
            offset = np.einsum("ij,ij->i", direction, normals)
            character = np.maximum(np.abs(offset), chars[groups])
            w = factors / np.maximum(character * character, 1.0)
            for comp in range(ndim):
                weighted = w * normals[:, comp]
                for other in range(ndim):
                    others[:, comp, other] += np.bincount(
                        groups, weights=weighted * normals[:, other], minlength=ng
                    )
            obs_groups.append(groups)
            obs_a.append(normals)
            obs_w.append(w)
            obs_points.append(points)
            code = key_codes.setdefault(key, len(key_codes))
            obs_codes.append(np.full(groups.size, code, dtype=np.int64))
            obs_dirichlet.append(np.zeros(groups.size, dtype=bool))

        obs_groups: list[np.ndarray] = []
        obs_a: list[np.ndarray] = []
        obs_w: list[np.ndarray] = []
        obs_points: list[np.ndarray] = []
        obs_codes: list[np.ndarray] = []
        obs_dirichlet: list[np.ndarray] = []
        key_codes: dict[tuple[str, Any, str], int] = {}
        for batch in self._domain_batches:
            groups = batch["groups"]
            if groups.size == 0:
                continue
            condition = batch["condition"]
            if isinstance(condition, Dirichlet):
                add_dirichlet(groups, batch["points"], ("face", batch["face"], "value"))
            else:
                add_neumann(
                    groups,
                    batch["points"],
                    batch["normals"],
                    np.ones(groups.size),
                    ("face", batch["face"], "gradient"),
                )
        for record in self._interface_records:
            g = int(record["g"])
            cond_id = int(record["cond_id"])
            condition = self._body_conditions[cond_id]
            if _condition_is_dirichlet(condition):
                key = ("body", cond_id, "value")
                samples = record["sample_points"]
                if samples.shape[0] and record.get("use_gradient_flux", False):
                    points = samples
                else:
                    points = np.asarray(record["pb"], dtype=float)[None, :]
                add_dirichlet(np.full(points.shape[0], g, dtype=np.int64), points, key)
            else:
                key = ("body", cond_id, "gradient")
                samples = record["sample_points"]
                weights = record["sample_weights"]
                area = float(record["area"])
                if samples.shape[0] and area > 0.0 and weights.size == samples.shape[0]:
                    points = samples
                    normals = record["sample_normals"]
                    factors = weights / area
                elif np.linalg.norm(record["normal"]) > 0.0:
                    points = np.asarray(record["centroid"], dtype=float)[None, :]
                    normals = np.asarray(record["normal"], dtype=float)[None, :]
                    factors = np.ones(1)
                else:
                    continue
                add_neumann(
                    np.full(points.shape[0], g, dtype=np.int64),
                    points,
                    normals,
                    factors,
                    key,
                )

        # Invert the normal matrices in one batch.  Groups whose matrix is
        # rank deficient or ill-conditioned fall back to the per-group loop
        # below, which may widen the neighbourhood before inverting.
        trace = np.einsum("gii->g", others)
        positive = trace > 0.0
        flagged = np.zeros(ng, dtype=bool)
        positions = np.flatnonzero(positive)
        if positions.size:
            singular = np.linalg.svd(others[positions], compute_uv=False)
            largest = singular[:, 0]
            smallest = singular[:, -1]
            tolerance = largest * ndim * np.finfo(float).eps
            rank = np.sum(singular > tolerance[:, None], axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                condition = np.where(smallest > 0.0, largest / smallest, np.inf)
            bad = (rank < ndim) | (condition > 1.0e10)
            flagged[positions[bad]] = True
        minv = np.zeros((ng, ndim, ndim))
        simple = np.flatnonzero(positive & ~flagged)
        if simple.size:
            regularized = others[simple] + (
                1.0e-14 * trace[simple, None, None] * np.eye(ndim)
            )
            minv[simple] = np.linalg.inv(regularized)

        rows: list[list[np.ndarray]] = [[] for _ in range(ndim)]
        cols: list[list[np.ndarray]] = [[] for _ in range(ndim)]
        values: list[list[np.ndarray]] = [[] for _ in range(ndim)]
        if simple.size:
            simple_mask = np.zeros(ng, dtype=bool)
            simple_mask[simple] = True
            keep = simple_mask[src]
            if np.any(keep):
                coefficient = np.einsum(
                    "nij,nj->ni",
                    minv[src[keep]],
                    weight[keep, None] * delta[keep],
                )
                for comp in range(ndim):
                    rows[comp].append(src[keep])
                    cols[comp].append(dst[keep])
                    values[comp].append(coefficient[:, comp])
            own = -np.einsum("nij,nj->ni", minv[simple], sumd[simple])
            for comp in range(ndim):
                rows[comp].append(simple)
                cols[comp].append(simple)
                values[comp].append(own[:, comp])

        if obs_groups:
            obs_g = np.concatenate(obs_groups)
            obs_a_all = np.concatenate(obs_a)
            obs_w_all = np.concatenate(obs_w)
            obs_p_all = np.concatenate(obs_points)
            obs_code = np.concatenate(obs_codes)
            obs_is_dirichlet = np.concatenate(obs_dirichlet)
        else:
            obs_g = np.zeros(0, dtype=np.int64)
            obs_a_all = np.zeros((0, ndim))
            obs_w_all = np.zeros(0)
            obs_p_all = np.zeros((0, ndim))
            obs_code = np.zeros(0, dtype=np.int64)
            obs_is_dirichlet = np.zeros(0, dtype=bool)
        order = np.argsort(obs_g, kind="stable")
        sorted_g = obs_g[order]
        for g in np.flatnonzero(flagged):
            lo = int(np.searchsorted(sorted_g, g, side="left"))
            hi = int(np.searchsorted(sorted_g, g, side="right"))
            indices = order[lo:hi]
            candidate = set(adjacency[g])
            rounds = 0
            while True:
                neighbours = sorted(candidate)
                matrix = np.zeros((ndim, ndim))
                coefficients: dict[int, np.ndarray] = {}
                local_sum = np.zeros(ndim)
                for other in neighbours:
                    step = X[other] - X[g]
                    r2 = float(np.dot(step, step))
                    if r2 > 0.0:
                        w = 1.0 / r2
                        matrix += w * np.outer(step, step)
                        contribution = w * step
                        local_sum += contribution
                        coefficients[other] = (
                            coefficients.get(other, np.zeros(ndim)) + contribution
                        )
                for index in indices:
                    a = obs_a_all[index]
                    w = float(obs_w_all[index])
                    matrix += w * np.outer(a, a)
                    if obs_is_dirichlet[index]:
                        local_sum += w * a
                if np.trace(matrix) <= 0.0:
                    inverse = np.zeros((ndim, ndim))
                else:
                    rank = int(np.linalg.matrix_rank(matrix))
                    condition = (
                        float(np.linalg.cond(matrix)) if rank == ndim else np.inf
                    )
                    if (rank < ndim or condition > 1.0e10) and rounds < 3:
                        expanded = set(candidate)
                        for other in candidate:
                            expanded.update(adjacency[other])
                        expanded.discard(g)
                        if expanded != candidate:
                            candidate = expanded
                            rounds += 1
                            continue
                    matrix = matrix + 1.0e-14 * np.trace(matrix) * np.eye(ndim)
                    if np.linalg.cond(matrix) > 1.0e12:
                        inverse = np.linalg.pinv(matrix)
                    else:
                        inverse = np.linalg.inv(matrix)
                minv[g] = inverse
                for other, coefficient in coefficients.items():
                    vector = inverse @ coefficient
                    for comp in range(ndim):
                        rows[comp].append(np.asarray([g], dtype=np.int64))
                        cols[comp].append(np.asarray([other], dtype=np.int64))
                        values[comp].append(np.asarray([vector[comp]]))
                own = inverse @ (-local_sum)
                for comp in range(ndim):
                    rows[comp].append(np.asarray([g], dtype=np.int64))
                    cols[comp].append(np.asarray([g], dtype=np.int64))
                    values[comp].append(np.asarray([own[comp]]))
                break

        self._G_components = []
        for comp in range(ndim):
            if rows[comp]:
                matrix = sparse.csr_matrix(
                    (
                        np.concatenate(values[comp]).astype(float),
                        (
                            np.concatenate(rows[comp]).astype(np.int64),
                            np.concatenate(cols[comp]).astype(np.int64),
                        ),
                    ),
                    shape=(ng, ng),
                )
                matrix.sum_duplicates()
                matrix.sort_indices()
            else:
                matrix = sparse.csr_matrix((ng, ng), dtype=float)
            self._G_components.append(matrix)
        observations_by_key: dict[tuple[str, Any, str], dict[str, Any]] = {}
        if obs_g.size:
            obs_coef = np.einsum(
                "nij,nj->ni", minv[obs_g], obs_w_all[:, None] * obs_a_all
            )
            for key, code in key_codes.items():
                chosen = np.flatnonzero(obs_code == code)
                observations_by_key[key] = {
                    "groups": obs_g[chosen],
                    "coef": obs_coef[chosen],
                    "points": obs_p_all[chosen],
                }
        self._ls_const_obs = observations_by_key

    # Values and constants ------------------------------------------------#
    def _update_gconst(self) -> np.ndarray:
        ng = self.num_groups
        ndim = self._ndim
        gconst = np.zeros((ng, ndim), dtype=complex)
        for key, bucket in self._ls_const_obs.items():
            kind, ident, field = key
            if len(bucket["groups"]) == 0:
                continue
            condition: Condition = (
                self._faces[ident]
                if kind == "face"
                else self._body_conditions[int(ident)]
            )
            if _condition_is_dirichlet(condition):
                field_value = _condition_value_field(condition)
            else:
                field_value = _condition_gradient_field(condition)
            points = np.asarray(bucket["points"], dtype=float)
            coeff = np.asarray(bucket["coef"], dtype=float)
            groups = np.asarray(bucket["groups"], dtype=np.int64)
            vals = _evaluate_boundary(field_value, points, f"{kind} {field}")
            contributions = coeff * vals[:, None]
            np.add.at(gconst, groups, contributions)
        return gconst

    def _update_values(self) -> None:
        gconst = self._update_gconst()
        ng = self.num_groups
        constant = np.zeros(ng, dtype=complex)
        # internal face gradient constants
        nf = self._internal_gi.size
        if nf:
            gi = self._internal_gi
            gj = self._internal_gj
            gsum = gconst[gi] + gconst[gj]
            contribution = np.sum(self._face_const_coeff * gsum, axis=1)
            np.add.at(constant, gi, contribution)
            np.add.at(constant, gj, -contribution)
        # domain boundary values and Neumann fluxes
        for batch in self._domain_batches:
            condition = batch["condition"]
            groups = batch["groups"]
            points = batch["points"]
            cells = batch["cells"]
            areas = batch["areas"]
            if isinstance(condition, Dirichlet):
                values = _evaluate_boundary(condition.value, points, "domain Dirichlet")
                a_cell = self.diffusion_cells[cells]
                qcoef = a_cell * areas * batch["coef_dir"]
                contribution = qcoef * values
                if self.coarse_fine == "conservative":
                    vec_coeff = a_cell[:, None] * areas[:, None] * batch["vec"]
                    contribution = contribution + np.sum(
                        vec_coeff * gconst[groups], axis=1
                    )
                np.add.at(constant, groups, contribution)
            else:
                gradient = _evaluate_boundary(
                    condition.gradient, points, "domain Neumann"
                )
                a_cell = self.diffusion_cells[cells]
                contribution = a_cell * areas * gradient
                np.add.at(constant, groups, contribution)
        # embedded interface values and Neumann fluxes
        for record in self._interface_records:
            g = int(record["g"])
            condition = self._body_conditions[record["cond_id"]]
            coeff = float(record["coeff"])
            if isinstance(condition, (Dirichlet, EmbeddedDirichlet)):
                if record.get("use_gradient_flux", False):
                    constant[g] -= coeff * np.dot(record["S"], gconst[g])
                else:
                    value = _evaluate_boundary(
                        condition.value,
                        record["pb"][None, :],
                        "body Dirichlet",
                    )
                    constant[g] += coeff * value[0]
            elif _condition_is_floating(condition):
                continue
            else:
                gradient_field = _condition_gradient_field(condition)
                sample_points = record["sample_points"]
                if sample_points.shape[0] and record["sample_weights"].size:
                    gradient = _evaluate_boundary(
                        gradient_field,
                        sample_points,
                        "body Neumann",
                    )
                    integral = np.dot(record["sample_weights"], gradient)
                    constant[g] -= float(record["a_iface"]) * integral
                else:
                    gradient = _evaluate_boundary(
                        gradient_field,
                        record["centroid"][None, :],
                        "body Neumann",
                    )
                    constant[g] -= coeff * gradient[0]
        constant = _real_if_possible(constant)
        gconst = _real_if_possible(gconst)
        self._gconst = gconst
        self.gconst = gconst
        self._constant = constant

    # Floating conductors --------------------------------------------------#
    def _gconst_sensitivity(self, cond_id: int) -> np.ndarray:
        """Derivative of the reconstructed gradient constants wrt a body value."""
        gderiv = np.zeros((self.num_groups, self._ndim), dtype=float)
        bucket = self._ls_const_obs.get(("body", cond_id, "value"))
        if bucket and len(bucket["groups"]):
            groups = np.asarray(bucket["groups"], dtype=np.int64)
            coeff = np.asarray(bucket["coef"], dtype=float)
            np.add.at(gderiv, groups, coeff)
        return gderiv

    def _constant_sensitivity(self, cond_id: int) -> np.ndarray:
        """Derivative of the boundary constant rhs wrt one floating body value."""
        gderiv = self._gconst_sensitivity(cond_id)
        ng = self.num_groups
        constant = np.zeros(ng, dtype=float)
        nf = self._internal_gi.size
        if nf:
            gi = self._internal_gi
            gj = self._internal_gj
            gsum = gderiv[gi] + gderiv[gj]
            contribution = np.sum(self._face_const_coeff * gsum, axis=1)
            np.add.at(constant, gi, contribution)
            np.add.at(constant, gj, -contribution)
        if self.coarse_fine == "conservative":
            for batch in self._domain_batches:
                if not isinstance(batch["condition"], Dirichlet):
                    continue
                groups = batch["groups"]
                cells = batch["cells"]
                areas = batch["areas"]
                a_cell = self.diffusion_cells[cells]
                vec_coeff = a_cell[:, None] * areas[:, None] * batch["vec"]
                contribution = np.sum(vec_coeff * gderiv[groups], axis=1)
                np.add.at(constant, groups, contribution)
        for record in self._interface_records:
            g = int(record["g"])
            condition = self._body_conditions[record["cond_id"]]
            coeff = float(record["coeff"])
            if record.get("use_gradient_flux", False):
                constant[g] -= coeff * np.dot(record["S"], gderiv[g])
            elif record["cond_id"] == cond_id and _condition_is_floating(condition):
                constant[g] += coeff
        return constant

    def _build_floating_coupling(self) -> None:
        """Attach floating-conductor unknowns to the group stiffness matrix."""
        self._floating_ids = [
            number
            for number, condition in enumerate(self._body_conditions)
            if _condition_is_floating(condition)
        ]
        self._floating_columns = {
            cond_id: column for column, cond_id in enumerate(self._floating_ids)
        }
        count = len(self._floating_ids)
        self.num_floating = count
        self.num_unknowns = self.num_groups + count
        if count == 0:
            self._stiffness = self._group_stiffness
            self._float_source = np.zeros(0)
            self._floating_masks: list[np.ndarray] = []
            self._last_floating_values = np.zeros(0)
            return
        ng = self.num_groups
        B = np.zeros((ng, count), dtype=float)
        C = sparse.lil_matrix((count, ng), dtype=float)
        D = np.zeros(count, dtype=float)
        sources: list[complex] = []
        masks: list[np.ndarray] = []
        centres = self.cells.centers.T
        for column, cond_id in enumerate(self._floating_ids):
            condition = self._body_conditions[cond_id]
            assert isinstance(condition, EmbeddedFloating)
            derivative = self._constant_sensitivity(cond_id)
            B[:, column] = -derivative
            sources.append(complex(condition.source))
            mask = self.solid & np.asarray(condition.inside(centres), dtype=bool)
            if not mask.any() and count == 1:
                mask = self.solid.copy()
            masks.append(mask)
            for record in self._interface_records:
                if record["cond_id"] != cond_id:
                    continue
                if record.get("use_gradient_flux", False):
                    continue
                coeff = float(record["coeff"])
                g = int(record["g"])
                C[column, g] -= coeff
                D[column] += coeff
        C_csr = sparse.csr_matrix(C)
        B_csr = sparse.csr_matrix(B)
        top = sparse.hstack([self._group_stiffness, B_csr], format="csr")
        bottom = sparse.hstack([C_csr, sparse.diags(D)], format="csr")
        stiffness = cast(sparse.csr_matrix, sparse.vstack([top, bottom], format="csr"))
        stiffness.sum_duplicates()
        stiffness.sort_indices()
        self._stiffness = stiffness
        self._float_source = _real_if_possible(np.asarray(sources, dtype=complex))
        self._floating_masks = masks
        self._last_floating_values = np.zeros(count, dtype=complex)

    # Stiffness and matrix ------------------------------------------------#
    def _build_stiffness(self) -> None:
        ndim = self._ndim
        ng = self.num_groups
        X = self.group_centroids
        a = self.diffusion_cells
        stiffness = sparse.csr_matrix((ng, ng), dtype=float)
        diag_extra = np.zeros(ng)
        # internal faces
        nf = self._internal_gi.size
        if nf:
            gi = self._internal_gi
            gj = self._internal_gj
            low = self._internal_low
            high = self._internal_high
            area = self._internal_area
            a_low = a[low]
            a_high = a[high]
            a_face = _mean(a_low, a_high, self._mean)
            qcoef = a_face * area * self._face_coef
            scale = np.maximum(a_low, a_high)
            jump = (
                (a_low > 0.0) & (a_high > 0.0) & (np.abs(a_low - a_high) > 0.1 * scale)
            )
            if np.any(jump):
                resistance = self._face_distance_low / np.where(
                    a_low > 0.0, a_low, 1.0
                ) + self._face_distance_high / np.where(a_high > 0.0, a_high, 1.0)
                q_jump = np.where(jump, area / np.maximum(resistance, 1e-300), qcoef)
                qcoef = q_jump
            face_vec = np.where(jump[:, None], self._face_vec_jump, self._face_vec)
            # (S_i - S_j)^T diag(qcoef) (S_i - S_j) is the symmetric
            # two-point Laplacian; expand it efficiently with selections
            selection_i = sparse.csr_matrix(
                (np.ones(nf), (np.arange(nf), gi)), shape=(nf, ng)
            )
            selection_j = sparse.csr_matrix(
                (np.ones(nf), (np.arange(nf), gj)), shape=(nf, ng)
            )
            difference = selection_i - selection_j
            stiffness = stiffness + difference.T @ sparse.diags(qcoef) @ difference
            if self.coarse_fine == "conservative":
                factor = 0.5 * a_face * area
                self._face_const_coeff = (
                    factor[:, None] * face_vec if nf else np.zeros((0, ndim))
                )
                sum_selection = selection_i + selection_j
                for comp in range(ndim):
                    weight = self._face_const_coeff[:, comp]
                    if not np.any(weight):
                        continue
                    selected = sum_selection @ self._G_components[comp]
                    stiffness = stiffness + (selection_j - selection_i).T @ (
                        sparse.diags(weight) @ selected
                    )
            else:
                self._face_const_coeff = np.zeros((nf, ndim))
        else:
            self._face_const_coeff = np.zeros((0, ndim))
        # domain boundary terms
        domain_diag = np.zeros(ng)
        for batch in self._domain_batches:
            condition = batch["condition"]
            if not isinstance(condition, Dirichlet):
                continue
            groups = batch["groups"]
            cells = batch["cells"]
            areas = batch["areas"]
            a_cell = a[cells]
            qcoef = a_cell * areas * batch["coef_dir"]
            np.add.at(domain_diag, groups, qcoef)
            if self.coarse_fine == "conservative":
                vec_coeff = a_cell[:, None] * areas[:, None] * batch["vec"]
                group_vec = np.zeros((ng, ndim))
                np.add.at(group_vec, groups, vec_coeff)
                for comp in range(ndim):
                    if np.any(group_vec[:, comp]):
                        stiffness = (
                            stiffness
                            - sparse.diags(group_vec[:, comp])
                            @ self._G_components[comp]
                        )
        # embedded interface terms
        interface_diag = np.zeros(ng)
        interface_grad = np.zeros((ng, ndim))
        for record in self._interface_records:
            cells = record["cells"]
            weights = record["weights"]
            total_weight = float(np.sum(weights))
            a_iface = (
                float(np.sum(weights * a[cells]) / total_weight)
                if total_weight > 0.0
                else 0.0
            )
            record["a_iface"] = a_iface
            condition = self._body_conditions[record["cond_id"]]
            if _condition_is_dirichlet(condition):
                if record.get("use_gradient_flux", False):
                    g = int(record["g"])
                    interface_grad[g] += a_iface * record["S"]
                    record["coeff"] = a_iface
                else:
                    coeff = a_iface * float(record["k_geom"])
                    interface_diag[int(record["g"])] += coeff
                    record["coeff"] = coeff
            else:
                record["coeff"] = a_iface * float(record["area"])
        for comp in range(ndim):
            if np.any(interface_grad[:, comp]):
                stiffness = (
                    stiffness
                    + sparse.diags(interface_grad[:, comp]) @ self._G_components[comp]
                )
        diag = diag_extra + domain_diag + interface_diag
        if np.any(diag):
            stiffness = stiffness + sparse.diags(diag)
        stiffness = cast(sparse.csr_matrix, sparse.csr_matrix(stiffness))
        stiffness.sum_duplicates()
        stiffness.sort_indices()
        self._group_stiffness = stiffness
        self._stiffness = stiffness
        has_interface_dirichlet = any(
            _condition_is_fixed_dirichlet(self._body_conditions[record["cond_id"]])
            for record in self._interface_records
        )
        self._dirichlet_present = bool(
            has_interface_dirichlet or np.any(domain_diag > 0.0)
        )
        del X

    def _refresh_matrix(self) -> None:
        if getattr(self, "num_floating", 0):
            if np.iscomplexobj(self.reaction_weight):
                extra = np.zeros(self.num_floating, dtype=complex)
            else:
                extra = np.zeros(self.num_floating)
            diagonal = np.concatenate([self.reaction_weight, extra])
        else:
            diagonal = self.reaction_weight
        reaction = sparse.diags(diagonal)
        self._matrix = (self.stiffness + reaction).tocsc()
        self._factorization = None
        self._solver_handle = None

    def _check_anchored(self) -> None:
        anchored = bool(self._dirichlet_present or np.any(self.reaction_weight != 0.0))
        if not anchored:
            raise ValueError(
                "the operator is singular: without a Dirichlet face or body "
                "condition or a reaction the solution is only known up to a "
                "constant"
            )
        if np.shape(self.matrix)[0]:
            empty = np.asarray(abs(self.matrix).sum(axis=1)).ravel() == 0.0
            if np.any(empty):
                raise ValueError(
                    f"the operator is singular: {int(np.sum(empty))} rows "
                    "have neither diffusion nor reaction"
                )

    def _factorize_matrix(self) -> None:
        self._check_anchored()
        self._factorization = None
        self._solver_handle = None
        if np.shape(self.matrix)[0] == 0:
            self.backend_used = "lu"
            return
        comm = self.hierarchy.comm
        size = comm.Get_size()
        requested = self.backend_requested
        if requested == "auto":
            if size > 1:
                selected = "distributed"
            elif np.shape(self.matrix)[0] <= 2048:
                selected = "lu"
            else:
                selected = "gmres"
        else:
            selected = requested
        if selected in ("lu", "direct"):
            self._factorization = scipy.sparse.linalg.splu(
                self.matrix, permc_spec="MMD_AT_PLUS_A"
            )
            self.backend_used = "lu"
            self.solver_info = {"backend": "lu"}
            return
        if selected == "distributed" or size > 1:
            self._solver_handle = _DistributedGMRES(
                self.matrix, comm, self.rtol, self.maxiter
            )
            self.backend_used = "distributed-gmres"
            self.solver_info = {
                "backend": "distributed-gmres",
                "rows": getattr(self._solver_handle, "local_rows", None),
            }
            return
        if selected in ("gmres", "iterative"):
            self._solver_handle = _GmresSolver(self.matrix, self.rtol, self.maxiter)
            self.backend_used = "gmres"
            self.solver_info = {"backend": "gmres"}
            return
        if selected in ("petsc", "amg", "multigrid"):
            if _HAS_PETSC and not np.iscomplexobj(self.matrix.data):
                try:
                    self._solver_handle = _PetscSolver(
                        self.matrix, selected, self.rtol, self.maxiter
                    )
                    self.backend_used = selected
                    self.solver_info = {"backend": selected}
                    return
                except Exception:
                    pass
            self._solver_handle = _GmresSolver(self.matrix, self.rtol, self.maxiter)
            self.backend_used = "gmres-fallback"
            self.solver_info = {
                "backend": "gmres-fallback",
                "requested": selected,
            }
            return
        raise ValueError(f"unknown solver backend {selected!r}")

    def __init__(
        self,
        hierarchy: AMRHierarchy,
        *,
        body: Any | Sequence[Any] | None = None,
        geometry: CutCellGeometry | None = None,
        boundary: Condition | Sequence[Condition] | None = None,
        faces: Mapping[str, Condition] | None = None,
        diffusion: CellValue = 1.0,
        reaction: CellValue = 0.0,
        mean: str = "harmonic",
        coarse_fine: str = "conservative",
        min_fraction: float = 1.0e-3,
        redistribution: str = "merge",
        order: int = 6,
        samples: int = 8,
        factorize: bool = True,
        check_connected: bool = True,
        backend: str = "lu",
        rtol: float = 1.0e-10,
        maxiter: int = 200,
    ) -> None:
        """Assemble the cut-cell operator and factorize it."""
        if (body is None) == (geometry is None):
            raise ValueError("give exactly one of body or geometry")
        if mean not in ("harmonic", "arithmetic"):
            raise ValueError(f"mean must be 'harmonic' or 'arithmetic', got {mean!r}")
        if coarse_fine not in ("conservative", "symmetric"):
            raise ValueError(
                "coarse_fine must be 'conservative' or 'symmetric', "
                f"got {coarse_fine!r}"
            )
        if redistribution not in ("merge", "none"):
            raise ValueError(
                f"redistribution must be 'merge' or 'none', got {redistribution!r}"
            )
        if not np.isfinite(min_fraction) or min_fraction < 0.0:
            raise ValueError("min_fraction must be a non-negative finite number")
        self.hierarchy = hierarchy
        self.coarse_fine = coarse_fine
        self._mean = mean
        self._min_fraction = float(min_fraction)
        self.redistribution = redistribution
        self._check_connected = bool(check_connected)
        self._factorize = bool(factorize)
        if backend not in _BACKENDS:
            raise ValueError(f"backend must be one of {_BACKENDS}, got {backend!r}")
        self.backend_requested = backend
        self.backend_used = backend
        self.rtol = float(rtol)
        self.maxiter = int(maxiter)
        self.solver_info: dict[str, Any] = {}
        if boundary is None:
            conditions = [Dirichlet(0.0)]
        elif isinstance(
            boundary,
            (Dirichlet, Neumann, EmbeddedDirichlet, EmbeddedNeumann, EmbeddedFloating),
        ):
            conditions = [boundary]
        else:
            conditions = list(boundary)
            if not conditions:
                raise ValueError("at least one embedded boundary condition is needed")
            if any(
                not isinstance(
                    item,
                    (
                        Dirichlet,
                        Neumann,
                        EmbeddedDirichlet,
                        EmbeddedNeumann,
                        EmbeddedFloating,
                    ),
                )
                for item in conditions
            ):
                raise TypeError(
                    "boundary must contain Dirichlet, Neumann or embedded conditions"
                )
        if geometry is not None:
            if not isinstance(geometry, CutCellGeometry):
                raise TypeError("geometry must be a CutCellGeometry")
            if geometry.hierarchy.ndim != hierarchy.ndim:
                raise ValueError("geometry and hierarchy have different dimensions")
            # The geometry carries its own hierarchy, cells and communicator;
            # keep the operator on that hierarchy so fields and collectives agree.
            self.hierarchy = geometry.hierarchy
            self.geometry = geometry
            adapted_parts = [geometry.body]
            body_conditions = [conditions[0]]
            if len(conditions) != 1:
                raise ValueError(
                    "a supplied geometry takes one embedded boundary condition"
                )
        else:
            raw_parts = [body] if not isinstance(body, (list, tuple)) else list(body)
            if not raw_parts:
                raise ValueError("at least one embedded body is needed")
            parts = [
                part if isinstance(part, EmbeddedBody) else embedded_body(part)
                for part in raw_parts
            ]
            ndim = hierarchy.ndim
            if any(part.ndim != ndim for part in parts):
                raise ValueError(
                    f"the body must be {ndim}D, got "
                    f"{sorted({part.ndim for part in parts})}"
                )
            if len(conditions) == 1:
                body_conditions = conditions * len(parts)
            elif len(conditions) == len(parts):
                body_conditions = conditions
            else:
                raise ValueError(
                    "give one embedded boundary condition, or one per body"
                )
            union = _union_body(parts)
            self.geometry = CutCellGeometry(
                hierarchy, union, order=order, samples=samples
            )
            adapted_parts = [
                _periodic_body(
                    part,
                    hierarchy.lower_bound,
                    hierarchy.upper_bound,
                    hierarchy.periodic,
                )
                for part in parts
            ]
        unique_conditions: list[Condition] = []
        condition_ids: list[int] = []
        for condition in body_conditions:
            found = None
            for number, existing in enumerate(unique_conditions):
                if type(existing) is type(condition) and existing == condition:
                    found = number
                    break
            if found is None:
                found = len(unique_conditions)
                unique_conditions.append(condition)
            condition_ids.append(found)
        self._body_conditions = unique_conditions
        self._body_part_condition = condition_ids
        self._body_parts = adapted_parts
        self._condition_bodies = [
            _union_body(
                [
                    part
                    for part, cid in zip(adapted_parts, condition_ids, strict=True)
                    if cid == cond_id
                ]
            )
            for cond_id in range(len(unique_conditions))
        ]
        self.cells = self.geometry.cells
        self._ndim = hierarchy.ndim
        self._faces = self._face_conditions(hierarchy, faces)
        self._diffusion_spec: CellValue = diffusion
        self._reaction_spec: CellValue = reaction
        self.fluid = self.geometry.volume_fraction > 0.0
        self.solid = ~self.fluid
        if not np.any(self.fluid):
            raise ValueError(
                "no fluid cells: the embedded body fills the domain "
                "(there are no unknowns to solve for)"
            )
        self._collect_raw_faces()
        self._build_groups()
        if self._check_connected:
            self._check_fluid_pieces()
        self._interface_records: list[dict[str, Any]] = []
        self._prepare_face_geometry()
        self._build_domain_records()
        self._build_gradient()
        self.diffusion_cells = self._evaluate_diffusion()
        self._build_stiffness()
        self.reaction_cells = self._evaluate_reaction()
        self._set_reaction_values()
        self._update_values()
        self._build_floating_coupling()
        self._matrix: sparse.csc_matrix | None = None
        self._factorization: Any = None
        self._solver_handle: Any = None
        self.last_solve: str | int = "direct"
        self._refresh_matrix()
        if self._factorize:
            self._factorize_matrix()

    def _update_floating_sources(self) -> None:
        if not getattr(self, "num_floating", 0):
            return
        sources = [
            complex(self._body_conditions[cond_id].source)  # type: ignore[union-attr]
            for cond_id in self._floating_ids
        ]
        self._float_source = _real_if_possible(np.asarray(sources, dtype=complex))

    @property
    def stiffness(self) -> sparse.csr_matrix:
        """The diffusion and boundary couplings on group unknowns (CSR)."""
        return self._stiffness

    @property
    def matrix(self) -> sparse.csc_matrix:
        """The operator on group unknowns (CSC), including reaction."""
        assert self._matrix is not None
        return self._matrix

    @property
    def constant(self) -> np.ndarray:
        """The boundary-value contribution to the right-hand side per group."""
        return self._constant

    def _solve_factorization(self, right_hand_side: np.ndarray) -> np.ndarray:
        factorization = self._factorization
        if factorization is not None:
            if not np.iscomplexobj(self.matrix) and np.iscomplexobj(right_hand_side):
                real = factorization.solve(
                    np.ascontiguousarray(np.real(right_hand_side))
                )
                imag = factorization.solve(
                    np.ascontiguousarray(np.imag(right_hand_side))
                )
                return real + 1j * imag
            if np.iscomplexobj(self.matrix) and not np.iscomplexobj(right_hand_side):
                right_hand_side = right_hand_side.astype(complex)
            return factorization.solve(right_hand_side)
        assert self._solver_handle is not None
        solution = self._solver_handle.solve(right_hand_side)
        self.solver_info["iterations"] = self._solver_handle.iterations
        self.solver_info["residual"] = self._solver_handle.residual
        return solution

    # Updates -------------------------------------------------------------#
    def set_reaction(self, reaction: CellValue) -> None:
        """Use a new reaction coefficient ``c`` without reassembling geometry."""
        self._reaction_spec = reaction
        self.reaction_cells = self._evaluate_reaction()
        self._set_reaction_values()
        self._refresh_matrix()
        if self._factorize:
            self._factorize_matrix()

    def set_diffusion(self, diffusion: CellValue) -> None:
        """Use a new diffusion coefficient ``a`` and reassemble the fluxes."""
        self._diffusion_spec = diffusion
        self.diffusion_cells = self._evaluate_diffusion()
        self._build_stiffness()
        self._update_values()
        self._build_floating_coupling()
        self._refresh_matrix()
        if self._factorize:
            self._factorize_matrix()

    def set_conditions(
        self,
        faces: Mapping[str, Condition] | None = None,
        boundary: Condition | Sequence[Condition] | None = None,
    ) -> None:
        """Change prescribed values, keeping each face/body condition kind."""
        if faces:
            for face, condition in faces.items():
                if face not in self._faces:
                    raise ValueError(f"{face} takes no condition")
                if type(condition) is not type(self._faces[face]):
                    raise ValueError(f"{face} cannot change its kind of condition")
                self._faces[face] = condition
            # update condition references on the domain batches
            for batch in self._domain_batches:
                if batch["face"] in self._faces:
                    batch["condition"] = self._faces[batch["face"]]
        if boundary is not None:
            if isinstance(
                boundary,
                (
                    Dirichlet,
                    Neumann,
                    EmbeddedDirichlet,
                    EmbeddedNeumann,
                    EmbeddedFloating,
                ),
            ):
                conditions = [boundary] * len(self._body_conditions)
            else:
                conditions = list(boundary)
                if len(conditions) != len(self._body_conditions):
                    raise ValueError(
                        "one embedded condition per body condition is needed"
                    )
            for old, new in zip(self._body_conditions, conditions, strict=True):
                if type(old) is not type(new):
                    raise ValueError("cannot change the kind of an embedded condition")
            self._body_conditions = conditions
            self._update_floating_sources()
        self._update_values()
        # Matrix does not depend on prescribed values; LU stays valid.

    # Solving and diagnostics --------------------------------------------#
    def group_values(self, values: np.ndarray) -> np.ndarray:
        """Volume-weighted group values from values on all leaf cells."""
        array = np.asarray(values)
        if array.shape == (self.num_groups,):
            return array
        if array.shape == (self.num_unknowns,):
            return array[: self.num_groups]
        if array.shape != (self.cells.num_cells,):
            raise ValueError(
                f"expected values on {self.cells.num_cells} cells or "
                f"{self.num_groups} groups, got {array.shape}"
            )
        dtype = complex if np.iscomplexobj(array) else float
        result = np.zeros(self.num_groups, dtype=dtype)
        fluid = self.fluid
        groups = self._group_of_cell[fluid]
        volumes = self.geometry.fluid_volume[fluid]
        np.add.at(result, groups, array[fluid] * volumes)
        return result / self.group_volumes

    def floating_values(self, values: np.ndarray) -> np.ndarray:
        """The values of the floating bodies in a solution ``values``."""
        count = self.num_floating
        if count == 0:
            return np.zeros(0)
        array = np.asarray(values)
        if array.shape == (self.num_unknowns,):
            return array[self.num_groups :]
        if array.shape == (self.cells.num_cells,):
            result = np.zeros(count, dtype=array.dtype)
            for column, mask in enumerate(self._floating_masks):
                if np.any(mask):
                    result[column] = array[np.flatnonzero(mask)[0]]
                else:
                    result[column] = self._last_floating_values[column]
            return result
        raise ValueError(
            f"expected values on {self.cells.num_cells} cells or the "
            f"{self.num_unknowns} unknowns, got {array.shape}"
        )

    def gradient(self, values: np.ndarray) -> np.ndarray:
        """Least-squares gradient of a cell field, ``(n_cells, ndim)``.

        The group values are the fluid-weighted averages of the leaf cells;
        the result is the reconstructed gradient at the leaf cell fluid
        centroids (zero on body cells).
        """
        group_values = self.group_values(values)
        dtype = np.result_type(group_values.dtype, self._gconst.dtype)
        gradient = np.zeros((self.cells.num_cells, self._ndim), dtype=dtype)
        fluid = self.fluid
        groups = self._group_of_cell[fluid]
        for comp in range(self._ndim):
            group_gradient = (
                self._G_components[comp] @ group_values + self._gconst[:, comp]
            )
            gradient[fluid, comp] = group_gradient[groups]
        return gradient

    def group_to_cells(self, group_solution: np.ndarray) -> np.ndarray:
        """Linearly reconstruct cell values from group unknowns."""
        group_values = np.asarray(group_solution)
        ng = self.num_groups
        ndim = self._ndim
        dtype = np.result_type(group_values.dtype, self._gconst.dtype)
        gradient = np.zeros((ng, ndim), dtype=dtype)
        for comp in range(ndim):
            gradient[:, comp] = (
                self._G_components[comp] @ group_values + self._gconst[:, comp]
            )
        result = np.zeros(self.cells.num_cells, dtype=dtype)
        fluid = self.fluid
        groups = self._group_of_cell[fluid]
        offset = self.geometry.centroids[fluid] - self.group_centroids[groups]
        result[fluid] = group_values[groups] + np.sum(gradient[groups] * offset, axis=1)
        return result

    def _group_source(
        self,
        source: CellValue | str | None,
        integrated: np.ndarray | None,
    ) -> np.ndarray:
        cells = self.cells
        if (source is None) == (integrated is None):
            raise ValueError("give either a source or an integrated source")
        if integrated is not None:
            load = np.asarray(integrated)
            if load.shape != (cells.num_cells,):
                raise ValueError(
                    f"expected values on the {cells.num_cells} cells, got {load.shape}"
                )
            cell_load = load
        else:
            if isinstance(source, str):
                values = cells.from_patches(source)
                cell_load = values * self.geometry.fluid_volume
            elif source is None:
                raise ValueError("give either a source or an integrated source")
            else:
                values = _evaluate_cell(
                    source,
                    self.geometry.centroids,
                    cells.num_cells,
                    "source",
                )
                cell_load = values * self.geometry.fluid_volume
        dtype = complex if np.iscomplexobj(cell_load) else float
        result = np.zeros(self.num_groups, dtype=dtype)
        fluid = self.fluid
        groups = self._group_of_cell[fluid]
        if dtype is complex:
            np.add.at(result, groups, cell_load[fluid])
        else:
            result = np.asarray(
                np.bincount(
                    groups,
                    weights=np.real(cell_load[fluid]),
                    minlength=self.num_groups,
                ),
                dtype=float,
            )
        return result

    def solve(
        self,
        source: CellValue | str | None = None,
        potential: str | None = None,
        *,
        integrated: np.ndarray | None = None,
        charge: np.ndarray | None = None,
    ) -> np.ndarray:
        """Solve for a cell source ``f``; return values on all leaf cells.

        ``source`` is a `CellValue` (evaluated at the fluid centroids) or a
        patch field name; ``integrated`` is the source already integrated over
        the fluid part of each leaf cell, and ``charge`` is the marker charge
        deposited on the leaf cells (`CutCellGeometry.deposit`).  Body cells
        are zero.  With ``potential`` the result is also written to that
        cell-centred field.
        """
        if charge is not None:
            if source is not None or integrated is not None:
                raise ValueError("give one of source, integrated or charge")
            integrated = charge
        source_group = self._group_source(source, integrated)
        if self.num_floating:
            right_hand_side = np.concatenate(
                [source_group + self._constant, self._float_source]
            )
        else:
            right_hand_side = source_group + self._constant
        if self._factorization is None and self._solver_handle is None:
            self._factorize_matrix()
        if np.shape(self.matrix)[0]:
            solution = self._solve_factorization(right_hand_side)
        else:
            solution = np.zeros(0)
        if np.iscomplexobj(solution) and np.all(np.imag(solution) == 0.0):
            solution = np.real(solution)
        group_solution = solution[: self.num_groups]
        result = self.group_to_cells(group_solution)
        if self.num_floating:
            self._last_floating_values = solution[self.num_groups :]
            for column, mask in enumerate(self._floating_masks):
                result[mask] = solution[self.num_groups + column]
        if np.iscomplexobj(result) and np.all(np.imag(result) == 0.0):
            result = np.real(result)
        if potential is not None:
            hierarchy = self.cells.hierarchy
            if potential not in hierarchy.field_names:
                hierarchy.allocate_field(potential, dtype=np.asarray(result).dtype)
            self.cells.to_patches(result, potential)
        return result

    def apply(self, values: np.ndarray) -> np.ndarray:
        """The operator matrix applied to group unknowns.

        ``values`` may be values on all leaf cells (converted with
        `group_values`) or group values (or the augmented vector including
        floating-body values); the result has one entry per group, plus one
        per floating body (its net flux row), including reaction but without
        the right-hand-side ``constant``.
        """
        group_values = self.group_values(values)
        if self.num_floating:
            floating = self.floating_values(values)
            augmented = np.concatenate([group_values, floating])
            return self.matrix @ augmented
        return self.matrix @ group_values

    def residual(
        self,
        values: np.ndarray,
        source: CellValue | str | None = None,
        *,
        integrated: np.ndarray | None = None,
    ) -> np.ndarray:
        """The group equation residual ``A u - source - constant``."""
        group_values = self.group_values(values)
        rhs = self._group_source(source, integrated) + self._constant
        if self.num_floating:
            augmented = np.concatenate([group_values, self.floating_values(values)])
            rhs = np.concatenate([rhs, self._float_source])
            return self.matrix @ augmented - rhs
        return self.matrix @ group_values - rhs

    def boundary_flux(self, values: np.ndarray) -> complex:
        """Total outward diffusive flux through the domain and body boundaries.

        The discrete flux is the sum over all boundary faces of
        ``a int n_out . grad u`` (the outward diffusive flux); it satisfies
        ``source_total + boundary_flux - reaction_integral = -sum(residual)``.
        """
        if not hasattr(self, "_gconst"):
            raise RuntimeError("operator values are not assembled")
        group_values = self.group_values(values)
        ndim = self._ndim
        gradient = np.zeros(
            (self.num_groups, ndim),
            dtype=complex if np.iscomplexobj(group_values) else float,
        )
        for comp in range(ndim):
            gradient[:, comp] = (
                self._G_components[comp] @ group_values + self._gconst[:, comp]
            )
        flux: Any = 0.0
        for batch in self._domain_batches:
            condition = batch["condition"]
            groups = batch["groups"]
            cells = batch["cells"]
            areas = batch["areas"]
            a_cell = self.diffusion_cells[cells]
            if isinstance(condition, Dirichlet):
                values_b = _evaluate_boundary(
                    condition.value, batch["points"], "domain Dirichlet"
                )
                qcoef = a_cell * areas * batch["coef_dir"]
                contribution = qcoef * (values_b - group_values[groups])
                if self.coarse_fine == "conservative":
                    vec_coeff = a_cell[:, None] * areas[:, None] * batch["vec"]
                    contribution = contribution + np.sum(
                        vec_coeff * gradient[groups], axis=1
                    )
                flux += np.sum(contribution)
            else:
                grad_b = _evaluate_boundary(
                    condition.gradient, batch["points"], "domain Neumann"
                )
                flux += np.sum(a_cell * areas * grad_b)
        floating_values = (
            self.floating_values(values) if self.num_floating else np.zeros(0)
        )
        for record in self._interface_records:
            g = int(record["g"])
            condition = self._body_conditions[record["cond_id"]]
            coeff = float(record["coeff"])
            if isinstance(condition, (Dirichlet, EmbeddedDirichlet)):
                if record.get("use_gradient_flux", False):
                    flux += -coeff * np.dot(record["S"], gradient[g])
                else:
                    value = _evaluate_boundary(
                        condition.value,
                        record["pb"][None, :],
                        "body Dirichlet",
                    )
                    flux += coeff * (value[0] - group_values[g])
            elif _condition_is_floating(condition):
                column = self._floating_columns[record["cond_id"]]
                flux += coeff * (floating_values[column] - group_values[g])
            else:
                gradient_field = _condition_gradient_field(condition)
                sample_points = record["sample_points"]
                if sample_points.shape[0] and record["sample_weights"].size:
                    grad_b = _evaluate_boundary(
                        gradient_field,
                        sample_points,
                        "body Neumann",
                    )
                    integral = np.dot(record["sample_weights"], grad_b)
                    flux += -float(record["a_iface"]) * integral
                else:
                    grad_b = _evaluate_boundary(
                        gradient_field,
                        record["centroid"][None, :],
                        "body Neumann",
                    )
                    flux += -coeff * grad_b[0]
        if isinstance(flux, np.ndarray):
            return complex(np.sum(flux))
        return complex(flux)

    def energy_balance(
        self,
        values: np.ndarray,
        source: CellValue | str | None = None,
        *,
        integrated: np.ndarray | None = None,
    ) -> dict[str, complex]:
        """Source, reaction integral, boundary flux and residual total."""
        group_values = self.group_values(values)
        source_total = complex(np.sum(self._group_source(source, integrated)))
        reaction = complex(np.sum(self.reaction_weight * group_values))
        residual_vector = self.residual(values, source, integrated=integrated)
        if self.num_floating:
            residual_vector = residual_vector[: self.num_groups]
        residual = complex(np.sum(residual_vector))
        return {
            "source": source_total,
            "reaction": reaction,
            "boundary_flux": self.boundary_flux(values),
            "residual": residual,
        }
