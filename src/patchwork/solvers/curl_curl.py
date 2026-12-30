r"""The curl–curl operator on the edge space of a 2D or 3D hierarchy.

`CurlCurl` solves

$$
\nabla\times(\nu\,\nabla\times\mathbf{A}) + \beta\,\mathbf{A} = \mathbf{J}
$$

for a vector potential (or an electric field) on the edges of the leaf cells:
the magnetoquasistatic field of a current (``beta = 0``, or ``beta = i omega
sigma`` in a conductor), or a time step of an implicit Maxwell solver. The
discrete operator is assembled from the spaces of `patchwork.spaces`,

$$
K = T_1^\top\big(C^\top M_2(\nu)\, C + M_1(\beta)\big) T_1,
$$

with the curl ``C`` from the edges to the faces (in 2D to the leaf cells), the
face mass ``M2`` weighted by ``nu`` and the edge mass ``M1`` by ``beta``, both
lumped (the finite-integration / Yee scheme) or consistent (Nédélec elements),
and the hanging edges eliminated by their constraints ``T1``. Faces of the
domain are ``"electric"`` (tangential ``A`` zero, a perfect conductor) or
``"magnetic"`` (the natural condition, tangential ``nu curl A`` zero);
periodic axes take none. ``C G = 0`` holds exactly, so the gradients are the
null space of the curl term: without ``beta`` the operator is singular, and
either a small ``gauge`` term (a weak Coulomb gauge) or hypre's AMS, which
solves the singular system for a divergence-free current, makes it solvable.

Material models the leaf-cell coefficients cannot express (cut cells, surface
impedances, conductances per edge) enter through ``face_mass`` (in place of
``M2(nu)``), ``edge_mass`` (an extra edge term) and ``fixed`` (more edges held
at zero, e.g. inside a perfect conductor); they may be complex, for the LU.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg
import scope_profiler as sp
from methodcard import method

from patchwork._profiling import PROFILE_TAGS
from patchwork.spaces.boundaries import faces_of
from patchwork.spaces.edges import CompositeEdges
from patchwork.spaces.faces import CompositeFaces
from patchwork.spaces.mass import METRICS, metric_radius
from patchwork.spaces.nodes import CompositeNodes

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import AMRHierarchy

#: A coefficient on the leaf cells: a number, an array over the leaf cells (in the
#: order of `CompositeNodes.cell_corners`) or a function of the cell centres.
Coefficient = float | complex | np.ndarray | Callable[..., Any]

#: The conditions of a face of the domain.
CONDITIONS = ("electric", "magnetic")

#: A matrix, or the diagonal of one as an array.
Operator = np.ndarray | sparse.spmatrix | sparse.sparray

#: The ways `CurlCurl` solves its system.
SOLVERS = ("lu", "ams", "auto")


def has_ams() -> bool:
    """Whether petsc4py is installed with hypre (for ``solver="ams"``)."""
    from patchwork.solvers.distributed import _has_package, has_petsc, petsc

    return has_petsc() and _has_package(petsc(), "hypre")


class AmsSolver:
    """A real symmetric edge system solved with conjugate gradients and hypre's AMS.

    ``matrix`` is the whole system on every rank; the rows are split evenly
    over the ranks of ``comm`` for PETSc, or this rank takes ``rows`` (start,
    end; the ranks' ranges in rank order). ``gradient`` maps the interior nodes
    to the unknown edges (AMS's discrete gradient) and ``constants`` are the
    edge values of the uniform fields along each axis. With ``singular`` (no
    ``beta`` term) AMS solves the curl–curl alone, for a right-hand side
    orthogonal to the gradients.

    Attributes:
        iterations: The conjugate gradient iterations of the last solve.
    """

    @sp.profile("patchwork.ams_setup", tags=PROFILE_TAGS)
    def __init__(
        self,
        matrix: sparse.csr_matrix,
        gradient: sparse.csr_matrix,
        constants: list[np.ndarray],
        comm: Any,
        *,
        singular: bool,
        rtol: float = 1.0e-10,
        options: Mapping[str, Any] | None = None,
        rows: tuple[int, int] | None = None,
    ) -> None:
        """Build the PETSc matrices, the AMS preconditioner and the Krylov solver."""
        from maybempi import petsc_comm

        from patchwork.solvers.distributed import petsc

        PETSc = petsc()  # noqa: N806 - PETSc's own name
        self.comm = petsc_comm(comm)
        size, rank = self.comm.getSize(), self.comm.getRank()
        n, nodes = int(np.shape(matrix)[0]), int(np.shape(gradient)[1])

        def split(count: int) -> tuple[int, int]:
            bounds = np.linspace(0, count, size + 1).astype(int)
            return int(bounds[rank]), int(bounds[rank + 1])

        self._rows = split(n) if rows is None else (int(rows[0]), int(rows[1]))
        node_rows = split(nodes)
        integer, scalar = PETSc.IntType, PETSc.ScalarType

        def aij(rows: sparse.csr_matrix, shape, columns_local: int) -> Any:
            rows = sparse.csr_matrix(rows)
            rows.sum_duplicates()
            rows.sort_indices()
            mat = PETSc.Mat().createAIJ(
                size=((int(np.shape(rows)[0]), shape[0]), (columns_local, shape[1])),
                csr=(
                    rows.indptr.astype(integer),
                    rows.indices.astype(integer),
                    rows.data.astype(scalar),
                ),
                comm=self.comm,
            )
            mat.assemble()
            return mat

        lo, hi = self._rows
        local = hi - lo
        self.matrix = aij(matrix[lo:hi], (n, n), local)
        self.matrix.setOption(PETSc.Mat.Option.SYMMETRIC, True)
        discrete_gradient = aij(
            gradient[lo:hi], (n, nodes), node_rows[1] - node_rows[0]
        )
        self._x, self._b = self.matrix.createVecs()
        vectors = []
        for constant in constants:
            vector = self.matrix.createVecLeft()
            vector.getArray()[...] = constant[lo:hi]
            vectors.append(vector)
        self._gather, self._everywhere = PETSc.Scatter.toAll(self._x)

        ksp = PETSc.KSP().create(comm=self.comm)
        ksp.setOptionsPrefix("patchwork_ams_")
        ksp.setOperators(self.matrix)
        ksp.setType("cg")
        ksp.setTolerances(rtol=rtol, atol=0.0, max_it=1000)
        pc = ksp.getPC()
        pc.setType("hypre")
        pc.setHYPREType("ams")
        pc.setHYPREDiscreteGradient(discrete_gradient)
        pc.setHYPRESetEdgeConstantVectors(*vectors)
        if singular:
            pc.setHYPRESetBetaPoissonMatrix(None)
        database = PETSc.Options()
        for key, value in (options or {}).items():
            database.setValue("patchwork_ams_" + key, value)
        ksp.setFromOptions()
        for key in options or {}:
            database.delValue("patchwork_ams_" + key)
        ksp.setUp()
        self.ksp = ksp
        self.iterations = 0
        # keep the PETSc objects the preconditioner refers to alive
        self._keep = (discrete_gradient, vectors)

    def solve_local(self, right_hand_side: np.ndarray) -> np.ndarray:
        """Solve for this rank's rows of the right-hand side; this rank's rows of the solution. Collective."""
        self._b.getArray()[...] = np.asarray(right_hand_side, dtype=float)
        self._x.set(0.0)
        self.ksp.solve(self._b, self._x)
        reason = self.ksp.getConvergedReason()
        if reason < 0:
            raise RuntimeError(f"AMS did not converge (reason {reason})")
        self.iterations = self.ksp.getIterationNumber()
        return self._x.getArray().copy()

    @sp.profile("patchwork.ams_solve", tags=PROFILE_TAGS)
    def solve(self, right_hand_side: np.ndarray) -> np.ndarray:
        """Solve; the solution on every rank. Collective."""
        lo, hi = self._rows
        self._b.getArray()[...] = np.asarray(right_hand_side, dtype=float)[lo:hi]
        self._x.set(0.0)
        self.ksp.solve(self._b, self._x)
        reason = self.ksp.getConvergedReason()
        if reason < 0:
            raise RuntimeError(f"AMS did not converge (reason {reason})")
        self.iterations = self.ksp.getIterationNumber()
        self._gather.scatter(self._x, self._everywhere)
        return self._everywhere.getArray().copy()


def _square(value: Operator, size: int, name: str) -> sparse.csr_matrix:
    """A ``size x size`` sparse matrix from a matrix or a diagonal."""
    if sparse.issparse(value):
        matrix = sparse.csr_matrix(value)
    else:
        array = np.asarray(value)
        if array.ndim != 1:
            raise ValueError(f"{name} must be a sparse matrix or a diagonal")
        matrix = sparse.csr_matrix(sparse.diags(array))
    if matrix.shape != (size, size):
        raise ValueError(f"{name} must be {size} x {size}, got {matrix.shape}")
    return matrix


@method(
    equations={
        "problem": r"\nabla\times(\nu\,\nabla\times\mathbf{A}) + \beta\,\mathbf{A} = \mathbf{J}, \qquad \mathbf{A}\times\mathbf{n} = 0 \ \text{(electric faces)}",
        "operator": r"K = T_1^\top\big(C^\top M_2(\nu)\,C + M_1(\beta) + \epsilon\, M_1(\nu / h^2) + M_e\big)\,T_1",
        "materials": r"M_2(\nu) \to M_2' \ (\texttt{face\_mass}), \qquad M_e \ (\texttt{edge\_mass}), \qquad e_k = 0 \ (\texttt{fixed})",
        "load": r"b = T_1^\top \ell, \qquad \ell_e = \int \mathbf{J}\cdot\mathbf{w}_e\, dV \quad (\ell = M_1 j \text{ for edge values } j \text{ of } \mathbf{J})",
        "null_space": r"C\,G = 0: \quad K\,G_r = \beta\text{-term only}",
    },
    assumptions=(
        "the domain fills its box; electric faces fix the tangential edges on them to zero",
        r"$\epsilon$ = `gauge`: a weak Coulomb gauge, needed by the LU when $\beta = 0$",
        r"AMS (hypre) for real coefficients; the LU also for complex $\beta = i\omega\sigma$",
        r"`face_mass` and `edge_mass` on all faces and edges (hanging ones included), e.g. cut cells or surface impedances; real for AMS",
        r"`metric='cylindrical'` (2D r–z): the meridional field $(A_r, A_z)$ and its azimuthal curl, every integral over the rings ($2\pi r\,dr\,dz$); the axis (`x_lower` at $r = 0$) takes the natural condition",
    ),
    references=(
        "[Hiptmair and Xu, SIAM J. Numer. Anal. 45, 2483 (2007)](https://doi.org/10.1137/060660588): the auxiliary space preconditioner",
        "[Kolev and Vassilevski, J. Comput. Math. 27, 604 (2009)](https://www.jstor.org/stable/43693530): AMS",
        "[Weiland, AEÜ 31, 116 (1977)](https://ui.adsabs.harvard.edu/abs/1977ArElU..31..116W): finite integration",
    ),
    components=(
        "patchwork.spaces.faces.CompositeFaces",
        "patchwork.spaces.edges.CompositeEdges.mass",
    ),
)
class CurlCurl:
    r"""Solve $\nabla\times(\nu\nabla\times\mathbf{A}) + \beta\mathbf{A} = \mathbf{J}$ on the edges.

    ``reluctivity`` (``nu``) and ``beta`` are coefficients on the leaf cells:
    numbers, arrays over the leaf cells or functions of the cell centres
    (``beta`` may be complex with the LU). ``faces`` maps the faces of the
    box (``"x_lower"``, ...) to ``"electric"`` (the default) or
    ``"magnetic"``. ``mass`` is ``"lumped"`` (finite integration, the
    staggered Yee scheme) or ``"consistent"`` (lowest-order Nédélec elements).
    ``gauge`` adds ``gauge * M1(nu / h**2)``, a weak Coulomb gauge that makes
    the operator nonsingular without ``beta``; it shifts the solution by
    ``O(gauge)``. ``solver`` is ``"lu"`` (SuperLU, every rank),
    ``"ams"`` (PETSc's conjugate gradients with hypre's AMS, rows split over
    the ranks; real coefficients) or ``"auto"`` (AMS where it applies, else
    the LU).

    ``face_mass`` replaces the face mass ``M2(nu)`` (in 2D the per-cell
    ``nu / area``) by a matrix, or its diagonal as an array, on all faces
    (hanging ones included): the reluctance of cut faces, a surface
    impedance. ``edge_mass``, likewise on all edges, is added to the
    operator: conductances per edge, e.g. sampled below the cell size.
    ``fixed`` marks more edges to hold at zero, e.g. those inside a
    perfect or a surface-impedance conductor. ``face_mass`` and
    ``edge_mass`` may be complex (with the LU).

    ``metric="cylindrical"`` solves on an r–z hierarchy for the meridional
    field ``(A_r, A_z)``, whose curl is azimuthal: every mass integrates over
    the rings (``2 pi r dr dz``). On the axis (``x_lower`` at ``r = 0``) the
    natural condition holds; an electric condition there is refused.

    Attributes:
        edges: The `CompositeEdges`.
        faces: The `CompositeFaces`.
        free: Edge numbers of the unknowns: neither hanging nor on an electric face.
        fixed: Whether an edge lies on an electric face.
        matrix: The operator on the unknowns.
        solver: ``"lu"`` or ``"ams"``, as chosen.
        iterations: The AMS iterations of the last solve (0 with the LU).
    """

    # Assembly ------------------------------------------------------------------#
    def _cells(self, value: Coefficient) -> np.ndarray:
        """A coefficient on the leaf cells, ``(m,)``."""
        nodes = self.nodes
        count = nodes.cell_patch.size
        if callable(value):
            value = value(*nodes.cell_centers.T)
        array = np.asarray(value)
        if array.ndim and array.shape != (count,):
            raise ValueError(f"expected a coefficient on the {count} leaf cells")
        return np.broadcast_to(array, (count,)).copy()

    def _fixed_edges(self) -> np.ndarray:
        """Whether every edge lies on an electric face of the box."""
        edges, nodes = self.edges, self.nodes
        fixed = np.zeros(edges.num_edges, dtype=bool)
        for face, (axis, side) in faces_of(nodes.ndim).items():
            if nodes._periodic[axis] or self.conditions[face] != "electric":
                continue
            position = 0 if side == 0 else nodes._cells[axis]
            fixed |= (edges.direction != axis) & (edges.lattice[:, axis] == position)
        return fixed

    @sp.profile("patchwork.curl_curl_setup", tags=PROFILE_TAGS)
    def __init__(
        self,
        hierarchy: AMRHierarchy,
        *,
        reluctivity: Coefficient = 1.0,
        beta: Coefficient = 0.0,
        faces: Mapping[str, str] | None = None,
        mass: str = "lumped",
        gauge: float = 0.0,
        solver: str = "lu",
        edges: CompositeEdges | None = None,
        rtol: float = 1.0e-10,
        options: Mapping[str, Any] | None = None,
        face_mass: Operator | None = None,
        edge_mass: Operator | None = None,
        fixed: np.ndarray | None = None,
        metric: str = "cartesian",
    ) -> None:
        """Assemble the operator and set up its solver."""
        if hierarchy.ndim not in (2, 3):
            raise ValueError("the curl-curl operator is 2D or 3D")
        if mass not in ("lumped", "consistent"):
            raise ValueError(f"mass must be 'lumped' or 'consistent', got {mass!r}")
        if solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")
        known = faces_of(hierarchy.ndim)
        unknown = set(faces or ()) - set(known)
        if unknown:
            raise ValueError(f"unknown faces {sorted(unknown)}; expected {list(known)}")
        for face, condition in (faces or {}).items():
            if condition not in CONDITIONS:
                raise ValueError(
                    f"{face}: the condition must be one of {CONDITIONS}, got {condition!r}"
                )
            if hierarchy.periodic[known[face][0]]:
                raise ValueError(f"{face} is on a periodic axis: it takes no condition")
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
        axis = metric == "cylindrical" and hierarchy.on_axis
        if metric == "cylindrical":
            if hierarchy.ndim != 2 or not hierarchy.cylindrical:
                raise ValueError(
                    "metric='cylindrical' needs a 2D r-z hierarchy "
                    "(AMRHierarchy(geometry='cylindrical'))"
                )
            if axis and (faces or {}).get("x_lower") == "electric":
                raise ValueError(
                    "x_lower is the axis of the cylindrical domain: it takes no "
                    "electric condition"
                )
        self.metric = metric
        self.conditions = {
            face: (faces or {}).get(
                face, "magnetic" if axis and face == "x_lower" else "electric"
            )
            for face in known
        }
        self.edges = (
            CompositeEdges(CompositeNodes(hierarchy)) if edges is None else edges
        )
        self.nodes = self.edges.nodes
        if self.nodes.face_pieces("inner")[0].size:
            raise NotImplementedError(
                "the curl-curl operator needs a domain that fills its box"
            )
        self.faces = CompositeFaces(self.edges)
        lumped = mass == "lumped"
        self.mass = mass
        nu = self._cells(reluctivity)
        beta_cells = self._cells(beta)
        if np.iscomplexobj(nu) or np.any(np.real(nu) <= 0):
            raise ValueError("the reluctivity must be real and positive")
        edges, nodes = self.edges, self.nodes
        curl = self.faces.curl if nodes.ndim == 3 else self.faces.cell_curl()
        if face_mass is not None:
            curl_mass = _square(face_mass, int(np.shape(curl)[0]), "face_mass")
        elif nodes.ndim == 3:
            curl_mass = self.faces.mass(lumped, weight=nu)
        else:
            # the out-of-plane field is constant on a cell: nu |K|_metric / |K|^2
            if hierarchy.mapped:
                from patchwork.spaces.mapped import cell_volumes as mapped_volumes

                mapping = hierarchy.map
                assert mapping is not None
                area = mapped_volumes(mapping, nodes.logical_lower, nodes.logical_span)
                ring = 1.0
            else:
                area = np.prod(nodes.cell_size, axis=1)
                radius = metric_radius(nodes, metric)
                ring = 1.0 if radius is None else 2 * np.pi * nodes.cell_centers[:, 0]
            curl_mass = sparse.diags(nu * ring / area)
        self.curl = curl
        operator = curl.T @ curl_mass @ curl
        self._edge_mass = edges.mass(lumped, metric=metric)
        extra = (
            None
            if edge_mass is None
            else _square(edge_mass, edges.num_edges, "edge_mass")
        )
        self._beta_zero = not np.any(beta_cells) and (extra is None or not extra.nnz)
        if np.any(beta_cells):
            uniform = bool(np.all(beta_cells == beta_cells[0]))
            if uniform:
                # a constant beta scales the edge mass already assembled above
                if beta_cells[0] == 1.0:
                    operator = operator + self._edge_mass
                else:
                    operator = operator + beta_cells[0] * self._edge_mass
            else:
                operator = operator + edges.mass(
                    lumped, weight=beta_cells, metric=metric
                )
        if extra is not None:
            operator = operator + extra
        if gauge:
            if hierarchy.mapped:
                from patchwork.spaces.mapped import cell_volumes as mapped_volumes

                mapping = hierarchy.map
                assert mapping is not None
                volumes = mapped_volumes(
                    mapping, nodes.logical_lower, nodes.logical_span
                )
                size = volumes ** (1.0 / nodes.ndim)
            else:
                size = np.prod(nodes.cell_size, axis=1) ** (1.0 / nodes.ndim)
            operator = operator + edges.mass(
                lumped, weight=gauge * nu / size**2, metric=metric
            )
        reduction = edges.reduction
        self.fixed = self._fixed_edges()
        if fixed is not None:
            fixed = np.asarray(fixed, dtype=bool)
            if fixed.shape != (edges.num_edges,):
                raise ValueError(f"fixed must be a mask of the {edges.num_edges} edges")
            self.fixed = self.fixed | fixed
        free = np.nonzero(~self.fixed & ~edges.hanging)[0]
        # the unknowns by owner: every rank's rows are the free edges it owns
        owner = edges.edge_ranks[free]
        self.free = free[np.argsort(owner, kind="stable")]
        bounds = np.searchsorted(
            np.sort(owner), np.arange(hierarchy.comm.Get_size() + 1)
        )
        rank = hierarchy.comm.Get_rank()
        self._rows = (int(bounds[rank]), int(bounds[rank + 1]))
        self._comm = hierarchy.comm
        full = sparse.csr_matrix(reduction.T @ operator @ reduction)
        self.matrix = full[self.free][:, self.free].tocsr()
        real = not (np.iscomplexobj(self.matrix) and np.any(self.matrix.data.imag))
        if solver == "auto":
            solver = "ams" if real and has_ams() else "lu"
        if solver == "ams":
            if not real:
                raise ValueError("AMS takes real coefficients; use solver='lu'")
            if not has_ams():
                raise ValueError("solver='ams' needs petsc4py built with hypre")
        elif self._beta_zero and not gauge:
            raise ValueError(
                "without beta the curl-curl operator is singular: give a gauge > 0 "
                "or use solver='ams'"
            )
        self.solver = solver
        self.iterations = 0
        if solver == "lu":
            self._lu = scipy.sparse.linalg.splu(sparse.csc_matrix(self.matrix))
        else:
            # the interior nodes: their gradients are the null space of the curl term
            interior = np.ones(nodes.num_nodes, dtype=bool)
            interior[nodes.hanging] = False
            for face, (axis, _) in faces_of(nodes.ndim).items():
                if not nodes._periodic[axis] and self.conditions[face] == "electric":
                    interior[nodes.face_nodes(face)] = False
            gradient = sparse.csr_matrix(edges.gradient @ nodes.reduction)
            discrete = gradient[self.free][:, np.flatnonzero(interior)]
            constants = [
                (gradient @ nodes.coordinates[:, axis])[self.free]
                for axis in range(nodes.ndim)
            ]
            self._ams = AmsSolver(
                self.matrix,
                discrete,
                constants,
                hierarchy.comm,
                singular=self._beta_zero and not gauge,
                rtol=rtol,
                options=options,
                rows=self._rows,
            )

    # Solving -------------------------------------------------------------------#
    def load(self, current: np.ndarray) -> np.ndarray:
        """The load ``M1 j`` of a current with edge values ``j`` (line integrals of ``J``)."""
        return self._edge_mass @ np.asarray(current)

    @sp.profile("patchwork.curl_curl_solve", tags=PROFILE_TAGS)
    def solve(self, load: np.ndarray) -> np.ndarray:
        """The potential on all edges for a load ``(n1,)``; hanging edges filled.

        ``load`` is the current integrated against the edge functions,
        ``integral of J . w_e``: what `CompositeEdges.deposit` and
        `CompositeEdges.deposit_paths` give for markers, or `load` of edge
        values of ``J``.
        """
        load = np.asarray(load)
        edges = self.edges
        if load.shape != (edges.num_edges,):
            raise ValueError(f"expected a load on the {edges.num_edges} edges")
        right_hand_side = (edges.reduction.T @ load)[self.free]
        if self.solver == "lu":
            values = self._lu.solve(right_hand_side.astype(self._lu.U.dtype))
        else:
            values = self._ams.solve(right_hand_side)
            self.iterations = self._ams.iterations
        potential = np.zeros(edges.num_edges, dtype=values.dtype)
        potential[self.free] = values
        return edges.reduction @ potential

    @sp.profile("patchwork.curl_curl_solve_owned", tags=PROFILE_TAGS)
    def solve_owned(self, load: np.ndarray) -> np.ndarray:
        """The potential on this rank's owned edges for its load on them. Collective.

        ``load`` holds ``T1^T`` of the load on this rank's
        `CompositeEdges.owned` edges, summed over the ranks: what
        ``edges.edge_sum(support).to_owned(...)`` gives for every rank's
        deposit on its cells. Returns the potential on the same edges (zero on
        the electric ones); `CompositeEdges.fetch` gives it at any edges,
        hanging ones filled. With AMS no rank holds the whole vector; the LU
        gathers the right-hand side and solves it on every rank.
        """
        edges = self.edges
        owned = edges.owned
        load = np.asarray(load)
        if load.shape != (owned.size,):
            raise ValueError(
                f"expected the load on the {owned.size} owned edges, got {load.shape}"
            )
        lo, hi = self._rows
        mine = self.free[lo:hi]
        place = np.searchsorted(owned, mine)
        local = load[place]
        if self.solver == "lu":
            pieces = self._comm.allgather(local)
            right_hand_side = np.concatenate(pieces)
            values = self._lu.solve(right_hand_side.astype(self._lu.U.dtype))[lo:hi]
        else:
            values = self._ams.solve_local(local)
            self.iterations = self._ams.iterations
        result = np.zeros(owned.size, dtype=values.dtype)
        result[place] = values
        return result

    def flux(self, potential: np.ndarray) -> np.ndarray:
        """The curl of an edge field: fluxes through the faces (3D) or per leaf cell (2D)."""
        result = self.curl @ potential
        if self.nodes.ndim == 3:
            result = self.faces.reduction @ result
        return result
