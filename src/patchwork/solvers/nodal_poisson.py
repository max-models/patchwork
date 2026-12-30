r"""Node-centered composite Poisson solve on a static patch hierarchy.

The unknowns are those of `patchwork.spaces.nodes.CompositeNodes`.

The unknowns sit on the cell corners of the composite mesh: the cells of every
patch that no finer patch covers (the *leaf cells*). Nodes that patches share
are one unknown. A node of a fine cell in the middle of a coarser cell's edge is
*hanging*: its value is the linear interpolant of that edge's ends, so the
potential is continuous across coarse-fine interfaces.

The operator is the five-point Laplacian wherever the mesh is uniform. It is
assembled cell by cell: every edge of a leaf cell couples its two ends with
half the conductance of the finite-difference stencil (the other half comes
from the cell on the other side), and a quarter of the cell's area goes to each
corner. A node on a domain face therefore gets a half control volume and no
flux through the face, the natural (Neumann) condition. Hanging nodes are
eliminated by the interpolation, which keeps the operator conservative and, in
the absence of embedded boundaries, symmetric.

In 1D the same assembly gives the three-point Laplacian (the linear finite
elements), with half of each cell's length at each end. A coarse–fine
interface is then a node of both levels: no node hangs, and the coupling
across it is the exact flux between the two cells.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import cunumpy as xp
import numpy as np
import scipy.sparse as sparse
import scope_profiler as sp
from methodcard import ConvergenceProblem, Rule, method

from patchwork._profiling import PROFILE_TAGS
from patchwork.solvers.backends import (
    AutoBackend,
    Backend,
    DeviceOperators,
    FFTSolver,
    LinearSystem,
    backend_of,
)
from patchwork.solvers.multigrid import MultigridBackend
from patchwork.solvers.reuse import (
    SystemChange,
    coefficient_shape_key,
    copy_solver,
    hierarchy_layout,
    require_layout,
    require_scalars,
)
from patchwork.solvers.stencil_multigrid import StencilMultigrid, why_assembled
from patchwork.spaces.boundaries import (
    INNER,
    Dirichlet,
    EmbeddedDirichlet,
    EmbeddedFloating,
    EmbeddedNeumann,
    Neumann,
    _evaluate,
    _surface_crossing,
    _surface_normals,
    faces_of,
)
from patchwork.spaces.distributed_nodes import DistributedNodes
from patchwork.spaces.ghosts import ghost_extension
from patchwork.spaces.leaves import span_along
from patchwork.spaces.mapped import (
    centered_stiffness_blocks as mapped_centered_stiffness_blocks,
)
from patchwork.spaces.mapped import stiffness_blocks as mapped_stiffness_blocks
from patchwork.spaces.mass import (
    BlockScatter,
    centered_stiffness_blocks,
    edge_corners,
    edge_mass_blocks,
    index_type,
    scatter_blocks,
    smallest_eigenvalue,
    stiffness_blocks,
)
from patchwork.spaces.moves import (
    NodeChange,
    PatchMove,
    any_corner,
    columns_of,
    inverse,
    renumbering,
    rows_with,
    spliced,
    transposed_rows,
)
from patchwork.spaces.nodes import CompositeNodes
from patchwork.spaces.owned import raised_on_all

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import AMRHierarchy
    from patchwork.spaces.edges import CompositeEdges

#: The mass matrices `NodalPoisson` assembles with: the finite-difference
#: (lumped) or the finite-element (consistent) one, or the latter with the
#: anisotropic part of a coefficient acting on the gradient at the cell centre (centered).
MASSES = ("lumped", "consistent", "centered")

#: The metrics of `NodalPoisson`: the plane, or the rings of an r–z hierarchy.
METRICS = ("cartesian", "cylindrical")

#: What `NodalPoisson` assembles only when asked for with the matrix-free multigrid.
_MATRICES = (
    "stiffness",
    "matrix",
    "system",
    "_integral_load",
    "_stiffness_lift",
    "_lift",
    "_wall",
)


def _collective_error(comm: Any, error: str | None) -> None:
    """Raise ``error`` on every rank when any rank reported one; collective."""
    if comm is not None and comm.Get_size() > 1:
        errors = comm.allgather(error)
        error = next((item for item in errors if item is not None), None)
    if error is not None:
        raise ValueError(error)


def _pinned_nodes(nodes: CompositeNodes, pinned: Any) -> np.ndarray:
    """``pinned`` as int64 node numbers of nodes that do not hang; raises otherwise."""
    pinned = np.asarray(pinned)
    if pinned.size == 0:
        return np.zeros(0, dtype=np.int64)
    if not np.issubdtype(pinned.dtype, np.integer):
        raise TypeError(f"pinned must be integer node numbers, got {pinned.dtype}")
    pinned = pinned.astype(np.int64).reshape(-1)
    bad = (pinned < 0) | (pinned >= nodes.num_nodes)
    if bad.any():
        raise IndexError(
            f"pinned node {int(pinned[bad][0])} is not one of the "
            f"{nodes.num_nodes} nodes"
        )
    if nodes.hanging[pinned].any():
        raise ValueError(
            f"pinned node {int(pinned[nodes.hanging[pinned]][0])} hangs: it is "
            "interpolated, not an unknown"
        )
    return np.unique(pinned)


def _on_own_part(
    hierarchy: AMRHierarchy,
    *,
    backend: Any,
    nodes: Any = None,
    mass: str = "lumped",
    metric: str = "cartesian",
    coefficient: Any = None,
    edge_coefficient: Any = None,
    reaction: Any = None,
    **_: Any,
) -> bool:
    """Whether a `NodalPoisson` with these arguments numbers only this rank's part of the mesh."""
    return bool(
        nodes is None
        and hierarchy.comm.Get_size() > 1
        and backend_of(backend).distributed
        and not hierarchy.mapped
        and not hierarchy.graded
        and mass == "lumped"
        and metric == "cartesian"
        # an array is given in the numbering of the whole mesh
        and np.ndim(coefficient if coefficient is not None else 0.0) == 0
        and edge_coefficient is None
        and np.ndim(reaction if reaction is not None else 0.0) == 0
    )


def _pinned_nodes_distributed(nodes: Any, pinned: Any) -> np.ndarray:
    """``pinned`` of all ranks as int64 global node numbers of non-hanging nodes. Collective."""
    comm = nodes.hierarchy.comm
    with raised_on_all(comm, "take its pinned nodes"):
        pinned = np.asarray(pinned)
        if pinned.size and not np.issubdtype(pinned.dtype, np.integer):
            raise TypeError(f"pinned must be integer node numbers, got {pinned.dtype}")
        pinned = pinned.astype(np.int64).reshape(-1)
        bad = (pinned < 0) | (pinned >= nodes.total_nodes)
        if bad.any():
            raise IndexError(
                f"pinned node {int(pinned[bad][0])} is not one of the "
                f"{nodes.total_nodes} nodes"
            )
    pinned = np.unique(np.concatenate(comm.allgather(pinned)))
    owned_hanging = nodes.local_hanging[nodes._owned_local].astype(bool)
    hanging = nodes.query_owned_field(pinned, owned_hanging)
    if hanging.any():
        raise ValueError(
            f"pinned node {int(pinned[hanging][0])} hangs: it is "
            "interpolated, not an unknown"
        )
    return pinned


def _summed(
    rows: Sequence[np.ndarray] | np.ndarray,
    columns: Sequence[np.ndarray] | np.ndarray,
    entries: Sequence[np.ndarray] | np.ndarray,
    n: int,
    index: type,
) -> sparse.csr_matrix:
    """The ``(n, n)`` matrix of the triplets (arrays or lists of arrays), duplicates summed."""
    rows, columns, entries = (
        np.concatenate(part) if isinstance(part, (list, tuple)) else part
        for part in (rows, columns, entries)
    )
    return sparse.csr_matrix(
        (entries, (np.asarray(rows, dtype=index), np.asarray(columns, dtype=index))),
        shape=(n, n),
    )


def _expanded(matrix: sparse.csr_matrix, used: np.ndarray, n: int) -> sparse.csr_matrix:
    """The ``(n, n)`` matrix whose rows and columns ``used`` are those of ``matrix``."""
    index = matrix.indices.dtype
    indptr = np.zeros(n + 1, dtype=index)
    indptr[used + 1] = np.diff(matrix.indptr)
    np.cumsum(indptr, out=indptr)
    return sparse.csr_matrix(
        (matrix.data, used.astype(index)[matrix.indices], indptr), shape=(n, n)
    )


def _rows_of(matrix: sparse.csr_matrix, keep: np.ndarray) -> sparse.csr_matrix:
    """``matrix`` with the rows where ``keep`` is false emptied (their entries removed)."""
    counts = np.diff(matrix.indptr)
    kept = np.repeat(keep, counts)
    indptr = np.zeros_like(matrix.indptr)
    np.cumsum(np.where(keep, counts, 0), out=indptr[1:])
    return sparse.csr_matrix(
        (matrix.data[kept], matrix.indices[kept], indptr), shape=matrix.shape
    )


def _diagonal(solver: NodalPoisson, lattice: tuple[int, ...]) -> float:
    """The diagonal entry of the operator at the node of a finest-lattice point."""
    node = int(np.argmin(np.abs(solver.nodes.lattice - lattice).sum(axis=1)))
    row = int(np.flatnonzero(solver.free == node)[0])
    return float(solver.matrix[row, row])


def _five_point(hx: float, hy: float) -> float:
    """The diagonal of the operator at the centre of four cells ``hx`` by ``hy``."""
    from patchwork.mesh.hierarchy import AMRHierarchy

    mesh = AMRHierarchy(base_shape=(4, 4), bounds=((0.0, 4.0 * hx), (0.0, 4.0 * hy)))
    return _diagonal(NodalPoisson(mesh), (2, 2))


def _cut_arm(theta: float) -> float:
    """The diagonal of a regular node whose right arm a wall cuts at ``theta h``."""
    from patchwork.mesh.hierarchy import AMRHierarchy

    wall = 0.5 + theta / 8.0
    body = EmbeddedDirichlet(
        lambda points: points[0] > wall,
        1.0,
        fraction=lambda start, end: (wall - start[0]) / (end[0] - start[0]),
    )
    solver = NodalPoisson(AMRHierarchy(base_shape=(8, 8)), embedded=(body,))
    return _diagonal(solver, (4, 4))


def _nodal_rules() -> dict:
    """The SymPy rules of `NodalPoisson` (for the tests)."""
    import sympy

    hx, hy, theta = sympy.symbols("hx hy theta", positive=True)
    return {
        "stencil": Rule(
            2 * hy / hx + 2 * hx / hy,
            implementation=_five_point,
            ranges={"hx": (0.05, 1.0), "hy": (0.05, 1.0)},
        ),
        "shortley_weller": Rule(
            2 + 2 / theta, implementation=_cut_arm, ranges={"theta": (0.05, 0.95)}
        ),
    }


def _nodal_problem() -> ConvergenceProblem:
    """A manufactured solution on two nested patches, in the volume-weighted L2 norm."""
    from patchwork.mesh.hierarchy import AMRHierarchy

    def error(spacing: float) -> float:
        n = round(1.0 / spacing)
        mesh = AMRHierarchy(base_shape=(n, n))
        mesh.add_patch(level=1, box=((n // 2, 3 * n // 2),) * 2)
        mesh.add_patch(level=2, box=((3 * n // 2, 5 * n // 2),) * 2)
        solver = NodalPoisson(mesh)
        x, y = solver.nodes.coordinates.T
        exact = np.sin(np.pi * x) * np.sin(np.pi * y)
        difference = solver.solve(2.0 * np.pi**2 * exact) - exact
        return float(np.sqrt(np.sum(difference**2 * solver.nodes.volumes)))

    return ConvergenceProblem(error, steps=[1 / 16, 1 / 32, 1 / 64])


def _node_box(
    nodes: CompositeNodes, unknowns: np.ndarray
) -> tuple[tuple[int, ...], tuple[slice, ...]] | None:
    """``(node shape, box)`` if the nodes are numbered in C order on their lattice and the unknowns are a box of it.

    Then the unknowns of a potential over all nodes are
    ``potential.reshape(node shape)[box]``, in their order: `NodalPoisson.solve_reduced`
    fills them by a strided copy (a uniform grid with Dirichlet faces: 2.5x faster than
    the scatter by node numbers at 1025^2).
    """
    lattice = np.asarray(nodes.lattice)
    if not unknowns.size or lattice.size == 0:
        return None
    node_shape = tuple(int(values.max()) + 1 for values in lattice.T)
    if int(np.prod(node_shape)) != lattice.shape[0]:
        return None
    if not np.array_equal(
        np.ravel_multi_index(lattice.T, node_shape), np.arange(lattice.shape[0])
    ):
        return None
    corners = lattice[unknowns]
    lower, upper = corners.min(axis=0), corners.max(axis=0) + 1
    box = tuple(slice(int(a), int(b)) for a, b in zip(lower, upper, strict=True))
    if int(np.prod(upper - lower)) != unknowns.size:
        return None
    numbers = np.arange(lattice.shape[0]).reshape(node_shape)[box]
    if not np.array_equal(numbers.reshape(-1), unknowns):
        return None
    return node_shape, box


@method(
    equations={
        "problem": r"-\nabla^2 \phi = f \ \text{in } \Omega, \qquad \phi = \phi_D \ \text{or} \ \partial_n \phi = g \ \text{on faces}, \qquad \phi = U_k \ \text{in bodies } B_k",
        "stencil": r"A_{pp} \mathrel{+}= g,\ A_{qq} \mathrel{+}= g,\ A_{pq} = A_{qp} \mathrel{-}= g \quad \text{per leaf-cell edge } pq \text{ along } a, \qquad g = \frac{h_\perp}{2 h_a} \ \text{(2D)}, \ \frac{1}{h} \ \text{(1D)}",
        "uniform": r"A_{pp} = \frac{2h_y}{h_x} + \frac{2h_x}{h_y}, \qquad A_{p,x\pm} = -\frac{h_y}{h_x}, \qquad A_{p,y\pm} = -\frac{h_x}{h_y}",
        "reduced": r"(T^\top A T)_{FF}\,\phi_F = T^\top V f - (T^\top A T)_{FD}\,\phi_D + T^\top b_N + W U, \qquad V = \mathrm{diag}(V_p)",
        "charge": r"T^\top V f \to T^\top q \quad (\texttt{solve(charge=q)})",
        "consistent": r"A = T^\top G^\top M_1 G\, T, \qquad V \to M_0 \quad \text{(consistent mass: the Q1 elements; lumped } M_1 \text{ and } V \text{: the stencil above)}",
        "centered": r"A = T^\top \Big(\sum_K |K|\, D_K^\top (\mathsf{K} - k_\perp \mathsf{I})\, D_K + k_\perp G^\top M_1^\mathrm{consistent} G\Big)\, T \quad \text{(centered: } D_K u \text{ the gradient at the centre of cell } K\text{, } k_\perp = \lambda_{\min}(\mathsf{K})\text{)}",
        "neumann": r"b_{N,p} \mathrel{+}= \tfrac12 |e|\, g \quad \text{for each end } p \text{ of a boundary edge } e",
        "cut_edge": r"A_{pp} \mathrel{+}= \frac{g}{\theta}, \qquad b_p \mathrel{+}= \frac{g}{\theta}\, U_k, \qquad \theta = \max(\theta_\mathrm{found}, \theta_\mathrm{min})",
        "ghost": r"\phi_g = 2U_k - \phi_h(2\mathbf{s} - \mathbf{x}_g) \ \text{(Dirichlet: every node } g \text{ in body } k \text{ that shares a cell with one outside, } \mathbf{s} \text{ the nearest surface point)}, \qquad \phi_g = p(\mathbf{x}_g) \ \text{(Neumann: } p \text{ a cubic least-squares fit to the exterior nodes with } \nabla p(\mathbf{s})\cdot\mathbf{n} = g_k\text{)}",
        "surface_penalty": r"A \mathrel{+}= E^\top \sum_e w_e\, m_e m_e^\top E, \qquad m_e\cdot\phi = (1-\theta)\,\phi_p + \theta\,\phi_g, \qquad w_e = \sum_{K \ni e} \frac{5\, |K|\,(\mathbf{n}\cdot\mathsf{K}\mathbf{n} - k_\perp)}{2^{d-1} h_n^2} \ \text{(centered, a tensor: every edge } e = pg \text{ through a surface; } b \text{ with } w_e U_k \text{)}",
        "neumann_body": r"\partial_a\phi(\mathbf{s}) \approx g_k\,\mathbf{n}\cdot\mathbf{e}_a: \quad A_{pp} = V_p\frac{2}{a_o(a_o + 2d)}, \ A_{p,o} = -A_{pp}, \ b_p \mathrel{+}= V_p\frac{2\,g_k\,\mathbf{n}\cdot\mathbf{e}_a}{a_o + 2d} \text{ (the quadratic through } \phi_o, \phi_p, \partial_a\phi(\mathbf{s})\text{)}",
        "shortley_weller": r"A_{pp} = h_x h_y \sum_\mathrm{axes} \Big(\frac{2}{a_-(a_- + a_+)} + \frac{2}{a_+(a_- + a_+)}\Big), \qquad A_{p,\pm} = -\,h_x h_y\,\frac{2}{a_\pm(a_- + a_+)}",
        "cylindrical": r"g = 2\pi\,\bar r\,\frac{h_\perp}{2 h_a}, \quad \bar r = \tfrac12(r_e + r_K), \qquad V_p = \sum_{K \ni p} 2\pi\,\tfrac12(r_p + r_K)\,\frac{|K|}{4}, \qquad A_{p,r\pm} = -V_p\Big(\frac{2}{a_\pm(a_- + a_+)} \pm \frac{1}{r_p (a_- + a_+)}\Big)",
        "reaction": r"(A + T^\top \mathrm{diag}(V c)\, T)\,\phi = \ldots",
    },
    order=2,
    assumptions=(
        r"unlisted faces are grounded; no permittivity: for a charge pass $\rho / \varepsilon_0$",
        "lumped and consistent mass share one assembly from the edge mass blocks (`patchwork.spaces.mass`); the consistent one takes no bodies and keeps the lumped Neumann load",
        r"Cartesian control volumes and conductances by default, also on an $(r, z)$ hierarchy; `metric='cylindrical'` weights each conductance by $2\pi$ times the mean radius of its half cell and each control volume by $2\pi$ times that of its quarter cells (the finite volumes of $-\frac1r\partial_r(r\partial_r\phi) - \partial_z^2\phi$, lumped), with the $\frac{1}{r}\,\partial_r\phi$ term in the Shortley-Weller rows",
        r"a reaction $c\,\phi$ (`set_reaction`) adds the lumped $V_p\, c_p$ to the diagonal, e.g. a Newton Jacobian",
        r"the Shortley-Weller rows at regular cut nodes (four equal cells, not hanging), the diagonal-only cut elsewhere; they make the matrix unsymmetric",
        r"$\theta$ by 48 bisections of `inside`, or the body's `fraction`; $\theta_\mathrm{min}$ = `min_fraction` ($10^{-3}$)",
        r"a Neumann body (`EmbeddedNeumann`): the derivative along a cut edge is $g\,\mathbf{n}\cdot\mathbf{e}_a$, without the gradient along the surface; the surface normal from the chords between surface points found by bisection; at nodes that are not regular the cut edge carries the flux $c\,h\,g\,\mathbf{n}\cdot\mathbf{e}_a$",
        r"the order is in the volume-weighted $L_2$ norm; in the maximum norm about 1.86 on nested patches (an $O(1)$ truncation error on the interface nodes)",
    ),
    references=(
        "[Shortley and Weller, J. Appl. Phys. 9, 334 (1938)](https://doi.org/10.1063/1.1710426)",
        "[Gibou, Fedkiw, Cheng and Kang, J. Comput. Phys. 176, 205 (2002)](https://doi.org/10.1006/jcph.2001.6977): the diagonal-only cut edge",
    ),
    components=(
        CompositeNodes,
        "patchwork.spaces.mass.edge_mass_blocks",
        "patchwork.spaces.mass.centered_stiffness_blocks",
        "patchwork.spaces.nodes.CompositeNodes.mass",
    ),
    symbolic=_nodal_rules,
    problem=_nodal_problem,
)
class NodalPoisson:
    r"""Solve $-\nabla^2\phi = f$ on the nodes of a patch hierarchy.

    The operator is assembled and its backend set up once (factorized, by
    default); `solve` then costs two triangular solves. ``faces`` maps
    ``"x_lower"``, ``"x_upper"``, ``"y_lower"``, ``"y_upper"`` (only the
    first two in 1D) to a `Dirichlet` or `Neumann` condition; a
    face that is not listed is a grounded Dirichlet face, and the faces of a
    periodic axis take none. On a domain that does not fill its rectangle
    (``AMRHierarchy(base_boxes=...)``) these are the parts of its boundary on
    the rectangle's faces, and ``"inner"`` is the rest: the edges inside the
    rectangle. ``embedded`` are bodies at fixed potentials
    (`EmbeddedDirichlet`) or with a prescribed normal derivative
    (`EmbeddedNeumann`); where they overlap the last one listed wins. On a mapped
    hierarchy and with ``mass="centered"`` their nodes next to the surface get values
    extrapolated through it (`patchwork.spaces.ghosts`) in place of the cut edges,
    mirroring the image outside at a Dirichlet potential or fitting the exterior nodes
    with the prescribed normal derivative for Neumann: second order also with a tensor,
    whose rows get a penalty for the misfit at Dirichlet surfaces.

    ``backend`` solves the assembled operator (`patchwork.solvers.backends`): a
    `Backend` or its name. ``"lu"`` (the default)
    assembles the whole operator on every rank and factorizes it there
    (SuperLU; LAPACK's tridiagonal LU on a line). ``"petsc"`` (needs
    petsc4py; ``PetscBackend(rtol=..., options=...)`` for its tolerance and
    PETSc options) solves it with a PETSc Krylov method and an algebraic
    multigrid preconditioner (see `PetscSystem`). ``"fft"`` solves a uniform mesh without bodies
    with fast transforms, also when nothing fixes the potential (every axis
    periodic or Neumann: the solution of zero mean); ``"multigrid"`` is the geometric
    multigrid on every rank, without a matrix for the lumped scheme on a Cartesian mesh
    with one coefficient and no bodies (`patchwork.solvers.stencil_multigrid`; `matrix` and
    `stiffness` are then assembled when first read); ``"distributed-multigrid"``
    is the geometric multigrid with its rows split over the ranks (Chebyshev
    in single precision with an FMG starting guess by default, or
    ``smoother="gauss-seidel"``/``initial_guess="zero"`` through
    `DistributedMultigridBackend`). ``"auto"`` takes the tridiagonal LU on a
    line, the FFT where it applies, the LU on a refined mesh up to
    `AUTO_LU_UNKNOWNS` unknowns, else ``"distributed-multigrid"``; on several
    ranks it takes the distributed path (mapped patches keep the whole numbering
    on every rank; PETSc only where geometric multigrid cannot solve, and when
    it or pyamg is missing `AutoBackend.resolve` falls back with its `reason`;
    CuPy arrays with ``"auto"`` solve on the host with a warning).
    All give the potential on all nodes on every rank.

    With a distributed backend (``"petsc"``, ``"distributed-multigrid"``, ``"auto"``) on
    several ranks a rank numbers and assembles only the nodes and leaf cells of its
    patches and their halos (`patchwork.spaces.distributed_nodes.DistributedNodes`): it
    owns a block of nodes, numbered from a prefix sum over the ranks, and builds the rows
    of the unknowns among them from the cells around them. The nodes are then not in
    the order of `CompositeNodes`, and the methods of `nodes` that gather are collective.
    ``nodes=CompositeNodes(hierarchy)`` keeps the whole numbering on every rank; so do
    graded, mapped and r-z meshes, the consistent mass, an edge coefficient, and a
    coefficient or reaction given to the constructor as an array.

    ``mass`` chooses the scheme: ``"lumped"`` (the default) is the finite
    differences above, the five-point stencil with the control volumes;
    ``"consistent"`` is the Q1 finite elements, the operator ``T^T G^T M1 G T``
    of the consistent edge mass (`CompositeEdges.mass`) and the load
    ``T^T M0`` of the consistent node mass (`CompositeNodes.mass`). Both are
    assembled from the same per-cell blocks (`patchwork.spaces.mass`). The
    consistent scheme is exact for bilinear potentials, also across
    coarse–fine interfaces, takes no embedded bodies (its load would take
    the source inside them), and is solved by LU or PETSc (``"auto"`` takes the
    LU): the FFT diagonalizes only the five-point stencil. ``"centered"`` is
    for strongly anisotropic coefficients, such as heat conduction or diffusion
    along a magnetic field: the coefficient acts on the gradient at the centre of
    each cell (`patchwork.spaces.mass.centered_stiffness_blocks`), so almost
    nothing of $k_\parallel$ leaks across the field, where the error of the other
    two grows with $k_\parallel / k_\perp$. It has the control volumes and the load of
    the lumped scheme and, for an isotropic coefficient, the operator of the consistent one. On
    mapped patches it is the one that takes a tensor. It takes no edge
    coefficient or cylindrical metric. The algebraic multigrid behind PETSc and AMG does not
    converge at high ratios: on a mesh of 128 x 128 cells PETSc reaches about 1e4 and AMG less
    than 1e2. LU solves it up to a ratio of 1e9 (round-off adds to the leak from about 1e12), and
    ``"auto"`` takes it for a strong anisotropy, on several ranks in 2D through PETSc with
    an LU of the whole matrix on every rank (``pc_type="redundant"``); a large 3D mesh at a high ratio
    is too big for the LU and too hard for PETSc.

    Attributes:
        nodes: The `CompositeNodes` of the hierarchy.
        free: Node numbers of the unknowns: neither hanging nor fixed.
        fixed: Whether a node has a prescribed value (a face or a body).
        rows: Node numbers of the unknowns whose rows this rank holds: all of
            `free`, or those it owns with a distributed backend (in the
            order of the distributed system: by rank, then by node number).
        matrix: This rank's rows of the operator, over the columns of the
            unknowns (in `free` order, or in the distributed order).
        backend: The `Backend`.
        mass: ``"lumped"``, ``"consistent"`` or ``"centered"``.
        system: The `LinearSystem` it solves.
        solver: What the backend set up (an LU factorization, a
            `PetscSystem`, an `FFTSolver`),
            ``None`` without unknowns.
    """

    # Assembly ------------------------------------------------------------------#
    def _classify_bodies(self) -> None:
        """Which nodes are inside a body, and which one (the last listed)."""
        nodes = self.nodes
        if not self._embedded:
            self._owner = None
            self._neumann_body = np.array([False])
            return
        self._owner = np.full(nodes.num_nodes, -1, dtype=np.int32)
        points = nodes.coordinates.T
        for number, body in enumerate(self._embedded):
            self._owner[np.asarray(body.inside(points), dtype=bool)] = number
        #: Whether each body prescribes a normal derivative (`EmbeddedNeumann`).
        self._neumann_body = np.array(
            [isinstance(body, EmbeddedNeumann) for body in self._embedded] + [False]
        )

    @property
    def _extrapolates(self) -> bool:
        """Whether the bodies enter through ghost values (`ghosts`), not through cut edges."""
        mapped = self.nodes.hierarchy.mapped
        return bool(self._embedded) and (mapped or self.mass == "centered")

    def _check_bodies(
        self, bodies: Sequence[EmbeddedDirichlet | EmbeddedNeumann]
    ) -> None:
        """Refuse bodies that the scheme does not take."""
        if self.mass == "consistent" and bodies:
            raise ValueError(
                "the embedded bodies take mass='lumped' or 'centered': the consistent "
                "load would take the source inside them"
            )

    def _extend(self) -> None:
        """The node values the cells see, from the unknowns and from the bodies' potentials."""
        nodes = cast(CompositeNodes, self.nodes)
        # without bodies the interpolation of the hanging nodes (`CompositeNodes.reduction`)
        self._extension, self._extension_walls = None, None
        self._cut_edges = None
        if not self._extrapolates:
            return
        assert self._owner is not None
        self._extension, self._extension_walls, self._cut_edges = ghost_extension(
            nodes,
            self._owner,
            cast("tuple[EmbeddedDirichlet | EmbeddedNeumann, ...]", self._embedded),
        )

    def _add_penalty(
        self, reduced: sparse.csr_matrix, wall: sparse.csr_matrix, mine: np.ndarray
    ) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
        """The rows ``mine`` and their wall couplings with the penalty of the surfaces (`CutEdges`).

        For the centered scheme with an anisotropic coefficient; else as they are.
        """
        cut = self._cut_edges
        if cut is None or self.mass != "centered" or self._tensor is None:
            return reduced, wall
        weight = cut.penalty(self.nodes, self._tensor)
        neumann = np.array(
            [isinstance(body, EmbeddedNeumann) for body in self._embedded],
            dtype=bool,
        )
        if neumann.any():
            # the penalty is the misfit of a Dirichlet value at the surface
            weight = np.where(neumann[cut.body], 0.0, weight)
        if not weight.any():
            return reduced, wall
        # the interpolant at the crossings less the potential there, from the node values
        misfit = sparse.csr_matrix(cut.values @ self._extension)
        potential = sparse.csr_matrix(
            (np.ones(cut.body.size), (np.arange(cut.body.size), cut.body)),
            shape=(cut.body.size, len(self._embedded)),
        )
        tested = transposed_rows(misfit, mine) @ sparse.diags(weight)
        rest = potential - cut.values @ self._extension_walls
        return (
            sparse.csr_matrix(reduced + tested @ misfit),
            sparse.csr_matrix(wall + tested @ rest),
        )

    def _fractions(self, outside: np.ndarray, inside: np.ndarray) -> np.ndarray:
        """Fraction of each edge from an outside node at which a surface crosses it."""
        nodes = self.nodes
        hierarchy = nodes.hierarchy
        result = np.ones(outside.size)
        if not self._embedded:
            return result
        assert self._owner is not None
        for number, body in enumerate(self._embedded):
            mine = self._owner[inside] == number
            if not mine.any():
                continue
            start = nodes.coordinates[outside[mine]].T
            step = nodes.coordinates[inside[mine]].T - start
            for axis, (lower, upper) in enumerate(hierarchy.bounds):
                if hierarchy.periodic[axis]:
                    # the edge through the periodic face, not the long way round
                    period = upper - lower
                    step[axis] -= period * np.round(step[axis] / period)
            if body.fraction is not None:
                fraction = np.asarray(body.fraction(start, start + step), dtype=float)
            else:
                fraction = _surface_crossing(
                    body.inside, start, step, self.nodes.hierarchy.wrapped
                )
            result[mine] = np.maximum(fraction, self._min_fraction)
        return result

    def _neumann_cosines(
        self, outside: np.ndarray, inside: np.ndarray, fraction: np.ndarray
    ) -> np.ndarray:
        """The cosine between each cut edge and the normal of a Neumann body's surface.

        The edge runs from the node ``outside`` to the node ``inside``; the normal
        points out of the body at the crossing. NaN on the edges into other bodies.
        """
        nodes = self.nodes
        hierarchy = nodes.hierarchy
        result = np.full(outside.size, np.nan)
        if not self._embedded:
            return result
        assert self._owner is not None
        for number, body in enumerate(self._embedded):
            if not isinstance(body, EmbeddedNeumann):
                continue
            mine = self._owner[inside] == number
            if not mine.any():
                continue
            start = nodes.coordinates[outside[mine]].T
            step = nodes.coordinates[inside[mine]].T - start
            for axis, (lower, upper) in enumerate(hierarchy.bounds):
                if hierarchy.periodic[axis]:
                    period = upper - lower
                    step[axis] -= period * np.round(step[axis] / period)
            length = np.linalg.norm(step, axis=0)
            surface = hierarchy.wrapped(start + fraction[mine] * step)
            if body.normal is not None:
                normal = np.asarray(body.normal(surface), dtype=float).reshape(
                    surface.shape
                )
                normal = normal / np.linalg.norm(normal, axis=0)
            else:
                normal = _surface_normals(
                    body.inside, surface, 0.25 * length, hierarchy.wrapped
                )
            result[mine] = np.sum(normal * step, axis=0) / length
        return result

    def _shortley_weller(
        self,
        outside: np.ndarray,
        inside: np.ndarray,
        distance: np.ndarray,
        cosine: np.ndarray,
    ) -> tuple[np.ndarray, tuple, tuple] | None:
        """The Shortley-Weller rows of the regular nodes next to a body.

        A node is regular if four cells of one size meet at it (two in 1D). Its row is then
        the finite-difference Laplacian with unequal arms, times its control
        volume: second-order accurate up to the surface, as on a uniform grid.
        An arm that ends on a Neumann body gives the derivative along the axis
        there, ``gradient`` times its ``cosine`` with the normal: the row is that
        of the quadratic through the node, the other arm's value and this
        derivative (second order where the gradient is normal to the surface).
        Returns those nodes and the ``(rows, columns, entries)`` of their rows
        of the operator and of the surface couplings, which replace the rows of
        the cell-by-cell assembly; ``None`` if there are none.
        """
        nodes = self.nodes
        n = nodes.num_nodes
        ndim = nodes.ndim
        corners = 2**ndim
        if not outside.size:
            return None
        assert self._owner is not None
        flat = nodes.cell_corners.reshape(-1)
        count = np.bincount(flat, minlength=n)
        spans = np.repeat(nodes.cell_span, corners, axis=0)
        smallest = np.full((n, *spans.shape[1:]), np.iinfo(np.int64).max)
        largest = np.zeros(smallest.shape, dtype=np.int64)
        np.minimum.at(smallest, flat, spans)
        np.maximum.at(largest, flat, spans)
        alike = smallest == largest
        if alike.ndim > 1:  # one span per axis
            alike = alike.all(axis=1)
        regular = (count == corners) & alike & ~nodes.hanging
        if self.metric == "cylindrical":
            regular &= nodes.coordinates[:, 0] > 0.0
        cut_nodes = np.unique(outside[regular[outside]])
        if not cut_nodes.size:
            return None

        span = smallest[cut_nodes]
        # arm lengths (physical: they differ on a graded axis) and what each arm
        # ends at: [axis][side] over the cut nodes
        arm = np.stack(
            [
                np.stack(
                    [
                        nodes.arm_lengths(cut_nodes, axis, -span_along(span, axis)),
                        nodes.arm_lengths(cut_nodes, axis, span_along(span, axis)),
                    ]
                )
                for axis in range(ndim)
            ]
        )
        # the control volume: half of each arm, before the surfaces shorten them
        volume = np.prod(0.5 * (arm[:, 0] + arm[:, 1]), axis=0)
        body = np.full((ndim, 2, cut_nodes.size), -1, dtype=np.int64)
        arm_cosine = np.zeros((ndim, 2, cut_nodes.size))
        neighbour = np.empty((ndim, 2, cut_nodes.size), dtype=np.int64)
        for axis in range(ndim):
            for side, sign in enumerate((-1, 1)):
                step = np.zeros((cut_nodes.size, ndim), dtype=np.int64)
                step[:, axis] = sign * span_along(span, axis)
                there = nodes.lattice[cut_nodes] + step
                neighbour[axis, side] = nodes._lookup(*there.T)
        # the cut edges from a regular node: the arm they shorten
        position = np.minimum(np.searchsorted(cut_nodes, outside), cut_nodes.size - 1)
        mine = cut_nodes[position] == outside
        position, in_node = position[mine], inside[mine]
        match = (neighbour[:, :, position] == in_node).reshape(2 * ndim, -1)
        if not match.any(axis=0).all():  # pragma: no cover
            raise RuntimeError("a cut edge of a regular node is not one of its arms")
        which = match.argmax(axis=0)
        arm[which // 2, which % 2, position] = distance[mine]
        assert self._owner is not None
        body[which // 2, which % 2, position] = self._owner[in_node]
        arm_cosine[which // 2, which % 2, position] = np.nan_to_num(cosine[mine])
        neumann_arm = (body >= 0) & self._neumann_body[body]

        rows, columns, entries = [], [], []
        wall_rows, wall_columns, wall_entries = [], [], []
        radius = None
        if self.metric == "cylindrical":
            # the ring's volume, and the 1/r d/dr term on the radial arms
            radius = nodes.coordinates[cut_nodes, 0]
            volume = 2.0 * np.pi * radius * volume
        diagonal = np.zeros(cut_nodes.size)
        for axis in range(ndim):
            lower, upper = arm[axis]
            # 1/r d/dr on the radial axis of a ring
            kappa = (
                1.0 / radius
                if radius is not None and axis == 0
                else np.zeros(cut_nodes.size)
            )
            # the row is w_l (phi - phi_l) + w_u (phi - phi_u) - f_l g_l - f_u g_u:
            # -(q'' + kappa q') of the quadratic q through the node and its two
            # arms' values, or a value and a Neumann surface's derivative along
            # the axis (g cos), or both derivatives
            total = lower + upper
            w = [
                volume * (2.0 / (lower * total) - kappa / total),
                volume * (2.0 / (upper * total) + kappa / total),
            ]
            f = [np.zeros(cut_nodes.size), np.zeros(cut_nodes.size)]
            on_lower, on_upper = neumann_arm[axis]
            only = on_upper & ~on_lower
            if only.any():
                k = kappa[only]
                d, other, v = upper[only], lower[only], volume[only]
                w[0][only] = v * 2.0 * (1.0 - k * d) / (other * (other + 2.0 * d))
                w[1][only] = 0.0
                f[1][only] = v * (2.0 * (1.0 - k * d) / (other + 2.0 * d) + k)
            only = on_lower & ~on_upper
            if only.any():
                k = kappa[only]
                d, other, v = lower[only], upper[only], volume[only]
                w[1][only] = v * 2.0 * (1.0 + k * d) / (other * (other + 2.0 * d))
                w[0][only] = 0.0
                f[0][only] = v * (2.0 * (1.0 + k * d) / (other + 2.0 * d) - k)
            both = on_lower & on_upper
            if both.any():
                k = kappa[both]
                d, v = lower[both], volume[both]
                w[0][both] = w[1][both] = 0.0
                f[1][both] = v * (1.0 + k * d) / total[both]
                f[0][both] = v * ((1.0 + k * d) / total[both] - k)
            diagonal += w[0] + w[1]
            for side in range(2):
                to_node = body[axis, side] < 0
                rows.append(cut_nodes[to_node])
                columns.append(neighbour[axis, side][to_node])
                entries.append(-w[side][to_node])
                wall_rows.append(cut_nodes[~to_node])
                wall_columns.append(body[axis, side][~to_node])
                wall_entries.append(
                    np.where(
                        neumann_arm[axis, side],
                        f[side] * arm_cosine[axis, side],
                        w[side],
                    )[~to_node]
                )
        rows.append(cut_nodes)
        columns.append(cut_nodes)
        entries.append(diagonal)
        return (
            cut_nodes,
            tuple(np.concatenate(part) for part in (rows, columns, entries)),
            tuple(
                np.concatenate(part) for part in (wall_rows, wall_columns, wall_entries)
            ),
        )

    @staticmethod
    def _consistent_couplings(
        corners: np.ndarray, size: np.ndarray, n: int
    ) -> sparse.csr_matrix:
        """The off-diagonal entries of the consistent edge mass in ``G^T M1 G``, ``(n, n)``.

        Two parallel edges ``(a0, a1)`` and ``(b0, b1)`` of a cell with mass
        entry ``m`` add ``m (u_a1 - u_a0)(u_b1 - u_b0)`` to the energy (from
        each of the two orderings): ``+m`` at ``(a1, b1)`` and ``(a0, b0)``,
        ``-m`` at ``(a1, b0)`` and ``(a0, b1)``. Summed one edge of a cell at a
        time, so the cells' copies of all couplings never exist at once.
        """
        ndim = size.shape[1]
        index = index_type(n)
        result = sparse.csr_matrix((n, n))
        for axis in range(ndim):
            blocks = edge_mass_blocks(size, axis, lumped=False)
            pairs = edge_corners(ndim, axis)
            for i, (a0, a1) in enumerate(pairs):
                rows, columns, entries = [], [], []
                for j, (b0, b1) in enumerate(pairs):
                    if i == j:
                        continue
                    coupling = blocks[:, i, j]
                    for row, column, sign in (
                        (a1, b1, 1.0),
                        (a0, b0, 1.0),
                        (a1, b0, -1.0),
                        (a0, b1, -1.0),
                    ):
                        rows.append(corners[:, row].astype(index))
                        columns.append(corners[:, column].astype(index))
                        entries.append(sign * coupling)
                if rows:  # none in 1D: one edge per cell
                    result = result + _summed(rows, columns, entries, n, index)
        return result

    def _weighted_operator(
        self, cells: np.ndarray | None
    ) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
        """The operator with a coefficient, cell by cell; no bodies.

        `stiffness_blocks`, or `centered_stiffness_blocks` with the centered scheme.
        """
        nodes = self.nodes
        n = nodes.num_nodes
        pick = slice(None) if cells is None else cells
        corners = nodes.cell_corners[pick]
        edge_scale = None if self._edge_scale is None else self._edge_scale[pick]
        if self.metric == "cylindrical":
            # the rings' weight of each edge, 2 pi times the mean radius of its half
            # cell: on the (lumped) diagonal of the edge mass, as in `_operator`
            radius = nodes.coordinates[corners, 0]
            ends = np.array(
                [pair for axis in range(nodes.ndim) for pair in edge_corners(2, axis)]
            )
            edge_radius = 0.5 * (radius[:, ends[:, 0]] + radius[:, ends[:, 1]])
            ring = np.sqrt(np.pi * (edge_radius + nodes.cell_centers[pick, 0, None]))
            edge_scale = ring if edge_scale is None else edge_scale * ring
        tensor = None if self._tensor is None else self._tensor[pick]
        if self.mass == "centered":
            assert tensor is not None
            blocks = centered_stiffness_blocks(nodes.cell_size[pick], tensor)
        else:
            blocks = stiffness_blocks(
                nodes.cell_size[pick], self.mass == "lumped", tensor, edge_scale
            )
        # the pattern stays while the mesh does (`_assemble` forgets it)
        if self._weighted_scatter is None:
            self._weighted_scatter = BlockScatter(corners, corners, (n, n))
        return self._weighted_scatter(blocks), sparse.csr_matrix((n, 1))

    def _mapped_operator(
        self, cells: np.ndarray | None
    ) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
        """The operator of a mapped patch, cell by cell (`mapped.stiffness_blocks`).

        The nodal stiffness ``G^T M1 G`` with the mapped edge mass: the metric
        enters every cell's block. The per-edge coefficient is not supported on
        a map yet.
        """
        nodes = cast(CompositeNodes, self.nodes)
        if self._edge_scale is not None:
            raise NotImplementedError(
                "a mapped hierarchy takes no per-edge coefficient"
            )
        pick = slice(None) if cells is None else cells
        cells_of_map = (
            nodes.hierarchy.map,
            nodes.logical_lower[pick],
            nodes.logical_span[pick],
        )
        if self.mass == "centered" and self._tensor is not None:
            blocks = mapped_centered_stiffness_blocks(
                *cells_of_map,  # type: ignore[arg-type]
                self._tensor[pick],
            )
        else:
            blocks = mapped_stiffness_blocks(
                *cells_of_map,  # type: ignore[arg-type]
                self.mass == "lumped",
            )
            if self._tensor is not None:
                tensor = self._tensor[pick]
                anisotropic = tensor - tensor[:, :1, :1] * np.eye(nodes.ndim)
                # relative to the tensor: a permittivity in SI units is of order 1e-11
                largest = np.abs(tensor).max(axis=(1, 2), keepdims=True)
                if (np.abs(anisotropic) > 1.0e-12 * largest).any():
                    raise NotImplementedError(
                        "a mapped hierarchy takes an anisotropic coefficient with "
                        f"mass='centered' only, not with mass={self.mass!r}"
                    )
                blocks = blocks * tensor[:, 0, 0][:, None, None]
        operator = scatter_blocks(
            blocks,
            nodes.cell_corners[pick],
            nodes.cell_corners[pick],
            (nodes.num_nodes, nodes.num_nodes),
        )
        return operator, sparse.csr_matrix((nodes.num_nodes, 1))

    def _operator(
        self, cells: np.ndarray | None
    ) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
        """The operator on all nodes and the surface couplings, from some leaf cells.

        The rows of nodes all of whose cells are among ``cells`` (all cells if
        ``None``) are complete; the others are not, and are left out by the caller.
        """
        nodes = cast(CompositeNodes, self.nodes)
        if nodes.mapped:
            return self._mapped_operator(cells)
        n = nodes.num_nodes
        if self._tensor is not None or self._edge_scale is not None:
            return self._weighted_operator(cells)
        cut = self._owner is not None and not self._extrapolates
        solid = self._owner >= 0 if cut and self._owner is not None else None

        # Every leaf cell's edges (four in 2D, twelve in 3D, itself in 1D), each
        # with its share of the stencil's conductance: the diagonal of the edge
        # mass block (half in 2D, the whole in 1D, lumped). A consistent mass also
        # couples the parallel edges of a cell (`_consistent_couplings`). The
        # shares of an edge's cells (up to four in 3D) are summed into
        # `couplings` one axis at a time, so the cells' copies of all edges never
        # exist at once.
        ndim = nodes.ndim
        corners = nodes.cell_corners if cells is None else nodes.cell_corners[cells]
        used = None
        if cells is not None and solid is None:
            # some cells: their corners numbered by themselves, so that the
            # assembly costs what they do and not the mesh
            mask = np.zeros(n, dtype=bool)
            mask[corners] = True
            used = np.flatnonzero(mask)
            place = np.empty(n, dtype=corners.dtype)
            place[used] = np.arange(used.size)
            corners, n = place[corners], used.size
        # the centered scheme without a coefficient is the consistent one
        lumped = self.mass == "lumped"
        # the physical cell sizes only where the assembly needs them: a uniform
        # lumped operator sums the per-axis lengths without a (cells, ndim) array
        pick = slice(None) if cells is None else cells
        size = None if lumped else nodes.cell_size[pick]
        index = index_type(n)
        centre_radius = None
        if self.metric == "cylindrical":
            centre_radius = nodes.cell_centers[pick, 0]
        couplings = sparse.csr_matrix((n, n))
        # the edges that enter a body, from outside (a) and from inside (b): the
        # node outside sees the surface, at the body's potential, instead of the
        # node inside
        cut_a: list[tuple[np.ndarray, ...]] = []
        cut_b: list[tuple[np.ndarray, ...]] = []
        for axis in range(ndim):
            # the diagonal of every cell's edge mass block (`edge_mass_blocks`)
            factor = edge_mass_blocks(np.ones((1, ndim)), axis, lumped)[0]
            length = nodes._cell_lengths(pick, axis)
            if lumped:
                scale = np.ones(length.size)
                for other in range(ndim):
                    if other != axis:
                        scale *= nodes._cell_lengths(pick, other)
                scale /= length
            else:
                assert size is not None
                scale = (
                    np.prod(
                        [size[:, other] for other in range(ndim) if other != axis],
                        axis=0,
                    )
                    / length
                )
            rows, columns, entries = [], [], []
            for k, (start, end) in enumerate(edge_corners(ndim, axis)):
                first, second = corners[:, start], corners[:, end]
                conductance = scale * factor[k, k]
                if centre_radius is not None:
                    # 2 pi times the mean radius of the half cell next to the edge
                    radius = nodes.coordinates[slice(None) if used is None else used, 0]
                    edge_radius = 0.5 * (radius[first] + radius[second])
                    conductance = conductance * np.pi * (edge_radius + centre_radius)
                # A periodic axis one cell wide joins a node to itself: no coupling.
                keep = first != second
                if solid is None:
                    plain = keep
                else:
                    solid_first, solid_second = solid[first], solid[second]
                    into = keep & ~solid_first & solid_second
                    out_of = keep & solid_first & ~solid_second
                    cut_a.append(
                        (first[into], second[into], conductance[into], length[into])
                    )
                    cut_b.append(
                        (
                            second[out_of],
                            first[out_of],
                            conductance[out_of],
                            length[out_of],
                        )
                    )
                    plain = keep & ~(into | out_of)
                rows.append(first[plain].astype(index))
                columns.append(second[plain].astype(index))
                entries.append(conductance[plain])
            couplings = couplings + _summed(rows, columns, entries, n, index)
            del rows, columns, entries
        if solid is None:
            outside = inside = np.zeros(0, dtype=np.int64)
            cut_conductance = cut_length = np.zeros(0)
        else:
            outside, inside, cut_conductance, cut_length = (
                np.concatenate([part[i] for part in (*cut_a, *cut_b)]) for i in range(4)
            )
        fraction = self._fractions(outside, inside)
        cosine = self._neumann_cosines(outside, inside, fraction)
        ghost = ~np.isnan(cosine)

        # the diagonal summed per node, the couplings once per edge half; an edge
        # into a Neumann body carries the prescribed flux instead: with the
        # ghost value phi + theta h g cos at the surface its coupling cancels
        diagonal = (
            np.asarray(couplings.sum(axis=1)).ravel()
            + np.asarray(couplings.sum(axis=0)).ravel()
            + np.bincount(
                outside,
                weights=np.where(ghost, 0.0, cut_conductance / fraction),
                minlength=n,
            )
        )
        on = np.flatnonzero(diagonal).astype(index)
        operator = sparse.csr_matrix(
            sparse.csr_matrix((diagonal[on], (on, on)), shape=(n, n))
            - couplings
            - couplings.T
        )
        del couplings
        # the surface values' share of the right-hand side, per body
        wall_rows = outside
        wall_columns = (
            self._owner[inside]
            if self._owner is not None
            else np.zeros(0, dtype=np.int64)
        )
        wall_entries = np.where(
            ghost,
            cut_conductance * cut_length * np.nan_to_num(cosine),
            cut_conductance / fraction,
        )

        stencils = self._shortley_weller(outside, inside, fraction * cut_length, cosine)
        if stencils is not None:
            # the rows of the regular nodes next to a body are theirs
            cut_nodes, replace, replace_wall = stencils
            assembled = np.ones(n, dtype=bool)
            assembled[cut_nodes] = False
            keep_wall = assembled[wall_rows]
            rows, columns, entries = replace
            operator = _rows_of(operator, assembled) + _summed(
                rows, columns, entries, n, index
            )
            wall_rows, wall_columns, wall_entries = (
                np.concatenate((part[keep_wall], new))
                for part, new in zip(
                    (wall_rows, wall_columns, wall_entries), replace_wall, strict=True
                )
            )
        num_bodies = len(self._embedded)
        wall = sparse.csr_matrix(
            (wall_entries, (wall_rows, wall_columns)), shape=(n, max(num_bodies, 1))
        )
        if not lumped:
            assert size is not None
            operator = operator + self._consistent_couplings(corners, size, n)
        if used is not None:
            n = nodes.num_nodes
            operator = _expanded(sparse.csr_matrix(operator), used, n)
            wall = sparse.csr_matrix((n, max(num_bodies, 1)))  # no body
        return operator, wall

    def _reaction_rows(self, change: SystemChange) -> np.ndarray:
        """The rows of `matrix` that changed: those of ``change``, or of a new reaction."""
        assert self._moved is not None
        old = self._moved[0]
        if self._reaction is None and old._reaction is None:
            return change.rows
        if self._reaction is None or old._reaction is None:
            return np.ones_like(change.rows)
        nodes = cast(CompositeNodes, self.nodes)
        before = np.full(nodes.num_nodes, np.nan)
        kept = np.flatnonzero(change.nodes.to_new >= 0)
        before[change.nodes.to_new[kept]] = (old.volumes * old._reaction)[kept]
        differs = before != self.volumes * self._reaction
        reached = np.zeros(nodes.num_nodes, dtype=bool)
        reached[columns_of(nodes.reduction, differs)] = True
        return change.rows | reached[self._unknowns]

    def _set_up(self, change: SystemChange | None) -> Any:
        """The backend's solver of `system`, from the old one after a move where it can be."""
        if change is not None and self._moved is not None:
            old = self._moved[0]
            from_old = getattr(self.backend, "setup_moved", None)
            if callable(from_old) and old.solver is not None:
                solver = from_old(self.system, old.solver, old.system, change)
                if solver is not None:
                    return solver
        return self.backend.setup(self.system)

    def _anisotropy(self) -> float:
        """The largest ratio of the eigenvalues of a cell's tensor (`LinearSystem.anisotropy`).

        The largest eigenvalue from the trace: exact in 2D and for one large eigenvalue.
        """
        if self.mass != "centered" or self._tensor is None or not self._tensor.size:
            return 1.0
        smallest = smallest_eigenvalue(self._tensor)
        trace = np.trace(self._tensor, axis1=1, axis2=2)
        others = (self._tensor.shape[1] - 1) * smallest
        return float(((trace - others) / smallest).max())

    def _uniform_coefficient(self) -> float | None:
        """The coefficient if it is one number everywhere, else ``None`` (`LinearSystem.coefficient`)."""
        value = 1.0
        if self._tensor is not None and self._tensor.size:
            first = float(self._tensor.flat[0])
            if (self._tensor != first * np.eye(self._tensor.shape[1])).any():
                return None
            value *= first
        if self._edge_scale is not None and self._edge_scale.size:
            root = float(self._edge_scale.flat[0])
            if root == 0.0 or (self._edge_scale != root).any():
                return None
            value *= root**2
        return value

    def _react_matrix_free(self) -> None:
        """Give the coefficient and the reaction to the matrix-free multigrid, or set it up."""
        for name in ("matrix", "_lift", "system"):  # of the operator before
            self.__dict__.pop(name, None)
        if not self.free.size:
            self.solver = None
        elif isinstance(self.solver, StencilMultigrid):
            self.solver.take(self)
            self.solver_updates += 1
        else:
            backend = self.backend
            if isinstance(backend, AutoBackend):
                backend.reason = "matrix-free multigrid (stencils) on one rank"
                options = MultigridBackend().options
            else:
                options = cast(MultigridBackend, backend).options
            self.solver = StencilMultigrid(self, options)
            self.solver_setups += 1

    def _splice_reaction(self, change: SystemChange) -> None:
        """Set `matrix` and the lift after a move: the old rows but for ``change.rows``."""
        assert self._moved is not None
        old = self._moved[0]
        rows = np.flatnonzero(change.rows)
        reaction = sparse.csr_matrix(
            self._integral_load[rows]
            @ sparse.diags(self.volumes * self._reaction)
            @ self.nodes.reduction
        )
        source = np.where(change.rows, -1, change.source)
        fixed = self._fixed_nodes
        self.matrix = spliced(
            old.matrix,
            sparse.csr_matrix(self.stiffness[rows] + reaction[:, self._unknowns]),
            source,
            change.unknowns,
        )
        self._lift = spliced(
            old._lift,
            sparse.csr_matrix(self._stiffness_lift[rows] + reaction[:, fixed]),
            source,
            renumbering(old._fixed_nodes, fixed, change.nodes.to_new),
        )

    def _take_reaction(self, change: SystemChange | None = None) -> None:
        """Set `matrix`, the lift and `system`: `stiffness` plus the reaction, if any.

        ``change`` has the rows of `matrix` that differ from those before a move.
        """
        fixed = self._fixed_nodes
        if self._reaction is None:
            # the same matrices: no copy
            self.matrix = self.stiffness
            self._lift = self._stiffness_lift
        elif change is not None and not change.rows.all():
            self._splice_reaction(change)
        else:
            reaction = sparse.csr_matrix(
                self._integral_load
                @ sparse.diags(self.volumes * self._reaction)
                @ self.nodes.reduction
            )
            self.matrix = sparse.csr_matrix(
                self.stiffness + reaction[:, self._unknowns]
            )
            self._lift = sparse.csr_matrix(self._stiffness_lift + reaction[:, fixed])
        self.system = LinearSystem(
            matrix=self.matrix,
            unknowns=self._unknowns,
            rows=self.rows,
            nodes=cast(CompositeNodes, self.nodes),
            faces=dict(self._faces),
            bodies=len(self._embedded),
            singular=not self._anchored
            and (self._reaction is None or not (self._reaction > 0.0).any()),
            symmetric=not self._embedded,
            comm=self.nodes.hierarchy.comm,
            mass=self.mass,
            reaction=self._reaction is not None,
            anisotropy=self._anisotropy(),
            coefficient=self._uniform_coefficient(),
        )

    def _react(self, change: SystemChange | None = None) -> None:
        """`matrix` and the lift: `stiffness` plus the reaction, if any; set up the backend.

        ``change`` relates the rows of `stiffness` to those of the solver this one follows.
        """
        if self._matrix_free:
            if why_assembled(self) is not None:  # a negative reaction
                self._reduce()
            else:
                self._react_matrix_free()
            return
        if change is not None:
            change = replace(change, rows=self._reaction_rows(change))
        self._take_reaction(change)
        reason = self.backend.unsupported(self.system)
        if reason is not None:
            raise ValueError(reason)
        if not self.free.size:
            self.solver = None
        elif self.solver is not None and callable(
            update := getattr(self.solver, "update", None)
        ):
            update(self.system)
            self.solver_updates += 1
        else:
            self.solver = self._set_up(change)
            self.solver_setups += 1

    def _splice_rows(self, pick: sparse.csr_matrix) -> SystemChange | None:
        """The reduced operator after a move: the old rows that stay, the others assembled.

        ``pick`` is ``T^T`` for the unknowns. A row of ``T^T A T`` is a sum over the leaf
        cells whose corners take a value from its unknown: it changes only if one of them
        came, went, has another coefficient, lies at the surface of a body, or has a corner
        whose row of ``T`` changed or that takes a value from a node whose condition did.
        Sets `stiffness`, the lift and the wall couplings; ``None`` (nothing set) if the
        old rows cannot serve.
        """
        assert self._moved is not None
        old, nodes_change = self._moved
        if self._extrapolates or old._extrapolates:
            return None  # a ghost may take its value from beyond the cells of a row
        nodes = cast(CompositeNodes, self.nodes)
        cells = np.zeros(nodes.cell_patch.size, dtype=bool)
        for new_values, old_values in (
            (self._tensor, old._tensor),
            (self._edge_scale, old._edge_scale),
        ):
            if (new_values is None) != (old_values is None):
                return None
            if new_values is None or old_values is None:
                continue
            stays = nodes_change.cells_new
            differs = new_values[stays] != old_values[nodes_change.cells_old]
            cells[stays] |= differs.reshape(stays.size, -1).any(axis=1)
        to_new = nodes_change.to_new
        kept = np.flatnonzero(to_new >= 0)
        moved = nodes_change.moved_rows.copy()
        moved[to_new[kept]] |= self.fixed[to_new[kept]] != old.fixed[kept]
        if self._owner is not None:
            # the shape of a body is the user's function, which may have changed since:
            # the nodes that went into or out of one (a hanging node is never in
            # ``fixed``), and the cells at the surfaces
            assert old._owner is not None
            moved[to_new[kept]] |= self._owner[to_new[kept]] != old._owner[kept]
            solid = self._owner >= 0
            corners = nodes.cell_corners
            cells |= any_corner(solid, corners) & any_corner(~solid, corners)
        # also the nodes that hang from one of these
        moved |= rows_with(nodes.reduction, moved)
        new_cells, old_cells = nodes_change.affected(nodes, moved, cells)
        reached = nodes_change.reached(nodes, new_cells, old_cells)

        unknowns = renumbering(old._unknowns, self._unknowns, to_new)
        before = inverse(unknowns, self._unknowns.size)
        rows = reached[self._unknowns] | (before < 0)
        source = np.where(rows, -1, before)
        # the leaf cells at every node that enters these rows
        picked = pick[np.flatnonzero(rows)]
        support = np.zeros(nodes.num_nodes, dtype=bool)
        support[picked.indices] = True
        around = np.flatnonzero(any_corner(support, nodes.cell_corners))
        self._weighted_scatter = None
        operator, wall = self._operator(around)
        self._weighted_scatter = None  # the pattern of these cells only
        reduced = sparse.csr_matrix(picked @ operator @ nodes.reduction)
        self.stiffness = spliced(
            old.stiffness, reduced[:, self._unknowns], source, unknowns
        )
        self._stiffness_lift = spliced(
            old._stiffness_lift,
            reduced[:, self._fixed_nodes],
            source,
            renumbering(old._fixed_nodes, self._fixed_nodes, to_new),
        )
        bodies = int(np.shape(old._wall)[1])
        self._wall = (
            spliced(old._wall, picked @ wall, source, np.arange(bodies))
            if self._embedded
            else sparse.csr_matrix((source.size, bodies))
        )
        self.assembled_rows = int(rows.sum())
        return SystemChange(unknowns, before, rows, nodes_change)

    def _rows_of_unknowns(self) -> tuple[np.ndarray, sparse.csr_matrix]:
        """Which nodes are this rank's unknowns, and the rows of the transposed interpolation."""
        mine = np.zeros(self.nodes.num_nodes, dtype=bool)
        mine[self.rows] = True
        return mine, transposed_rows(self.nodes.reduction, mine)

    def _assemble_rows(
        self, rows: tuple[np.ndarray, sparse.csr_matrix] | None = None
    ) -> None:
        """Set the rows ``T^T A T`` of the unknowns that this rank holds, and their walls."""
        if self._extension is None and not self._has_hanging and not self._embedded:
            # no hanging nodes or bodies: T is the identity, so the reduced rows
            # are this rank's rows of the operator themselves
            operator, _ = self._operator(self._cells)
            held = sparse.csr_matrix(operator[self.rows])
            self._wall = sparse.csr_matrix((self.rows.size, 1))
            self.stiffness = held[:, self._unknowns].tocsr()
            self._stiffness_lift = held[:, self._fixed_nodes].tocsr()
            return
        mine, pick = self._rows_of_unknowns() if rows is None else rows
        operator, wall = self._operator(self._cells)
        extension = self.nodes.reduction if self._extension is None else self._extension
        reduced = sparse.csr_matrix(pick @ operator @ extension)
        if self._extension_walls is not None:
            wall = -(operator @ self._extension_walls)
        del operator
        wall = sparse.csr_matrix(pick @ wall)
        reduced, wall = self._add_penalty(reduced, wall, mine)
        self._wall = wall
        self.stiffness = reduced[:, self._unknowns].tocsr()
        self._stiffness_lift = reduced[:, self._fixed_nodes].tocsr()

    def _reduce(self) -> None:
        """Reduce the assembled operator to this rank's rows; add the reaction, set up the backend.

        The operator on all nodes is dropped afterwards: a new reaction
        (`set_reaction`) is added to the reduced `stiffness` instead.
        """
        nodes = self.nodes
        # the matrix from a source on the nodes, made when asked for
        self._load = None
        self._reduction_rows = cast(CompositeNodes, nodes).hanging_rows
        was_matrix_free = self._matrix_free
        self._matrix_free = why_assembled(self) is None
        if self._matrix_free or was_matrix_free:
            for name in _MATRICES:  # of the operator before
                self.__dict__.pop(name, None)
        if self._matrix_free is not was_matrix_free:
            self.solver = None
        if self._matrix_free:
            self._react()
            return
        mine, pick = self._rows_of_unknowns()
        change = None
        if self._moved is not None and not self._moved[0]._matrix_free:
            change = self._splice_rows(pick)
        if change is None:
            self._assemble_rows((mine, pick))
            self.assembled_rows = int(self.rows.size)
        # a source already integrated over the control volumes (a deposited charge)
        self._integral_load = pick
        self._react(change)

    def _assemble_matrix(self) -> None:
        """This rank's rows of the operator and the right-hand-side maps; set up the backend.

        A solver that can take a new operator of the same structure
        (``update``, as the multigrid's) keeps what it built from the mesh.
        """
        self._reduce()

    def _assemble(self) -> None:
        """Build this rank's rows of the operator, the solver and the right-hand-side maps."""
        nodes = cast(CompositeNodes, self.nodes)
        n = nodes.num_nodes
        self._classify_bodies()
        self._extend()

        self.fixed = np.zeros(n, dtype=bool)
        for face, condition in self._faces.items():
            if isinstance(condition, Dirichlet):
                self.fixed[nodes.face_nodes(face)] = True
        self.fixed[self._pinned] = True
        if self._owner is None:
            # no body: a Neumann condition's nodes are unknowns like the rest;
            # a fixed node anywhere anchors the operator
            self._anchored = bool(self.fixed[~nodes.hanging].any())
        else:
            solid = self._owner >= 0
            # a Neumann body's nodes are no unknowns, but they fix no potential
            self._anchored = bool(
                (self.fixed | (solid & ~self._neumann_body[self._owner]))[
                    ~nodes.hanging
                ].any()
            )
            self.fixed |= solid
        self.fixed &= ~nodes.hanging
        self.free = np.nonzero(~self.fixed & ~nodes.hanging)[0]
        fixed = np.nonzero(self.fixed)[0]
        self._fixed_nodes = fixed

        if self.backend.distributed:
            # the unknowns by owner: every rank's rows are contiguous
            comm = nodes.hierarchy.comm
            owner = nodes.node_ranks[self.free]
            self._unknowns = self.free[np.argsort(owner, kind="stable")]
            self.rows = self.free[owner == comm.Get_rank()]
            # the rows of the reduced operator of these unknowns take the rows
            # of the nodes that hang from them too, which need every leaf cell
            # around those nodes
            support = np.zeros(n, dtype=bool)
            support[sparse.csc_matrix(nodes.reduction[:, self.rows]).indices] = True
            cells = np.nonzero(support[nodes.cell_corners].any(axis=1))[0]
        else:
            self._unknowns = self.free
            self.rows = self.free
            cells = None
        self._cells = cells
        self._weighted_scatter: BlockScatter | None = None
        self._has_hanging = bool(nodes.hanging.any())
        self._plain_data: np.ndarray | None = None
        unknowns = self._unknowns
        # contiguous unknowns (a box with fixed end planes): a slice, not a fancy index
        self._unknown_slice = (
            slice(int(unknowns[0]), int(unknowns[-1]) + 1)
            if unknowns.size
            and np.array_equal(
                unknowns, np.arange(unknowns[0], unknowns[0] + unknowns.size)
            )
            else None
        )
        self._unknown_box = (
            None if self._unknown_slice is not None else _node_box(nodes, unknowns)
        )
        self.solver = None
        self._assemble_matrix()

    # Boundary values ---------------------------------------------------------------#
    def _update_values(self) -> None:
        """Evaluate the prescribed values and their share of the right-hand side."""
        nodes = self.nodes
        n = nodes.num_nodes
        values = np.zeros(n)
        coordinates = nodes.coordinates.T
        flux = np.zeros(n)
        # x faces before y faces, lower before upper: the first one decides a corner
        decided = np.zeros(n, dtype=bool)
        for face, condition in self._faces.items():
            if isinstance(condition, Dirichlet):
                on_face = nodes.face_nodes(face)
                on_face = on_face[~decided[on_face]]
                values[on_face] = _evaluate(condition.value, *coordinates[:, on_face])
                decided[on_face] = True
            else:
                # the gradient at the middle of every boundary piece (an edge in
                # 2D, a face in 3D), shared equally by its corners; on rings each
                # takes the half next to it, as its control volume does
                corners, measure, midpoint = nodes.face_pieces(face)
                share = corners.shape[1]
                through = measure * _evaluate(condition.gradient, *midpoint.T) / share
                shares = np.repeat(through[:, None], share, axis=1)
                if self.metric == "cylindrical":
                    radius = nodes.coordinates[corners, 0] + midpoint[:, 0, None]
                    shares = shares * np.pi * radius
                np.add.at(flux, corners.reshape(-1), shares.reshape(-1))
        # a body's potential, and what its surface couplings multiply: the
        # potential, or a Neumann body's normal derivative
        terms = np.array(
            [
                body.gradient if isinstance(body, EmbeddedNeumann) else body.value
                for body in self._embedded
            ]
            or [0.0]
        )
        if self._owner is not None:
            potentials = np.array(
                [
                    0.0 if isinstance(body, EmbeddedNeumann) else body.value
                    for body in self._embedded
                ]
                or [0.0]
            )
            solid = self._owner >= 0
            values[solid] = potentials[self._owner[solid]]
        self._values = values
        # zeros that nothing writes to take no memory
        constant = self.integrated(flux) if flux.any() else np.zeros(self.rows.size)
        if not self._matrix_free:
            constant += self._wall @ terms
            constant -= self._lift @ values[self._fixed_nodes]
        elif values.any() and self.free.size:
            if self.solver is None:  # released by `close`
                self._react()
            levels = cast(StencilMultigrid, self.solver).levels_of_nodes
            constant -= levels.apply(values)[self._unknowns]
        self._constant = constant

    def _coefficients(
        self,
        coefficient: float | np.ndarray | None,
        edge_coefficient: np.ndarray | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """The tensor per leaf cell and the square roots of the edge coefficient per cell edge."""
        if coefficient is None and edge_coefficient is None:
            return None, None
        if self._embedded and not self._extrapolates:
            raise ValueError(
                "a coefficient takes no embedded bodies: their cut edges and "
                "Shortley-Weller rows are those of the Laplacian (mass='centered' "
                "takes both)"
            )
        nodes = cast(CompositeNodes, self.nodes)
        count, ndim = nodes.cell_lower.shape[0], nodes.ndim
        tensor = None
        if coefficient is not None:
            given = np.asarray(coefficient)
            if np.iscomplexobj(given):
                raise TypeError("the coefficient must be real, got a complex one")
            value = given.astype(float)
            if not np.isfinite(value).all():
                raise ValueError("the coefficient must be finite")
            if value.ndim == 0:
                value = np.full(count, float(value))
            if value.shape == (count,):
                tensor = value[:, None, None] * np.eye(ndim)
            elif value.shape == (count, ndim):
                tensor = value[:, :, None] * np.eye(ndim)
            elif value.shape == (count, ndim, ndim):
                transposed = np.swapaxes(value, 1, 2)
                # round-off of the input's type, relative to the largest entry of the cell
                single = given.dtype in (np.float16, np.float32)
                largest = np.abs(value).max(axis=(1, 2), keepdims=True)
                allowed = (1.0e-5 if single else 1.0e-12) * largest
                if (np.abs(value - transposed) > allowed).any():
                    raise ValueError("the coefficient tensor must be symmetric")
                tensor = 0.5 * (value + transposed)
                if self.metric == "cylindrical" and np.any(
                    tensor * (1.0 - np.eye(ndim))
                ):
                    raise ValueError(
                        "metric='cylindrical' takes no off-diagonal coefficient"
                    )
            else:
                raise ValueError(
                    f"expected a coefficient per leaf cell: a number, ({count},), "
                    f"({count}, {ndim}) or ({count}, {ndim}, {ndim}); got {value.shape}"
                )
            if not (smallest_eigenvalue(tensor) > 0.0).all():
                raise ValueError("the coefficient must be positive (definite)")
        scale = None
        if edge_coefficient is not None:
            if self.mass == "centered":
                raise ValueError(
                    "mass='centered' takes a coefficient per cell, not per edge"
                )
            value = np.asarray(edge_coefficient, dtype=float)
            if ndim == 1:  # the edges are the cells
                cell_edges = np.arange(count)[:, None]
                num_edges = count
            else:
                if self._edges is None:
                    from patchwork.spaces.edges import CompositeEdges

                    self._edges = CompositeEdges(nodes)
                elif self._edges.nodes is not nodes:
                    raise ValueError("edges must be the CompositeEdges of these nodes")
                cell_edges = self._edges.cell_edges
                num_edges = self._edges.num_edges
            if value.shape != (num_edges,):
                raise ValueError(
                    f"expected a coefficient on the {num_edges} edges, got {value.shape}"
                )
            if (value < 0.0).any():
                raise ValueError("the edge coefficient must not be negative")
            scale = np.sqrt(value)[cell_edges]
        return tensor, scale

    def _control_volumes(self) -> np.ndarray:
        """The control volume of every node: Cartesian, or the rings' with the cylindrical metric."""
        if self._distributed_local:
            local_nodes = cast(DistributedNodes, self.nodes)
            return local_nodes.gather_owned_field(
                local_nodes.local_volumes[local_nodes._owned_local]
            )
        nodes = cast(CompositeNodes, self.nodes)
        if self.metric != "cylindrical":
            return nodes.volumes
        corners = 2**nodes.ndim
        quarter = np.prod(nodes.cell_size, axis=1) / corners
        # 2 pi times the mean radius of the part of the cell at each corner
        radius = 0.5 * (
            nodes.coordinates[nodes.cell_corners, 0] + nodes.cell_centers[:, 0, None]
        )
        return np.bincount(
            nodes.cell_corners.reshape(-1),
            weights=(2.0 * np.pi * radius * quarter[:, None]).reshape(-1),
            minlength=nodes.num_nodes,
        )

    def _on_all_ranks(self, what: str) -> AbstractContextManager[None]:
        """`raised_on_all` where the ranks set up one solver together."""
        comm = self.nodes.hierarchy.comm
        together = self.backend.distributed and comm.Get_size() > 1
        return raised_on_all(comm, what) if together else nullcontext()

    def _reaction_of(self, reaction: np.ndarray | float | None) -> np.ndarray | None:
        """The reaction coefficient on all nodes, or None."""
        if reaction is None:
            return None
        value = np.asarray(reaction, dtype=float)
        if value.ndim == 0:
            value = np.full(self.nodes.num_nodes, float(value))
        if value.shape != (self.nodes.num_nodes,):
            raise ValueError(
                f"expected a reaction on the {self.nodes.num_nodes} nodes, got {value.shape}"
            )
        return value.copy()

    # Distributed local-node assembly -------------------------------------------#
    def _classify_bodies_local(self) -> None:
        """Which local nodes are inside a body, and which one (the last listed)."""
        nodes = cast(DistributedNodes, self.nodes)
        self._owner = np.full(nodes.local_count, -1, dtype=np.int64)
        points = nodes.local_coordinates.T
        for number, body in enumerate(self._embedded):
            self._owner[np.asarray(body.inside(points), dtype=bool)] = number
        self._neumann_body = np.array(
            [isinstance(body, EmbeddedNeumann) for body in self._embedded] + [False]
        )

    def _fractions_local(self, outside: np.ndarray, inside: np.ndarray) -> np.ndarray:
        """Fraction of each local edge from an outside node at which a surface crosses."""
        nodes = cast(DistributedNodes, self.nodes)
        hierarchy = nodes.hierarchy
        result = np.ones(outside.size)
        assert self._owner is not None
        for number, body in enumerate(self._embedded):
            mine = self._owner[inside] == number
            if not mine.any():
                continue
            start = nodes.local_coordinates[outside[mine]].T
            step = nodes.local_coordinates[inside[mine]].T - start
            for axis, (lower, upper) in enumerate(hierarchy.bounds):
                if hierarchy.periodic[axis]:
                    period = upper - lower
                    step[axis] -= period * np.round(step[axis] / period)
            if body.fraction is not None:
                fraction = np.asarray(body.fraction(start, start + step), dtype=float)
            else:
                fraction = _surface_crossing(
                    body.inside, start, step, hierarchy.wrapped
                )
            result[mine] = np.maximum(fraction, self._min_fraction)
        return result

    def _neumann_cosines_local(
        self, outside: np.ndarray, inside: np.ndarray, fraction: np.ndarray
    ) -> np.ndarray:
        """Cosine between each local cut edge and a Neumann body's normal."""
        nodes = cast(DistributedNodes, self.nodes)
        hierarchy = nodes.hierarchy
        result = np.full(outside.size, np.nan)
        assert self._owner is not None
        for number, body in enumerate(self._embedded):
            if not isinstance(body, EmbeddedNeumann):
                continue
            mine = self._owner[inside] == number
            if not mine.any():
                continue
            start = nodes.local_coordinates[outside[mine]].T
            step = nodes.local_coordinates[inside[mine]].T - start
            for axis, (lower, upper) in enumerate(hierarchy.bounds):
                if hierarchy.periodic[axis]:
                    period = upper - lower
                    step[axis] -= period * np.round(step[axis] / period)
            length = np.linalg.norm(step, axis=0)
            surface = hierarchy.wrapped(start + fraction[mine] * step)
            if body.normal is not None:
                normal = np.asarray(body.normal(surface), dtype=float).reshape(
                    surface.shape
                )
                normal = normal / np.linalg.norm(normal, axis=0)
            else:
                normal = _surface_normals(
                    body.inside, surface, 0.25 * length, hierarchy.wrapped
                )
            result[mine] = np.sum(normal * step, axis=0) / length
        return result

    def _shortley_weller_local(
        self,
        outside: np.ndarray,
        inside: np.ndarray,
        distance: np.ndarray,
        cosine: np.ndarray,
    ) -> tuple[np.ndarray, tuple, tuple] | None:
        """The Shortley-Weller rows of the regular local nodes next to a body."""
        nodes = cast(DistributedNodes, self.nodes)
        n = nodes.local_count
        ndim = nodes.ndim
        corners = 2**ndim
        if not outside.size:
            return None
        flat = nodes.cell_corners.reshape(-1)
        count = np.bincount(flat, minlength=n)
        smallest = np.full(n, np.iinfo(np.int64).max)
        largest = np.zeros(n, dtype=np.int64)
        spans = np.repeat(nodes.cell_span, corners)
        np.minimum.at(smallest, flat, spans)
        np.maximum.at(largest, flat, spans)
        regular = (count == corners) & (smallest == largest) & ~nodes.local_hanging
        cut_nodes = np.unique(outside[regular[outside]])
        if not cut_nodes.size:
            return None
        span = smallest[cut_nodes]
        arm = np.stack(
            [
                np.stack(
                    [
                        nodes.arm_lengths(cut_nodes, axis, -span),
                        nodes.arm_lengths(cut_nodes, axis, span),
                    ]
                )
                for axis in range(ndim)
            ]
        )
        volume = np.prod(0.5 * (arm[:, 0] + arm[:, 1]), axis=0)
        body = np.full((ndim, 2, cut_nodes.size), -1, dtype=np.int64)
        arm_cosine = np.zeros((ndim, 2, cut_nodes.size))
        neighbour = np.empty((ndim, 2, cut_nodes.size), dtype=np.int64)
        for axis in range(ndim):
            for side, sign in enumerate((-1, 1)):
                step = np.zeros((cut_nodes.size, ndim), dtype=np.int64)
                step[:, axis] = sign * span
                there = nodes.local_lattice[cut_nodes] + step
                neighbour[axis, side] = nodes._lookup(*there.T)
        position = np.minimum(np.searchsorted(cut_nodes, outside), cut_nodes.size - 1)
        mine = cut_nodes[position] == outside
        position, in_node = position[mine], inside[mine]
        match = (neighbour[:, :, position] == in_node).reshape(2 * ndim, -1)
        if not match.any(axis=0).all():  # pragma: no cover
            raise RuntimeError("a cut edge of a regular node is not one of its arms")
        which = match.argmax(axis=0)
        arm[which // 2, which % 2, position] = distance[mine]
        assert self._owner is not None
        body[which // 2, which % 2, position] = self._owner[in_node]
        arm_cosine[which // 2, which % 2, position] = np.nan_to_num(cosine[mine])
        neumann_arm = (body >= 0) & self._neumann_body[body]

        rows, columns, entries = [], [], []
        wall_rows, wall_columns, wall_entries = [], [], []
        diagonal = np.zeros(cut_nodes.size)
        for axis in range(ndim):
            lower, upper = arm[axis]
            total = lower + upper
            w = [
                volume * 2.0 / (lower * total),
                volume * 2.0 / (upper * total),
            ]
            f = [np.zeros(cut_nodes.size), np.zeros(cut_nodes.size)]
            on_lower, on_upper = neumann_arm[axis]
            only = on_upper & ~on_lower
            if only.any():
                d, other, v = upper[only], lower[only], volume[only]
                w[0][only] = v * 2.0 / (other * (other + 2.0 * d))
                w[1][only] = 0.0
                f[1][only] = v * 2.0 / (other + 2.0 * d)
            only = on_lower & ~on_upper
            if only.any():
                d, other, v = lower[only], upper[only], volume[only]
                w[1][only] = v * 2.0 / (other * (other + 2.0 * d))
                w[0][only] = 0.0
                f[0][only] = v * 2.0 / (other + 2.0 * d)
            both = on_lower & on_upper
            if both.any():
                d, v = lower[both], volume[both]
                w[0][both] = w[1][both] = 0.0
                f[1][both] = v / total[both]
                f[0][both] = v / total[both]
            diagonal += w[0] + w[1]
            for side in range(2):
                to_node = body[axis, side] < 0
                rows.append(cut_nodes[to_node])
                columns.append(neighbour[axis, side][to_node])
                entries.append(-w[side][to_node])
                wall_rows.append(cut_nodes[~to_node])
                wall_columns.append(body[axis, side][~to_node])
                wall_entries.append(
                    np.where(
                        neumann_arm[axis, side],
                        f[side] * arm_cosine[axis, side],
                        w[side],
                    )[~to_node]
                )
        rows.append(cut_nodes)
        columns.append(cut_nodes)
        entries.append(diagonal)
        return (
            cut_nodes,
            tuple(np.concatenate(part) for part in (rows, columns, entries)),
            tuple(
                np.concatenate(part) for part in (wall_rows, wall_columns, wall_entries)
            ),
        )

    def _operator_local(
        self,
    ) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
        """The local cells' operator and surface couplings, in local node numbers."""
        nodes = cast(DistributedNodes, self.nodes)
        n = nodes.local_count
        ndim = nodes.ndim
        if self._tensor is not None:
            corners = nodes.cell_corners
            blocks = stiffness_blocks(nodes.cell_size, True, self._tensor)
            if self._weighted_scatter is None:
                self._weighted_scatter = BlockScatter(corners, corners, (n, n))
            return self._weighted_scatter(blocks), sparse.csr_matrix((n, 1))
        assert self._owner is not None
        solid = self._owner >= 0
        corners = nodes.cell_corners
        size = nodes.cell_size
        index = index_type(n)
        couplings = sparse.csr_matrix((n, n))
        cut_a: list[tuple[np.ndarray, ...]] = []
        cut_b: list[tuple[np.ndarray, ...]] = []
        for axis in range(ndim):
            factor = edge_mass_blocks(np.ones((1, ndim)), axis, True)[0]
            scale = np.prod(np.delete(size, axis, axis=1), axis=1) / size[:, axis]
            rows, columns, entries = [], [], []
            for k, (start, end) in enumerate(edge_corners(ndim, axis)):
                first, second = corners[:, start], corners[:, end]
                conductance = scale * factor[k, k]
                keep = first != second
                solid_first, solid_second = solid[first], solid[second]
                into = keep & ~solid_first & solid_second
                out_of = keep & solid_first & ~solid_second
                length = size[:, axis]
                cut_a.append(
                    (first[into], second[into], conductance[into], length[into])
                )
                cut_b.append(
                    (second[out_of], first[out_of], conductance[out_of], length[out_of])
                )
                plain = keep & ~(into | out_of)
                rows.append(first[plain].astype(index))
                columns.append(second[plain].astype(index))
                entries.append(conductance[plain])
            couplings = couplings + _summed(rows, columns, entries, n, index)
            del rows, columns, entries
        outside, inside, cut_conductance, cut_length = (
            np.concatenate([part[i] for part in (*cut_a, *cut_b)]) for i in range(4)
        )
        fraction = self._fractions_local(outside, inside)
        cosine = self._neumann_cosines_local(outside, inside, fraction)
        ghost = ~np.isnan(cosine)
        diagonal = (
            np.asarray(couplings.sum(axis=1)).ravel()
            + np.asarray(couplings.sum(axis=0)).ravel()
            + np.bincount(
                outside,
                weights=np.where(ghost, 0.0, cut_conductance / fraction),
                minlength=n,
            )
        )
        on = np.flatnonzero(diagonal).astype(index)
        operator = sparse.csr_matrix(
            sparse.csr_matrix((diagonal[on], (on, on)), shape=(n, n))
            - couplings
            - couplings.T
        )
        del couplings
        assert self._owner is not None
        wall_rows, wall_columns = outside, self._owner[inside]
        wall_entries = np.where(
            ghost,
            cut_conductance * cut_length * np.nan_to_num(cosine),
            cut_conductance / fraction,
        )
        stencils = self._shortley_weller_local(
            outside, inside, fraction * cut_length, cosine
        )
        if stencils is not None:
            cut_nodes, replace, replace_wall = stencils
            assembled = np.ones(n, dtype=bool)
            assembled[cut_nodes] = False
            keep_wall = assembled[wall_rows]
            rows, columns, entries = replace
            operator = _rows_of(operator, assembled) + _summed(
                rows, columns, entries, n, index
            )
            wall_rows, wall_columns, wall_entries = (
                np.concatenate((part[keep_wall], new))
                for part, new in zip(
                    (wall_rows, wall_columns, wall_entries), replace_wall, strict=True
                )
            )
        num_bodies = len(self._embedded)
        wall = sparse.csr_matrix(
            (wall_entries, (wall_rows, wall_columns)), shape=(n, max(num_bodies, 1))
        )
        return operator, wall

    def _react_local(self) -> None:
        """Set up the backend on this rank's rows (with the reaction, if any)."""
        nodes = cast(DistributedNodes, self.nodes)
        if self._reaction is None:
            self.matrix = self.stiffness
            self._lift_local_effective = self._base_lift_local
        else:
            weights = nodes.local_volumes * self._reaction[nodes.global_ids]
            reaction_reduced = sparse.csr_matrix(
                self._P_local @ sparse.diags(weights) @ nodes.local_reduction
            )
            coo = reaction_reduced.tocoo()
            column = self._unknown_index_local[coo.col]
            keep = column >= 0
            reaction_matrix = sparse.csr_matrix(
                (coo.data[keep], (coo.row[keep], column[keep])),
                shape=(self.rows.size, self._unknowns.size),
            )
            reaction_matrix.sum_duplicates()
            self.matrix = sparse.csr_matrix(self.stiffness + reaction_matrix)
            fixed_reaction = sparse.csr_matrix(
                reaction_reduced[:, self._fixed_local_idx]
            )
            self._lift_local_effective = sparse.csr_matrix(
                self._base_lift_local + fixed_reaction
            )
        self.system = LinearSystem(
            matrix=self.matrix,
            unknowns=self._unknowns,
            rows=self.rows,
            nodes=cast(CompositeNodes, nodes),
            faces=dict(self._faces),
            bodies=len(self._embedded),
            singular=not self._anchored
            and (self._reaction is None or not (self._reaction > 0.0).any()),
            symmetric=not self._embedded,
            comm=self.nodes.hierarchy.comm,
            mass=self.mass,
            reaction=self._reaction is not None,
            anisotropy=self._anisotropy(),
            coefficient=self._uniform_coefficient(),
        )
        reason = self.backend.unsupported(self.system)
        if reason is not None:
            raise ValueError(reason)
        if not self._unknowns.size:
            self.solver = None
        elif callable(update := getattr(self.solver, "update", None)):
            update(self.system)
            self.solver_updates += 1
        else:
            self.solver = self.backend.setup(self.system)
            self.solver_setups += 1

    def _reduce_local(self) -> None:
        """Reduce the local operator to this rank's rows; add the reaction, set up the backend."""
        nodes = cast(DistributedNodes, self.nodes)
        row_local = self._row_local
        T_local = nodes.local_reduction
        P_local = sparse.csr_matrix(T_local[:, row_local].T)
        with raised_on_all(nodes.hierarchy.comm, "assemble its rows"):
            operator, wall_local = self._operator_local()
            if nodes.local_hanging.any():
                reduced = sparse.csr_matrix(P_local @ operator @ T_local)
            else:  # `T_local` is the identity
                reduced = operator[row_local]
            del operator
        coo = reduced.tocoo()
        column = self._unknown_index_local[coo.col]
        keep = column >= 0
        self.stiffness = sparse.csr_matrix(
            (coo.data[keep], (coo.row[keep], column[keep])),
            shape=(row_local.size, self._unknowns.size),
        )
        self.stiffness.sum_duplicates()
        self.stiffness.sort_indices()
        self._P_local = P_local
        self._wall = sparse.csr_matrix(P_local @ wall_local)
        # the map to the right-hand side over global node numbers
        p_coo = P_local.tocoo()
        self._integral_load = sparse.csr_matrix(
            (p_coo.data, (p_coo.row, nodes.global_ids[p_coo.col])),
            shape=(row_local.size, nodes.total_nodes),
        )
        self._load = None  # made when asked for
        self._fixed_local_idx = self._fixed_local
        self._base_lift_local = sparse.csr_matrix(reduced[:, self._fixed_local])
        self.assembled_rows = int(row_local.size)
        self._reduction_rows = None
        self._react_local()

    def _assemble_distributed(self) -> None:
        """Assemble this rank's rows on the local nodes and set up the backend."""
        nodes = cast(DistributedNodes, self.nodes)
        comm = nodes.hierarchy.comm
        L = nodes.local_count
        with raised_on_all(comm, "classify its nodes"):
            self._classify_bodies_local()
        assert self._owner is not None
        solid = self._owner >= 0
        fixed_local = np.zeros(L, dtype=bool)
        for face, condition in self._faces.items():
            if isinstance(condition, Dirichlet):
                fixed_local[nodes.face_nodes(face)] = True
        if self._pinned.size:
            fixed_local[np.isin(nodes.global_ids, self._pinned)] = True
        owned_local = nodes._owned_local
        owned_hanging = nodes.local_hanging[owned_local]
        anchored_here = bool(
            (
                fixed_local[owned_local]
                | (solid[owned_local] & ~self._neumann_body[self._owner[owned_local]])
            )[~owned_hanging].any()
        )
        self._anchored = bool(max(comm.allgather(int(anchored_here))) > 0)
        fixed_local |= solid
        fixed_local &= ~nodes.local_hanging
        owned_fixed = fixed_local[owned_local]
        fixed_local = nodes.exchange_owned_field(owned_fixed) & ~nodes.local_hanging
        self.fixed = nodes.gather_owned_field(owned_fixed)
        self._fixed_nodes = np.flatnonzero(self.fixed)

        row_local = owned_local[(~owned_hanging) & (~owned_fixed)]
        self.rows = nodes.global_ids[row_local].astype(np.int64)
        counts = [int(part.size) for part in comm.allgather(self.rows)]
        self._unknown_offsets = np.concatenate(([0], np.cumsum(counts))).astype(
            np.int64
        )
        total_unknowns = int(self._unknown_offsets[-1])
        if total_unknowns:
            parts = comm.allgather(self.rows)
            self._unknowns = np.concatenate(parts).astype(np.int64)
        else:
            self._unknowns = np.zeros(0, dtype=np.int64)
        self.free = self._unknowns
        self._has_hanging = bool(
            max(comm.allgather(int(nodes.local_hanging.any()))) > 0
        )
        self._unknown_slice = None
        self._unknown_box = None
        self._row_local = row_local

        owned_free_column = np.full(owned_local.size, -1, dtype=np.int64)
        row_positions = nodes._owned_position[row_local]
        owned_free_column[row_positions] = self._unknown_offsets[
            nodes.rank
        ] + np.arange(row_local.size, dtype=np.int64)
        self._unknown_index_local = nodes.exchange_owned_field(owned_free_column)
        self._fixed_local = np.flatnonzero(fixed_local)

        # charge positions of the rows, for solve_owned
        owned_nonhanging = nodes.owned_nonhanging_local
        self._owned_nonhanging_local = owned_nonhanging
        charge_pos = np.full(L, -1, dtype=np.int64)
        charge_pos[owned_nonhanging] = np.arange(owned_nonhanging.size, dtype=np.int64)
        self._row_charge_pos = charge_pos[row_local]
        self._weighted_scatter = None
        self.solver = None
        self._reduce_local()

    def _update_values_distributed(self) -> None:
        """Prescribed values and constants of this rank's rows, on local nodes."""
        nodes = cast(DistributedNodes, self.nodes)
        L = nodes.local_count
        comm = nodes.hierarchy.comm
        values_local = np.zeros(L)
        coordinates = nodes.local_coordinates.T
        flux_local = np.zeros(L)
        decided = np.zeros(L, dtype=bool)
        with raised_on_all(comm, "evaluate its boundary values"):
            for face, condition in self._faces.items():
                if isinstance(condition, Dirichlet):
                    on_face = nodes.face_nodes(face)
                    on_face = on_face[~decided[on_face]]
                    values_local[on_face] = _evaluate(
                        condition.value, *coordinates[:, on_face]
                    )
                    decided[on_face] = True
                else:
                    corners, measure, midpoint = nodes.face_pieces(face)
                    share = corners.shape[1]
                    through = (
                        measure * _evaluate(condition.gradient, *midpoint.T) / share
                    )
                    shares = np.repeat(through[:, None], share, axis=1)
                    np.add.at(flux_local, corners.reshape(-1), shares.reshape(-1))
        potentials = np.array(
            [
                0.0 if isinstance(body, EmbeddedNeumann) else body.value
                for body in self._embedded
            ]
            or [0.0]
        )
        terms = np.array(
            [
                body.gradient if isinstance(body, EmbeddedNeumann) else body.value
                for body in self._embedded
            ]
            or [0.0]
        )
        assert self._owner is not None
        solid = self._owner >= 0
        values_local[solid] = potentials[self._owner[solid]]
        owned_values = values_local[nodes._owned_local]
        values_local = nodes.exchange_owned_field(owned_values)
        self._local_values = values_local
        self._values = nodes.gather_owned_field(owned_values)
        constant = self._wall @ terms
        constant = constant + self._P_local @ flux_local
        if self._fixed_local_idx.size:
            constant = (
                constant
                - self._lift_local_effective @ values_local[self._fixed_local_idx]
            )
        self._constant = constant

    @sp.profile("patchwork.nodal_poisson_setup", tags=PROFILE_TAGS)
    def __init__(
        self,
        hierarchy: AMRHierarchy,
        *,
        faces: Mapping[str, Dirichlet | Neumann] | None = None,
        embedded: Sequence[EmbeddedDirichlet | EmbeddedNeumann] = (),
        cut_cells: Any = None,
        cut_boundary: Any = None,
        min_fraction: float = 1.0e-3,
        nodes: CompositeNodes | None = None,
        backend: str | Backend = "lu",
        mass: str = "lumped",
        coefficient: float | np.ndarray | None = None,
        edge_coefficient: np.ndarray | None = None,
        edges: CompositeEdges | None = None,
        metric: str = "cartesian",
        reaction: np.ndarray | float | None = None,
        pinned: Any = (),
        _moved: tuple[NodalPoisson, PatchMove] | None = None,
    ) -> None:
        r"""Assemble the operator and set up its backend.

        ``min_fraction`` is the smallest fraction of an edge between a node and
        an embedded surface: a surface closer than that (through the node, up to
        round-off) is moved there, which bounds the size of that node's row. Bodies on a
        map or with ``mass="centered"`` do not use it (`patchwork.spaces.ghosts`).
        ``mass`` is ``"lumped"`` (the finite-difference scheme) or
        ``"consistent"`` (the Q1 finite elements; no embedded bodies) or
        ``"centered"`` (for strongly anisotropic coefficients).
        ``coefficient`` and ``edge_coefficient`` make the operator
        $-\nabla\cdot(\mathsf{K}\nabla\phi)$ (see `set_coefficient`; with
        embedded bodies ``mass="centered"`` only); ``edges`` is the `CompositeEdges` of ``nodes``
        that ``edge_coefficient`` is given on (built if needed).

        ``metric="cylindrical"`` solves the axisymmetric problem on an r–z
        hierarchy (``geometry="cylindrical"``, the radius the first axis):
        $-\frac1r\partial_r(r\partial_r\phi) - \partial_z^2\phi = f$ by
        finite volumes over the rings, so a source integrated over a control
        volume (``solve(charge=...)``, `volumes`) is a total over its ring.
        Lumped mass only, no coefficient; on the axis (``r = 0``) there is no
        condition, the radial flux vanishing there. ``reaction`` adds
        $c\,\phi$ to the operator (see `set_reaction`).

        ``cut_cells`` is a 6.1 `CutCellGeometry` on a Cartesian hierarchy; its
        body is used as an embedded body with ``cut_boundary`` (`Dirichlet`,
        `Neumann`, `EmbeddedDirichlet` or `EmbeddedNeumann`; ``None`` is
        grounded Dirichlet). Floating bodies are supported by the cut-cell
        `CellOperator`, not this node-centred solver, and are refused here.
        Mapped and cylindrical hierarchies are refused for ``cut_cells``.

        ``pinned`` are node numbers held at zero besides the faces and bodies:
        an anchor for an operator that nothing else fixes (every axis periodic
        or Neumann), so that a backend which refuses a singular operator (the
        LU, PETSc) solves it, for the potential that is zero there. Integers
        of nodes that do not hang; a boolean mask, a float or a hanging node
        raises.
        """
        if cut_cells is not None:
            from patchwork.spaces.cut_cells import CutCellGeometry

            if not isinstance(cut_cells, CutCellGeometry):
                raise TypeError("cut_cells must be a CutCellGeometry")
            if hierarchy.mapped or hierarchy.cylindrical:
                raise ValueError(
                    "NodalPoisson cut_cells need a Cartesian hierarchy; mapped "
                    "and cylindrical hierarchies are refused"
                )
            if cut_cells.hierarchy.ndim != hierarchy.ndim:
                raise ValueError("cut_cells and hierarchy differ in dimension")
            condition = cut_boundary
            if condition is None:
                condition = Dirichlet(0.0)
            if isinstance(condition, (list, tuple)):
                if len(condition) != 1:
                    raise ValueError("NodalPoisson takes one cut boundary condition")
                condition = condition[0]
            inside = cut_cells.body.contains_points
            if isinstance(condition, (Dirichlet, EmbeddedDirichlet)):
                if callable(condition.value):
                    raise NotImplementedError(
                        "NodalPoisson cut bodies take a scalar Dirichlet value"
                    )
                body = EmbeddedDirichlet(inside, float(condition.value))
            elif isinstance(condition, (Neumann, EmbeddedNeumann)):
                if callable(condition.gradient):
                    raise NotImplementedError(
                        "NodalPoisson embedded Neumann takes a scalar gradient"
                    )
                gradient = float(condition.gradient)
                normal_callback: Callable[[np.ndarray], np.ndarray] | None = None
                if cut_cells.body.has_level_set:
                    level = cut_cells.body.level_set

                    def level_normal(points: np.ndarray) -> np.ndarray:
                        points = np.asarray(points, dtype=float)
                        step = 1.0e-5
                        gradient_points = np.zeros_like(points)
                        for axis in range(points.shape[0]):
                            plus = points.copy()
                            minus = points.copy()
                            plus[axis] += step
                            minus[axis] -= step
                            gradient_points[axis] = (level(plus) - level(minus)) / (
                                2.0 * step
                            )
                        length = np.linalg.norm(gradient_points, axis=0)
                        safe = np.where(length > 0.0, length, 1.0)
                        return gradient_points / safe

                    normal_callback = level_normal

                body = EmbeddedNeumann(
                    inside, gradient=gradient, normal=normal_callback
                )
            elif isinstance(condition, EmbeddedFloating):
                raise NotImplementedError(
                    "NodalPoisson does not support floating cut bodies; use "
                    "the cut-cell CellOperator/CutCellOperator"
                )
            else:
                raise TypeError(
                    "cut_boundary must be Dirichlet, Neumann, EmbeddedDirichlet "
                    "or EmbeddedNeumann"
                )
            embedded = tuple(embedded) + (body,)
            self.cut_cells = cut_cells
        if mass not in MASSES:
            raise ValueError(f"mass must be one of {MASSES}, got {mass!r}")
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
        if metric == "cylindrical":
            if not hierarchy.cylindrical:
                raise ValueError(
                    "metric='cylindrical' needs an r-z hierarchy "
                    "(AMRHierarchy(geometry='cylindrical'))"
                )
            if mass != "lumped":
                raise ValueError("metric='cylindrical' takes mass='lumped'")
        self.metric = metric
        self.mass = mass
        self.backend = backend_of(backend)
        self._distributed_local = _on_own_part(
            hierarchy,
            backend=self.backend,
            nodes=nodes,
            mass=mass,
            metric=metric,
            coefficient=coefficient,
            edge_coefficient=edge_coefficient,
            reaction=reaction,
        )
        self._device = DeviceOperators()  # the maps on the GPU, for CuPy sources
        # the hanging nodes' numbers, kept so that they are copied to the GPU once
        self._hanging: tuple[CompositeNodes | DistributedNodes, np.ndarray] | None = (
            None
        )
        self._moved: tuple[NodalPoisson, NodeChange] | None = None
        #: The rows of the operator assembled last: fewer than all after a `rebuild`
        #: that kept the others.
        self.assembled_rows = 0
        if self._distributed_local:
            self.nodes = DistributedNodes(hierarchy)
            self._pinned = _pinned_nodes_distributed(self.nodes, pinned)
        else:
            if _moved is not None:
                change = NodeChange(_moved[1], cast(CompositeNodes, _moved[0].nodes))
                nodes = CompositeNodes(hierarchy, change=change)
                # the solver this one follows, while this one is built (`rebuild`)
                self._moved = (_moved[0], change)
            self.nodes = CompositeNodes(hierarchy) if nodes is None else nodes
            self._pinned = _pinned_nodes(self.nodes, pinned)
        self._matrix_free = False
        self._layout = (
            hierarchy_layout(hierarchy) if _moved is None else _moved[1].layouts[1]
        )
        self.solver_setups = 0
        self.solver_updates = 0
        self.condition_updates = 0
        self._coefficient_shape = coefficient_shape_key(coefficient, edge_coefficient)
        self.cache_invalidations = 0
        self._coefficient_arg = coefficient
        self._edge_coefficient_arg = edge_coefficient
        self._reaction_arg = reaction
        self._pinned_arg = pinned
        self._embedded = tuple(embedded)
        self._min_fraction = float(min_fraction)
        self._edges = edges
        with self._on_all_ranks("take its coefficients and conditions"):
            self._check_bodies(self._embedded)
            self._tensor, self._edge_scale = self._coefficients(
                coefficient, edge_coefficient
            )
            self._reaction = self._reaction_of(reaction)
            known = faces_of(hierarchy.ndim)
            axis_face = metric == "cylindrical" and hierarchy.on_axis
            if axis_face and isinstance((faces or {}).get("x_lower"), Dirichlet):
                raise ValueError(
                    "x_lower is the axis of the cylindrical domain: it takes no "
                    "Dirichlet condition"
                )
            unknown = set(faces or ()) - set(known) - {INNER}
            if unknown:
                raise ValueError(
                    f"unknown faces {sorted(unknown)}; expected {[*known, INNER]}"
                )
            self._faces: dict[str, Dirichlet | Neumann] = {}
            for face, (axis, _) in known.items():
                if hierarchy.periodic[axis]:
                    if faces and face in faces:
                        raise ValueError(
                            f"{face} is on a periodic axis: it takes no condition"
                        )
                    continue
                if axis_face and face == "x_lower":
                    continue  # the axis: no flux through it, no condition
                self._faces[face] = (faces or {}).get(face, Dirichlet(0.0))
            # after the faces of the rectangle, which decide the nodes they share
            self._faces[INNER] = (faces or {}).get(INNER, Dirichlet(0.0))
        self.volumes = self._control_volumes()
        if self._distributed_local:
            self._assemble_distributed()
            self._update_values_distributed()
        else:
            self._assemble()
            self._moved = None
            self._update_values()

    def integrated(self, values: np.ndarray) -> np.ndarray:
        """``integral_load @ values``: the hanging nodes' values go to those they hang from.

        Without the matrix where the solver has none.
        """
        if not self._matrix_free:
            return self._integral_load @ values
        if self._has_hanging:
            assert self._reduction_rows is not None
            hanging = self.nodes.hanging
            values = values + self._reduction_rows.T @ values[hanging]
        return values[self.rows]

    def _check_layout(self) -> None:
        """Raise if the hierarchy changed since the solver was built."""
        require_layout(self.nodes.hierarchy, self._layout, "NodalPoisson")

    def _solve_local(self, right_hand_side: np.ndarray) -> np.ndarray:
        """The potential on this rank's owned nodes without the hanging ones' values.

        From the right-hand side of its rows; the prescribed values on the fixed nodes.
        """
        nodes = cast(DistributedNodes, self.nodes)
        if self.solver is None and self._unknowns.size:  # released by `close`
            self._react_local()
        potential = self._local_values.copy()
        if self.solver is not None:
            solve_local = getattr(self.solver, "solve_local", None)
            if callable(solve_local):
                solution = solve_local(right_hand_side)
            else:  # a backend that gives all unknowns, the ranks' one after the other
                first = self._unknown_offsets[nodes.rank]
                solution = self.solver.solve(right_hand_side)
                solution = solution[first : first + self.rows.size]
            potential[self._row_local] = solution
        return potential[nodes._owned_local]

    def _warn_of_the_host(self) -> None:
        """Warn that ``"auto"`` chose a backend that solves device arrays on the host."""
        if self.backend.name == "auto":
            reason = getattr(self.backend, "reason", "the chosen backend")
            warnings.warn(
                f"backend='auto' solves on the host with {reason}: "
                "the device arrays are copied to and from the host",
                RuntimeWarning,
                stacklevel=4,
            )

    def _solve_reduced_local(self, right_hand_side: Any) -> Any:
        nodes = cast(DistributedNodes, self.nodes)
        error = None
        shape = getattr(right_hand_side, "shape", None)
        if shape != (self.rows.size,):
            error = (
                f"expected a right-hand side of this rank's {self.rows.size} rows, "
                f"got {shape}"
            )
        _collective_error(nodes.hierarchy.comm, error)
        on_gpu = xp.is_gpu(right_hand_side)
        if on_gpu:
            self._warn_of_the_host()
            right_hand_side = xp.to_numpy(right_hand_side)
        owned = self._solve_local(right_hand_side)
        if self._has_hanging:
            local = nodes.local_reduction @ nodes.exchange_owned_field(owned)
            owned = local[nodes._owned_local]
        potential = nodes.gather_owned_field(owned)
        return xp.to_cupy(potential) if on_gpu else potential

    def _solve_owned_local(self, charge: Any) -> np.ndarray:
        nodes = cast(DistributedNodes, self.nodes)
        owned = nodes.owned
        error = None
        values = np.zeros(0, dtype=float)
        try:
            values = np.asarray(xp.to_numpy(charge), dtype=float).reshape(-1)
        except (TypeError, ValueError) as problem:
            error = (
                f"a charge on the {owned.size} owned nodes could not be read: {problem}"
            )
        else:
            if values.size != owned.size:
                error = (
                    f"expected a charge on the {owned.size} owned nodes, "
                    f"got {values.size}"
                )
        _collective_error(nodes.hierarchy.comm, error)
        potential = self._solve_local(values[self._row_charge_pos] + self._constant)
        return potential[~nodes.local_hanging[nodes._owned_local]]

    @sp.profile("patchwork.nodal_poisson_set_reaction", tags=PROFILE_TAGS)
    def set_reaction(self, reaction: np.ndarray | float | None) -> None:
        r"""Add $c\,\phi$ to the operator, ``reaction`` $c$ on all nodes; set the backend up again.

        The problem becomes $-\nabla^2\phi + c\,\phi = f$, the reaction lumped:
        $V_p c_p$ on the diagonal, through the hanging nodes' interpolation.
        With $c$ the derivative of a source that depends on the potential it is
        the Jacobian of a Newton step: solve it with `solve_reduced` (or the
        `solver`) for the residual, `stiffness` being the operator without the
        reaction. ``None`` removes it. The mesh and the conditions are kept, and
        nothing is assembled or reduced again.
        """
        self._check_layout()
        with self._on_all_ranks("take its reaction"):
            values = self._reaction_of(reaction)
        self._reaction_arg, self._reaction = reaction, values
        if self._distributed_local:
            self._react_local()
            self._update_values_distributed()
        else:
            self._react()
            self._update_values()

    @property
    def values(self) -> np.ndarray:
        """The prescribed values on all nodes (faces and bodies; zero elsewhere)."""
        return self._values

    @property
    def unknowns(self) -> np.ndarray:
        """Node numbers of the unknowns in the order of the columns of `matrix`."""
        return self._unknowns

    @sp.profile("patchwork.nodal_poisson_set_coefficient", tags=PROFILE_TAGS)
    def set_coefficient(
        self,
        coefficient: float | np.ndarray | None = None,
        edge_coefficient: np.ndarray | None = None,
    ) -> None:
        r"""Assemble $-\nabla\cdot(\mathsf{K}\nabla\phi)$ for a new coefficient; set the backend up again.

        ``coefficient`` is per leaf cell (in the order of the leaf cells of
        `nodes`, which on several ranks holds the rank's own and the ones around them): a number, an array ``(m,)`` (isotropic), ``(m, d)`` (a
        diagonal tensor) or ``(m, d, d)`` (a symmetric tensor, whose
        off-diagonal entries couple the edges of different axes, a nine-point
        stencil in 2D), positive (definite) in every cell. The components are the
        physical ones, also on a mapped hierarchy; evaluate a coefficient that varies
        at ``nodes.cell_centers``. For $k_\parallel \gg k_\perp$ take
        ``mass="centered"``. ``edge_coefficient`` ``(n1,)`` is a factor per edge of
        `CompositeEdges` (per leaf cell in 1D), e.g. a susceptibility
        deposited on the edges: it multiplies the edge's conductance (rows and
        columns of the edge mass by its square root). Given both, they
        multiply; given neither, the operator is the Laplacian again. The
        cylindrical metric takes a coefficient without off-diagonal entries. For the
        implicit PIC step $\mathsf{K} = \varepsilon_0 + \Delta t\,\chi$.

        The operator is $T^\top G^\top M_1(\mathsf{K})\, G\, T$ (`stiffness_blocks`); a
        `Neumann` value is then the flux $\mathbf{n}\cdot\mathsf{K}\nabla\phi$. The
        mesh, the conditions and what the backend built from the mesh (the
        multigrid's interpolations) are kept.
        """
        self._check_layout()
        shape = coefficient_shape_key(coefficient, edge_coefficient)
        if self._distributed_local:
            if self.nodes.hierarchy.comm.allreduce(int(edge_coefficient is not None)):
                raise NotImplementedError(
                    "a rank of a distributed solve holds its own leaf cells, not the edges "
                    "of the mesh: pass nodes=CompositeNodes(hierarchy) to the solver for "
                    "an edge coefficient"
                )
        with self._on_all_ranks("take its coefficient"):
            tensor, scale = self._coefficients(coefficient, edge_coefficient)
        self._tensor, self._edge_scale = tensor, scale
        self._coefficient_arg = coefficient
        self._edge_coefficient_arg = edge_coefficient
        if shape != self._coefficient_shape:
            self.cache_invalidations += 1
        self._coefficient_shape = shape
        if self._distributed_local:
            self._reduce_local()
            self._update_values_distributed()
        else:
            self._assemble_matrix()
            self._update_values()

    def close(self) -> None:
        """Release the cached backend solver; a later solve sets it up again."""
        if self.solver is not None:
            free = getattr(self.solver, "free", None)
            if callable(free):
                free()
        self.solver = None

    def rebuild(self, hierarchy: Any, **options: Any) -> NodalPoisson:
        """Build a solver for ``hierarchy``, reusing the setup when the layout is unchanged.

        For the same patch layout the nodes, matrices and backend solver are
        reused with independent copies of the mutable conditions, values and
        solver containers (only the hierarchy binding is replaced). For a
        changed layout a solver is assembled with the same configuration
        (conditions, bodies, coefficient, reaction, mass, metric, ...), overridden
        by ``options``. If only some patches came or went (`PatchMove`), the
        numbering, the rows of the operator and, with ``backend="multigrid"``, the
        interpolations and coarse operators away from them are kept and only the
        rest is built (`assembled_rows`); the result is that of a fresh solver.
        ``pinned`` node numbers and coefficient or reaction arrays belong to the
        old layout: they must be given again in ``options``, in the numbering the
        constructor takes. A solver with a `CompositeNodes` on several ranks is
        followed by one with a `CompositeNodes`.
        A body changed in place takes effect with a changed layout only.
        """
        self._check_layout()
        layout = hierarchy_layout(hierarchy)
        if not options and layout == self._layout:
            from copy import copy  # noqa: PLC0415

            new = copy(self)
            nodes = copy(self.nodes)
            nodes.hierarchy = hierarchy
            new.nodes = nodes
            new._faces = dict(self._faces)
            new._embedded = tuple(self._embedded)
            new._values = self._values.copy()
            new._constant = self._constant.copy()
            new._reaction = None if self._reaction is None else self._reaction.copy()
            new._tensor = None if self._tensor is None else self._tensor.copy()
            new._edge_scale = (
                None if self._edge_scale is None else self._edge_scale.copy()
            )
            new._device = DeviceOperators()
            if self.solver is not None:
                new.solver = copy_solver(self.solver)
            return new
        if self._pinned.size and "pinned" not in options:
            raise ValueError(
                "pinned node numbers belong to the old layout: pass pinned again "
                "to rebuild on a changed layout"
            )
        kept: dict[str, Any] = {
            "coefficient": self._coefficient_arg,
            "edge_coefficient": self._edge_coefficient_arg,
            "reaction": self._reaction_arg,
        }
        if layout != self._layout:
            require_scalars(kept, options)
        own: dict[str, Any] = {}
        if self._distributed_local:
            # arrays in the numbering of this solver's nodes, not in the constructor's
            comm = self.nodes.hierarchy.comm
            for name in ("coefficient", "reaction"):
                here = name not in options and np.ndim(kept[name]) > 0
                if comm.allreduce(int(here)):
                    own[name], kept[name] = kept[name], None
        defaults: dict[str, Any] = {
            "faces": dict(self._faces),
            "embedded": self._embedded,
            "min_fraction": self._min_fraction,
            "backend": self.backend,
            "mass": self.mass,
            "metric": self.metric,
            **kept,
            "pinned": (),
        }
        defaults.update(options)
        same = set(options) <= {*kept, "faces", "pinned"}
        ranks = hierarchy.comm.Get_size()
        if (
            same
            and not self._distributed_local
            and ranks == self.nodes.hierarchy.comm.Get_size()
            and not (self.backend.distributed and ranks > 1)
        ):
            move = PatchMove.between(self._layout, layout)
            if move is not None:
                defaults["_moved"] = (self, move)
        if not self._distributed_local and "_moved" not in defaults:
            # the callers' node arrays are in the whole numbering
            if "nodes" not in defaults:
                defaults["nodes"] = CompositeNodes(hierarchy)
        if own and not _on_own_part(hierarchy, **defaults):
            raise ValueError(
                f"the {' and '.join(own)} array is on this rank's part of the mesh and the "
                "new solver has the whole numbering: pass it again to rebuild"
            )
        new = NodalPoisson(hierarchy, **defaults)
        if "coefficient" in own:
            new.set_coefficient(own["coefficient"])
        if "reaction" in own:
            new.set_reaction(own["reaction"])
        return new

    def set_conditions(
        self,
        faces: Mapping[str, Dirichlet | Neumann] | None = None,
        body_values: Sequence[float] | None = None,
        *,
        embedded: Sequence[EmbeddedDirichlet | EmbeddedNeumann] | None = None,
    ) -> None:
        """Change prescribed values, or the conditions' rows, and update the solver.

        ``faces`` replaces the conditions of the listed faces; a change of kind
        (Dirichlet to Neumann or back) and ``embedded`` (new bodies) change the
        fixed nodes and rows and invalidate the assembled operator and solver,
        which are rebuilt with a fresh setup. A value change on the same faces
        and bodies only updates the right-hand side without assembling,
        reducing or factorizing again. ``body_values`` are the new potentials
        of the embedded bodies, in their order (the normal derivative of an
        `EmbeddedNeumann` body).
        """
        self._check_layout()
        kind_changed = False
        embedded_changed = embedded is not None
        with self._on_all_ranks("take its conditions"):
            bodies = self._embedded if embedded is None else tuple(embedded)
            self._check_bodies(bodies)
            for face, condition in (faces or {}).items():
                if face not in self._faces:
                    raise ValueError(f"{face} takes no condition")
                kind_changed |= type(condition) is not type(self._faces[face])
            if body_values is not None:
                if len(body_values) != len(bodies):
                    raise ValueError("one potential per embedded body is needed")
                bodies = tuple(
                    replace(body, gradient=float(value))
                    if isinstance(body, EmbeddedNeumann)
                    else replace(body, value=float(value))
                    for body, value in zip(bodies, body_values, strict=True)
                )
        self._faces.update(faces or {})
        self._embedded = bodies
        if kind_changed or embedded_changed:
            self.cache_invalidations += 1
            self._device = DeviceOperators()
            if self._distributed_local:
                self._assemble_distributed()
            else:
                self._assemble()
        if self._distributed_local:
            self._update_values_distributed()
        else:
            self._update_values()
        self.condition_updates += 1

    # Solving -------------------------------------------------------------------#
    @property
    def load(self) -> sparse.csr_matrix:
        """Map from a source on all nodes to the right-hand side of this rank's `rows`."""
        if self._load is None:
            if self.mass != "consistent":
                self._load = sparse.csr_matrix(
                    self._integral_load @ sparse.diags(self.volumes)
                )
            else:
                self._load = sparse.csr_matrix(
                    self._integral_load @ self.nodes.mass(lumped=False)
                )
        return self._load

    @property
    def integral_load(self) -> sparse.csr_matrix:
        """Map from a source integrated over each node's control volume to the right-hand side.

        The transposed interpolation of the hanging nodes, restricted to the
        unknowns: what a deposited charge (`CompositeNodes.deposit`)
        needs. ``load == integral_load @ diag(volumes)``.
        """
        return self._integral_load

    @property
    def constant(self) -> np.ndarray:
        """The share of the right-hand side that the prescribed values give."""
        return self._constant

    def _solve_on_device(self, right_hand_side: Any) -> Any:
        """`solve_reduced` for a CuPy right-hand side: the potential on the device."""
        device = self._device
        potential = device.array("values", self._values).copy()
        if self.solver is not None:
            if self.backend.device or getattr(self.solver, "device", False):
                solution = self.solver.solve(right_hand_side)
            else:
                self._warn_of_the_host()
                solution = xp.to_cupy(self.solver.solve(xp.to_numpy(right_hand_side)))
            if self._unknown_slice is not None:
                potential[self._unknown_slice] = solution
            else:
                potential[device.array("unknowns", self._unknowns)] = solution
        if self._has_hanging:
            assert self._reduction_rows is not None
            if self._hanging is None or self._hanging[0] is not self.nodes:
                self._hanging = (self.nodes, np.nonzero(self.nodes.hanging)[0])
            hanging = device.array("hanging", self._hanging[1])
            potential[hanging] = device.product(
                "reduction", self._reduction_rows, potential
            )
        return potential

    @sp.profile("patchwork.nodal_poisson_solve_reduced", tags=PROFILE_TAGS)
    def solve_reduced(self, right_hand_side: np.ndarray) -> np.ndarray:
        """Solve for a right-hand side of this rank's `rows`; the potential on all nodes.

        ``right_hand_side`` is ``load @ source + constant``, which callers that
        solve repeatedly with a source of fixed structure can precompute as one
        matrix. Hanging nodes are filled by interpolation. Collective with the
        PETSc backend.

        A CuPy ``right_hand_side`` gives a CuPy potential. A device backend
        (``Backend.device``: the multigrid) solves it on the GPU; the others
        get it copied to the host and back.
        """
        self._check_layout()
        nodes = self.nodes
        if self._distributed_local:
            return self._solve_reduced_local(right_hand_side)
        if self.solver is None and self.free.size:
            self._react()
        error = None
        shape = getattr(right_hand_side, "shape", None)
        if shape != (self.rows.size,):
            error = (
                f"expected a right-hand side of this rank's {self.rows.size} rows, "
                f"got {shape}"
            )
        _collective_error(nodes.hierarchy.comm, error)
        if xp.is_gpu(right_hand_side):
            return self._solve_on_device(right_hand_side)
        solution = None if self.solver is None else self.solver.solve(right_hand_side)
        potential = self._values.copy()
        if solution is not None:
            if self._unknown_box is not None:
                # a box of a lattice-numbered mesh: a strided copy, not a scatter
                node_shape, box = self._unknown_box
                target = potential.reshape(node_shape)[box]
                target[...] = solution.reshape(target.shape)
            else:
                where = (
                    self._unknowns
                    if self._unknown_slice is None
                    else self._unknown_slice
                )
                potential[where] = solution
        if self._has_hanging:
            potential[nodes.hanging] = self._reduction_rows @ potential
        return potential

    def _solve_plain_on_device(
        self, out: Any, charge: Any, weights: np.ndarray
    ) -> bool:
        """`solve_plain_into` for CuPy arrays."""
        solver = self.solver
        where = self._unknown_slice
        if (
            not isinstance(solver, FFTSolver)
            or not solver.extends
            or where is None
            or self._has_hanging
            or any(
                array.dtype not in (np.float32, np.float64)
                or array.shape != (self._values.size,)
                for array in (out, charge)
            )
        ):
            return False
        device = self._device
        right_hand_side = charge[where] * device.array("weights", weights)
        right_hand_side += device.array("constant", self._constant)
        out[...] = device.array("values", self._values)
        # a view of ``out``: contiguous unknowns are their box in C order
        out[where].reshape(solver.shape)[...] = solver.solve_box(right_hand_side)
        return True

    @sp.profile("patchwork.nodal_poisson_solve_reduced", tags=PROFILE_TAGS)
    def solve_plain_into(self, out: Any, charge: Any, weights: np.ndarray) -> bool:
        """Solve for ``charge[start:] * weights + constant`` into ``out``, if it takes one pass each way.

        ``charge`` and ``out`` are flat float32 or float64 arrays over all nodes, both on
        the host or both on the device,
        ``weights`` (float64) one per unknown: the right-hand side of a source that
        gives every unknown its own node's value times a weight (a uniform grid).
        ``out`` is set to the potential, the prescribed values where the potential is
        not an unknown. It applies to the dense eigenvector solve of unknowns that
        are one run of node numbers, without hanging nodes: the right-hand side is
        built, solved in place and embedded by three kernels, with no NumPy
        temporaries (the 0.1 ms of `solve_reduced`'s copies on a 33 x 32 x 32 box).
        On the device it applies to the FFT on the extension (`FFTSolver.solve_box`):
        no gathers and scatters between the node numbers and the box.
        Returns False, and does nothing, where it does not apply: use `solve_reduced`.
        """
        solver = self.solver
        where = self._unknown_slice
        if xp.is_gpu(out) and xp.is_gpu(charge):
            return self._solve_plain_on_device(out, charge, weights)
        if (
            not isinstance(solver, FFTSolver)
            or not solver.dense
            or where is None
            or self._has_hanging
            or any(
                type(array) is not np.ndarray
                or array.dtype not in (np.float32, np.float64)
                or not array.flags.c_contiguous
                or array.shape != (self._values.size,)
                for array in (out, charge)
            )
        ):
            return False
        from patchwork.kernels.embed_solution import kernel as embed  # noqa: PLC0415
        from patchwork.kernels.solve_source import kernel as source  # noqa: PLC0415

        data = self._plain_data
        if data is None or data.size != self._constant.size:
            data = self._plain_data = np.empty(self._constant.size)
        source(data, charge, weights, self._constant, where.start)
        solver.solve_in_place(data)
        embed(out, data, self._values, where.start)
        return True

    @sp.profile("patchwork.nodal_poisson_solve_owned", tags=PROFILE_TAGS)
    def solve_owned(self, charge: Any) -> np.ndarray:
        """Solve for the charge on this rank's owned nodes; the potential there.

        ``charge`` is given on `CompositeNodes.owned`, in its order, as
        `CompositeNodes.deposit_owned` gives it: integrated over the control
        volumes, the hanging nodes' share already with the nodes they hang from,
        and summed over the ranks. Returns the potential on the same nodes: the
        solution on the unknowns among them and the prescribed values on the
        fixed ones. Nothing is gathered: `CompositeNodes.fetch` hands any rank
        the values it needs from their owners. Collective with a distributed
        backend; on more than one rank only a distributed backend (``"petsc"``,
        ``"distributed-multigrid"``) can solve it, the others need the whole right-hand side on every rank.
        """
        self._check_layout()
        nodes = self.nodes
        if self._distributed_local:
            return self._solve_owned_local(charge)
        comm = nodes.hierarchy.comm
        if comm.Get_size() > 1 and not self.backend.distributed:
            raise ValueError(
                f"solve_owned on {comm.Get_size()} ranks needs a distributed backend "
                f"('petsc', 'distributed-multigrid'), not {self.backend.name!r}: the others solve the whole "
                "system on every rank (use solve)"
            )
        owned = nodes.owned
        error = None
        try:
            charge = np.asarray(xp.to_numpy(charge), dtype=float).reshape(-1)
        except (TypeError, ValueError) as problem:
            error = (
                f"a charge on the {owned.size} owned nodes could not be read: {problem}"
            )
        else:
            if charge.size != owned.size:
                error = (
                    f"expected a charge on the {owned.size} owned nodes, "
                    f"got {charge.size}"
                )
        _collective_error(comm, error)
        index = nodes.owned_index
        potential = self._values[owned]
        if self.solver is not None:
            # the rows of this rank are its owned unknowns, in node order
            places = index[self.rows]
            right_hand_side = charge[places] + self._constant
            solve_local = getattr(self.solver, "solve_local", None)
            if callable(solve_local):
                # a distributed solver keeps the solution on the rows
                solution = solve_local(right_hand_side)
            else:
                solution = self.solver.solve(right_hand_side)
            potential[places] = solution
        return potential

    @sp.profile("patchwork.nodal_poisson_solve", tags=PROFILE_TAGS)
    def solve(
        self,
        source: np.ndarray | str | None = None,
        potential: str | None = None,
        *,
        charge: np.ndarray | None = None,
    ) -> np.ndarray:
        r"""Solve for a source given on the nodes; the potential on all nodes.

        ``source`` is an array ``(n,)`` over `nodes`, or the name of a
        node-centered field of the hierarchy. Or ``charge`` is the source
        integrated over each node's control volume, ``(n,)``, as
        `CompositeNodes.deposit` gives it for point particles (divide a
        charge by the permittivity for $-\nabla^2\phi = \rho /
        \varepsilon_0$); the charge on hanging nodes goes to the nodes they hang
        from, and the charge on fixed nodes is ignored. A source or charge array
        is the whole one on every rank (the sum over the ranks' deposits); each
        rank reads the part its rows need. With ``potential`` the result is also
        written to the node-centered field of that name (allocated if needed).
        A CuPy source or charge gives a CuPy potential (`solve_reduced`).
        """
        self._check_layout()
        nodes = self.nodes
        comm = nodes.hierarchy.comm
        error = None
        values = None
        what = "charge" if charge is not None else "source"
        if (source is None) == (charge is None):
            error = "give either a source or a charge"
        else:
            try:
                raw = charge if charge is not None else source
                if charge is None and isinstance(raw, str):
                    raw = nodes.from_patches(raw)
                module = xp.get_array_module(raw)
                values = module.asarray(raw, dtype=float)
            except (TypeError, ValueError) as problem:
                error = f"could not read the {what}: {problem}"
            else:
                if values.shape != (nodes.num_nodes,):
                    error = (
                        f"expected a {what} on the {nodes.num_nodes} nodes, "
                        f"got {values.shape}"
                    )
        _collective_error(comm, error)
        assert values is not None
        weighted = charge is None and self.mass != "consistent"
        if xp.is_gpu(values):
            if weighted:
                values = values * self._device.array("volumes", self.volumes)
            if charge is None and not weighted:
                right_hand_side = self._device.product("load", self.load, values)
            else:
                right_hand_side = self._device.product(
                    "integral_load", self._integral_load, values
                )
            right_hand_side += self._device.array("constant", self._constant)
        elif charge is None and not weighted:
            right_hand_side = self.load @ values + self._constant
        else:
            # load == integral_load @ diag(volumes): multiply the source instead
            # of keeping a second sparse matrix of the same pattern
            if weighted:
                values = values * self.volumes
            right_hand_side = self.integrated(values) + self._constant
        del values  # as large as a vector of the solve
        result = self.solve_reduced(right_hand_side)
        if potential is not None:
            hierarchy = nodes.hierarchy
            if potential not in hierarchy.field_names:
                hierarchy.allocate_field(potential, centering="node")
            nodes.to_patches(result, potential)
        return result

    def __getattr__(self, name: str) -> Any:
        """The matrices that the matrix-free multigrid leaves out, assembled when asked for."""
        if name not in _MATRICES or not self.__dict__.get("_matrix_free"):
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            )
        if name == "_integral_load":
            self._integral_load = self._rows_of_unknowns()[1]
        elif name in ("stiffness", "_stiffness_lift", "_wall"):
            self._assemble_rows()
        else:
            self._take_reaction()
        return self.__dict__[name]


def solve_nodal_poisson(
    hierarchy: AMRHierarchy,
    rhs: str,
    *,
    potential: str = "potential",
    faces: Mapping[str, Dirichlet | Neumann] | None = None,
    embedded: Sequence[EmbeddedDirichlet | EmbeddedNeumann] = (),
    backend: str | Backend = "lu",
) -> NodalPoisson:
    r"""Solve $-\nabla^2\phi = \mathrm{rhs}$ once on the nodes of ``hierarchy``.

    ``rhs`` and ``potential`` name node-centered fields; see
    `NodalPoisson` for the conditions and the backends. Returns the
    solver, which can solve again without assembling.
    """
    solver = NodalPoisson(hierarchy, faces=faces, embedded=embedded, backend=backend)
    solver.solve(rhs, potential=potential)
    return solver
