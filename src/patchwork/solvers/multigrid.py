r"""Geometric multigrid over the patches of a hierarchy (`MultigridBackend`).

The composite node spaces of a hierarchy are nested: dropping its finest level
leaves a hierarchy whose leaf cells are unions of the leaf cells of the full
one, and whose continuous, piecewise (bi-, tri-)linear functions (hanging nodes
interpolated) are functions of the full space too. Dropping levels one by one
down to the base level, and then coarsening the base level by two along every
axis while its boxes allow it, gives a sequence of spaces

$$
V_0 \subset V_1 \subset \dots \subset V_L,
$$

each the `CompositeNodes` of a hierarchy (`coarser_hierarchies`). The
interpolation from one to the next evaluates the coarse function at the fine
unknowns (`CompositeNodes.evaluation` after the coarse hanging nodes are
filled), the coarse operators are the Galerkin products $P^\top A P$, so a
variable coefficient, Neumann faces, embedded bodies and the r-z metric need
no stencils of their own: whatever the finest operator is, the coarse ones
are its restrictions. Each level is smoothed by Chebyshev iteration with Jacobi
preconditioning, the coarsest is solved by LU; the V-cycle preconditions
conjugate gradients (GMRES for a non-symmetric operator, with embedded bodies).

A base level that cannot be halved as a hierarchy (an odd number of cells
along an axis) is coarsened on its node lattice instead: every other node and
the last one along each axis, with linear interpolation between them (the last
interval of an odd axis spans one fine cell), as long as the base level has no
refinement and no periodic axis.

On a mapped hierarchy the Chebyshev smoother solves along the lattice lines of a
level when one axis couples much more strongly than the others: the polar metric
of an annulus makes the radial coupling an order of magnitude stronger than the
angular one, which point Jacobi cannot smooth. The lines are the unknowns with the
other lattice coordinates fixed, ordered along the strong axis; their tridiagonal
blocks are solved directly by the smoother's preconditioner (host cycles; the
device cycle keeps point Jacobi). Levels that are not strongly anisotropic, or
have no lattice coordinates, keep point Jacobi.

``smoother="gauss-seidel"`` smooths by multicolour Gauss--Seidel: the unknowns
of a level are split into colours that do not couple (parities of the lattice, red-black
on a seven-point stencil, else independent sets of the operator's graph), swept in
order before the coarse correction and in reverse after it. With a coarsest level of at most
`DENSE_COARSEST` unknowns the whole V-cycle is then one compiled kernel
(``multigrid_vcycle``), each colour in parallel over OpenMP threads
(``num_threads``, by default ``OMP_NUM_THREADS`` or the usable cores) with a result
that does not depend on their number. Its matrices have 4-byte columns and single-precision
values, since reading them from memory is what limits it on several threads, and it only
preconditions; the conjugate gradients (kernel ``csr_cg_step``, on the same threads) are
double. Their cycle has single-precision vectors too, scaled by a power of two, unless the
coefficient jumps too much (`VECTOR_SPREAD`) or the operator is nearly singular
(`VECTOR_GAIN`). GMRES and `VCycle.cycle` keep double vectors: they need a linear cycle.
An operator that differs from the last one only on its diagonal (the reaction of a Newton
step: `NodalPoisson.set_reaction`, `CompositeMultigrid.update_diagonal`) gets its first
coarse operator from a precomputed linear map of the diagonal change, not from a
new Galerkin product.

Mapped patches are supported too: the coarse spaces keep their map and their
patches, shrink the base cells and every patch box together, and coarsen the
strongly coupled map axes first, so the physical cell aspect ratio approaches
one on the coarse grids; an axis shrinks only while the map's kinks remain cell
faces and the patch boxes stay aligned.

A refined patch is a level of the multigrid: the refinement is what the
coarse levels remove first, so the number of iterations does not grow with
the number of refinement levels or with the cell count (`test_multigrid.py`).
The smoother works on all unknowns of a level, also those outside the newest
patch: a level costs the composite mesh's unknowns, not only the patch's.

`NodalPoisson` needs no matrix where its operator is a plain stencil on the patches (the
lumped scheme on a Cartesian mesh in 2D or 3D): `patchwork.solvers.stencil_multigrid` then
runs this multigrid with stencils on every level, and this module's matrices are built only
when something asks for them.

The whole system is on every rank, as with ``"lu"``;
`patchwork.solvers.distributed_multigrid` splits it over the ranks.
"""

from __future__ import annotations

import os
from copy import copy
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg
import scope_profiler as sp
from methodcard import method
from scipy.linalg import lapack

from patchwork._profiling import PROFILE_TAGS
from patchwork.solvers.backends import (
    BACKENDS,
    Backend,
    DeviceOperators,
    LinearSystem,
    one_blas_thread,
)
from patchwork.solvers.device_cycle import DeviceCycle, fits
from patchwork.solvers.reuse import LevelChange
from patchwork.solvers.warm_start import SolutionHistory
from patchwork.spaces.boundaries import Dirichlet
from patchwork.spaces.mass import corner_bits, index_type
from patchwork.spaces.moves import (
    NodeChange,
    columns_of,
    inverse,
    is_identity,
    renumbering,
    rows_with,
    spliced,
    transposed_rows,
)
from patchwork.spaces.nodes import CompositeNodes

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from patchwork.mesh.hierarchy import AMRHierarchy
    from patchwork.solvers.reuse import SystemChange

#: Relative increase of a coarse operator's diagonal at its orphans (`_orphans`): far above
#: round-off, and too small to cost an iteration.
ORPHAN_DIAGONAL = 1.0e-6

#: Stop coarsening the base level once a level has at most this many unknowns.
COARSEST_UNKNOWNS = 1000

#: Power iterations for the largest eigenvalue of the preconditioned operator.
POWER_ITERATIONS = 20

#: Power iterations for the line smoother's largest eigenvalue.
LINE_POWER_ITERATIONS = 12

#: The ratio of the strongest lattice-axis coupling to the next one from which the
#: Chebyshev smoother solves along lines instead of by point Jacobi.
LINE_ANISOTROPY = 40.0

#: A mapped hierarchy is geometrically coarsened only when its strongest axis couples
#: more than this times its weakest, and an axis coarsens when its coupling is at least
#: this fraction of the strongest one: the strong directions coarsen first.
COARSENING_ANISOTROPY = 4.0

#: The largest padding ratio of the line arrays; more ragged levels keep point smoothing.
LINE_PADDING = 4.0

#: Interpolation weights below this are round-off and dropped (`prolongation`).
ROUND_OFF_WEIGHT = 1.0e-12

#: The smoothers of `CompositeMultigrid`.
SMOOTHERS = ("chebyshev", "gauss-seidel")

#: The compiled V-cycle inverts the coarsest operator densely up to this size.
DENSE_COARSEST = 2000

#: The values of the compiled V-cycle's matrices. It only preconditions, so single precision
#: costs no accuracy, and a cycle reads half as much memory (`VCycle._value_type`).
CYCLE_VALUES: type = np.float32

#: Diagonals outside this range keep double values in the compiled V-cycle.
SINGLE_RANGE = (1.0e-30, 1.0e30)

#: Single-precision vectors in the cycle of the conjugate gradients: the diagonals of all
#: levels within this range, and the largest of a level at most this many times its smallest.
#: Each refinement in 3D gives a factor of 2, an r-z mesh that reaches the axis about five times
#: its cells along r, a jump of the coefficient its size: at a jump of
#: 10 they cost no iteration, at 50 at most one, at 100 up to two and at 1000 up to eight.
VECTOR_RANGE = (1.0e-20, 1.0e20)
VECTOR_SPREAD = 50.0

#: And the largest solution of the coarsest level for a right-hand side of ones, times the
#: largest diagonal: at most 2e5 on ordinary meshes of up to 6e5 unknowns, but far more for a
#: nearly singular operator (no flux and a small reaction). From about 1e9 they cost iterations.
VECTOR_GAIN = 1.0e8

#: The threads of the one block the CUDA V-cycle runs in.
CUDA_BLOCK = 256


def _num_threads() -> int:
    """The compiled V-cycle's OpenMP threads: ``OMP_NUM_THREADS``, else the usable cores."""
    value = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    if value.isdigit() and int(value) > 0:
        return int(value)
    affinity = getattr(os, "sched_getaffinity", None)
    return len(affinity(0)) if affinity is not None else os.cpu_count() or 1


#: Whether this process was forked from another one, whose OpenMP threads it does not have.
_FORKED = [False]

if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=lambda: _FORKED.__setitem__(0, True))


def _usable(threads: int) -> int:
    """``threads``, or one in a forked process, where libgomp would wait for them for ever."""
    return 1 if _FORKED[0] else threads


def _blas_limited(threads: int) -> Any:
    """A context that runs BLAS on one thread while the compiled V-cycle uses ``threads``.

    The Krylov loop around the cycle calls BLAS (dot products, norms, GMRES's
    Hessenberg updates); OpenBLAS's threads then spin on the cores the cycle's
    OpenMP threads need, and each slows the other down by an order of magnitude
    (a 513^2 solve with a body on 4 cores: 800 ms against 80). With one cycle
    thread there is nothing to share and BLAS keeps its threads.
    """
    import contextlib

    if threads <= 1:
        return contextlib.nullcontext()
    return one_blas_thread()


def _rebuilt(
    hierarchy: AMRHierarchy,
    base_shape: tuple[int, ...],
    base: list[tuple],
    patches: list[tuple],
    axis_nodes: tuple | None = None,
) -> AMRHierarchy:
    """A hierarchy on the same domain and ranks as ``hierarchy``, without fields.

    ``base`` holds the base boxes and their ranks, ``patches`` the level, box
    and ranks of the finer patches; ``axis_nodes`` the base nodes of graded
    axes (those of ``hierarchy`` by default). The communicators of ``hierarchy``
    are reused, so building it is not collective.
    """
    from patchwork.mesh.hierarchy import AMRHierarchy

    new = AMRHierarchy.__new__(AMRHierarchy)
    new._communicators = hierarchy._communicators
    new.__init__(
        base_shape,
        tuple((lower, upper) for lower, upper in hierarchy.bounds),
        refinement_ratio=hierarchy.refinement_ratio,
        periodic=hierarchy.periodic,
        base_boxes=[box for box, _ in base],
        base_ranks=[ranks for _, ranks in base],
        comm=hierarchy.comm,
        geometry=hierarchy.geometry,
        axis_nodes=hierarchy.axis_nodes if axis_nodes is None else axis_nodes,
        map=hierarchy.map if hierarchy.mapped else None,
    )
    for level, box, ranks in patches:
        new.add_patch(level, box, ranks=ranks)
    return new


def _kinks_on_faces(
    hierarchy: AMRHierarchy, coarse_shape: tuple[int, ...], factors: tuple[int, ...]
) -> bool:
    """Whether every kink of the map along a coarsened axis is a coarse cell face."""
    if not hierarchy.mapped:
        return True
    kinks: tuple = getattr(hierarchy.map, "kinks", ())
    for axis, lines in enumerate(kinks):
        if factors[axis] == 1:
            continue
        lower, upper = hierarchy.bounds[axis]
        for position in lines:
            index = (position - lower) / (upper - lower) * coarse_shape[axis]
            if abs(index - round(index)) > 1.0e-9:
                return False
    return True


def _coarsened(
    hierarchy: AMRHierarchy, factors: tuple[int, ...]
) -> AMRHierarchy | None:
    """The base level of ``hierarchy`` coarsened by ``factors``; ``None`` if not allowed.

    Every coarsened axis divides the cell count, keeps at least two cells, and divides
    every bound of every base box. Boxes that fill the rectangle may have odd bounds
    (a grid split over ranks): the coarse level is then one box. On a mapped hierarchy
    every kink of the map must still be a cell face of the coarser lattice.
    """
    patches = hierarchy.patches_at_level(0)
    shape = hierarchy.base_shape
    if any(
        f != 1 and (n % f or n // f < 2) for n, f in zip(shape, factors, strict=True)
    ):
        return None
    boxes = [patch.box for patch in patches]
    base = [
        (
            tuple(
                (lo // f, hi // f)
                for (lo, hi), f in zip(patch.box, factors, strict=True)
            ),
            patch.ranks,
        )
        for patch in patches
    ]
    if any(
        bound % f
        for box in boxes
        for pair, f in zip(box, factors, strict=True)
        for bound in pair
        if f != 1
    ):
        cells = sum(int(np.prod([hi - lo for lo, hi in box])) for box in boxes)
        if cells != int(np.prod(shape)):
            return None
        base = [
            (
                tuple((0, n // f) for n, f in zip(shape, factors, strict=True)),
                patches[0].ranks,
            )
        ]
    # a graded axis keeps every other base node
    axis_nodes = tuple(
        None if nodes is None else nodes[::f]
        for nodes, f in zip(hierarchy.axis_nodes, factors, strict=True)
    )
    coarse_shape = tuple(n // f for n, f in zip(shape, factors, strict=True))
    if not _kinks_on_faces(hierarchy, coarse_shape, factors):
        return None
    return _rebuilt(hierarchy, coarse_shape, base, [], axis_nodes)


def _map_axis_strengths(hierarchy: AMRHierarchy) -> np.ndarray | None:
    r"""The relative nearest-neighbour coupling of a mapped base level along each axis.

    The finite-volume coupling along an axis is the physical face area over the
    physical node distance, the integral of $\\det(DF)\\,(DF^{-1}DF^{-\\top})_{aa}$
    over a logical cell. Sampled at a few cell centres of the base level, it costs a
    few hundred map evaluations and distinguishes the strong directions of a stretched
    map (the toroidal axis of a torus, the radial axis of an annulus).
    """
    mapping = hierarchy.map
    if mapping is None:
        return None
    shape = np.asarray(hierarchy.base_shape, dtype=int)
    ndim = shape.size
    bounds = hierarchy.bounds
    spans = np.array([upper - lower for lower, upper in bounds], dtype=float)
    spacing = spans / shape
    axes = []
    for axis in range(ndim):
        count = min(int(shape[axis]), 4)
        fractions = (np.linspace(0.0, int(shape[axis]) - 1, count) + 0.5) / int(
            shape[axis]
        )
        axes.append(bounds[axis][0] + fractions * spans[axis])
    grid = np.meshgrid(*axes, indexing="ij")
    points = tuple(np.ravel(part) for part in grid)
    try:
        jacobian = np.asarray(mapping.jacobian(points), dtype=float)
        jacobian = jacobian.reshape(ndim, ndim, -1).transpose(2, 0, 1)
        metric = np.einsum("nai,naj->nij", jacobian, jacobian)
        determinant = np.linalg.det(jacobian)
        inverse = np.linalg.inv(metric)
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return None
    volume = float(np.prod(spacing))
    strengths = np.array(
        [
            np.mean(determinant * inverse[:, axis, axis]) * volume / spacing[axis] ** 2
            for axis in range(ndim)
        ]
    )
    if not np.all(np.isfinite(strengths)) or not strengths.max() > 0.0:
        return None
    return strengths


def _geometrically_coarsened(
    hierarchy: AMRHierarchy, factors: tuple[int, ...]
) -> AMRHierarchy | None:
    """A whole composite hierarchy coarsened by ``factors``, keeping its patches.

    The base cells and every patch box shrink by the same factors along each axis, so
    the refinement levels and their boxes stay aligned; ``None`` when a box does not
    divide or a map kink falls off the coarse lattice.
    """
    shape = hierarchy.base_shape
    if any(
        f != 1 and (n % f or n // f < 2) for n, f in zip(shape, factors, strict=True)
    ):
        return None
    for patch in hierarchy.patches:
        if patch.level == 0:
            continue
        ratio = hierarchy.level_ratio(patch.level)
        if any(
            bound % (f * r)
            for pair, f, r in zip(patch.box, factors, ratio, strict=True)
            for bound in pair
            if f != 1
        ):
            return None
    coarse_shape = tuple(n // f for n, f in zip(shape, factors, strict=True))
    if not _kinks_on_faces(hierarchy, coarse_shape, factors):
        return None

    def divided(box: Any) -> Any:
        return tuple(
            (lo // f, hi // f) for (lo, hi), f in zip(box, factors, strict=True)
        )

    base = [
        (divided(patch.box), patch.ranks) for patch in hierarchy.patches_at_level(0)
    ]
    patches = [
        (patch.level, divided(patch.box), patch.ranks)
        for patch in hierarchy.patches
        if patch.level > 0
    ]
    axis_nodes = tuple(
        None if nodes is None else nodes[::f]
        for nodes, f in zip(hierarchy.axis_nodes, factors, strict=True)
    )
    return _rebuilt(hierarchy, coarse_shape, base, patches, axis_nodes)


def _node_estimate(hierarchy: AMRHierarchy) -> int:
    """A rough count of the nodes of a hierarchy: its base nodes and its patches' nodes."""
    count = int(np.prod([n + 1 for n in hierarchy.base_shape]))
    return count + sum(
        int(np.prod(patch.node_shape)) for patch in hierarchy.patches if patch.level > 0
    )


def _geometric_coarser_hierarchies(
    hierarchy: AMRHierarchy, unknowns: int
) -> list[AMRHierarchy] | None:
    """The whole mapped hierarchy coarsened anisotropically, keeping its patches.

    Coarsens the strongly coupled axes first while the map stretches the domain, so
    the physical cell aspect ratio approaches one on the coarse grids and a point
    smoother works there. Isotropic maps keep the level-dropping sequence; ``None``
    if the hierarchy is not mapped or cannot coarsen.
    """
    if not hierarchy.mapped:
        return None
    strengths = _map_axis_strengths(hierarchy)
    if strengths is None:
        return None
    if strengths.max() <= COARSENING_ANISOTROPY * strengths.min():
        return None
    ndim = len(strengths)
    result: list[AMRHierarchy] = []
    current = hierarchy
    while _node_estimate(current) > unknowns:
        strong = strengths >= strengths.max() / COARSENING_ANISOTROPY
        if not strong.any():
            strong[:] = True
        factors = tuple(2 if flag else 1 for flag in strong)
        coarser = _geometrically_coarsened(current, factors)
        if coarser is None and not all(factor == 2 for factor in factors):
            factors = (2,) * ndim
            coarser = _geometrically_coarsened(current, factors)
        if coarser is None:
            break
        for axis in range(ndim):
            if factors[axis] == 2:
                strengths[axis] /= 2.0
                for other in range(ndim):
                    if other != axis:
                        strengths[other] *= 2.0
        result.append(coarser)
        current = coarser
    return result or None


def without_finest(hierarchy: AMRHierarchy, top: int) -> AMRHierarchy:
    """``hierarchy`` without its levels above ``top``."""
    base = [(patch.box, patch.ranks) for patch in hierarchy.patches_at_level(0)]
    patches = [
        (patch.level, patch.box, patch.ranks)
        for patch in hierarchy.patches
        if 0 < patch.level <= top
    ]
    return _rebuilt(hierarchy, hierarchy.base_shape, base, patches)


def coarser_hierarchies(
    hierarchy: AMRHierarchy, unknowns: int = COARSEST_UNKNOWNS
) -> list[AMRHierarchy]:
    """The hierarchies of the coarse spaces of the multigrid, from the finest down.

    First ``hierarchy`` without its finest level, then without the next, down
    to its base level; then the base level coarsened by two (`_coarsened`)
    while it has more than ``unknowns`` nodes and its boxes allow it.
    ``hierarchy`` itself is not in the list.
    """
    result = [
        without_finest(hierarchy, top) for top in range(hierarchy.max_level - 1, -1, -1)
    ]
    current = result[-1] if result else hierarchy
    while int(np.prod([n + 1 for n in current.base_shape])) > unknowns:
        coarser = _coarsened(current, (2,) * len(current.base_shape))
        if coarser is None:
            break
        result.append(coarser)
        current = coarser
    return result


def multigrid_hierarchies(
    hierarchy: AMRHierarchy, unknowns: int = COARSEST_UNKNOWNS
) -> list[AMRHierarchy]:
    """The coarse spaces of the nodal multigrid.

    A stretched mapped hierarchy is coarsened geometrically with its patches kept
    (`_geometric_coarser_hierarchies`); others use `coarser_hierarchies`.
    """
    geometric = _geometric_coarser_hierarchies(hierarchy, unknowns)
    if geometric is not None:
        return geometric
    return coarser_hierarchies(hierarchy, unknowns)


def _unknowns(nodes: CompositeNodes, system: LinearSystem) -> np.ndarray:
    """The unknowns of a coarse space: neither hanging nor on a Dirichlet face of ``system``."""
    keep = ~nodes.hanging
    for face, condition in system.faces.items():
        if isinstance(condition, Dirichlet):
            keep[nodes.face_nodes(face)] = False
    return np.nonzero(keep)[0]


def _logical_evaluation(
    nodes: CompositeNodes, points: np.ndarray, columns: np.ndarray | None = None
) -> sparse.csr_matrix:
    """``nodes.evaluation`` of logical ``points`` ``(ndim, k)``, without inverting a map.

    ``columns`` keeps only those node columns, numbered in that order.
    """
    leaf, fraction, inside = nodes.point_cells(points, logical=True)
    corners, weights = nodes._corner_weights(leaf, fraction, inside)
    if columns is None:
        keep = weights != 0.0
        target = corners
        width = nodes.num_nodes
    else:
        place = np.full(nodes.num_nodes, -1, dtype=np.int64)
        place[columns] = np.arange(columns.size, dtype=np.int64)
        target = place[corners]
        keep = (weights != 0.0) & (target >= 0)
        width = columns.size
    indptr = np.zeros(points.shape[1] + 1, dtype=np.int64)
    np.cumsum(keep.sum(axis=1), out=indptr[1:])
    integer = index_type(max(width, points.shape[1], int(indptr[-1])))
    matrix = sparse.csr_matrix(
        (weights[keep], target[keep].astype(integer), indptr.astype(integer)),
        shape=(points.shape[1], width),
    )
    matrix.sum_duplicates()
    return matrix


def _mapped_keys(lattice: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """One integer per lattice point of a mapped grid, ordered as the grid."""
    keys = np.zeros(lattice.shape[0], dtype=np.int64)
    for axis in range(lattice.shape[1]):
        keys = keys * int(shape[axis]) + lattice[:, axis]
    return keys


def _uniform_mapped_prolongation(
    coarse: CompositeNodes,
    coarse_unknowns: np.ndarray,
    fine: CompositeNodes,
    fine_unknowns: np.ndarray,
    scale: np.ndarray,
) -> sparse.csr_matrix | None:
    """The mapped prolongation of two full uniform nested node lattices.

    Every fine unknown is at a logical lattice point ``lattice / scale`` of the
    coarse uniform grid, so its multilinear weights come from integer division
    rather than from `point_cells`. ``None`` if either node set is not the full
    lattice rectangle (refined patches or gaps).
    """
    cshape = np.where(coarse._periodic, coarse._cells, coarse._cells + 1)
    cshape = np.asarray(cshape, dtype=np.int64)
    fshape = np.where(fine._periodic, fine._cells, fine._cells + 1)
    fshape = np.asarray(fshape, dtype=np.int64)
    if (
        int(cshape.prod(dtype=np.int64)) != coarse.num_nodes
        or int(fshape.prod(dtype=np.int64)) != fine.num_nodes
    ):
        return None
    ndim = fine.ndim
    lattice = np.asarray(fine.lattice[fine_unknowns], dtype=np.int64)
    quot = lattice // scale
    rem = lattice % scale
    for axis in range(ndim):
        if not fine._periodic[axis]:
            coarse_cells = int(np.asarray(coarse._cells)[axis])
            over = quot[:, axis] == coarse_cells
            if over.any():
                quot[over, axis] -= 1
                rem[over, axis] = scale[axis]
    fraction = rem / scale[None, :]
    bits = corner_bits(ndim).astype(np.int64)
    count = lattice.shape[0]
    width = coarse_unknowns.size
    place = np.full(coarse.num_nodes, -1, dtype=np.int64)
    place[coarse_unknowns] = np.arange(width, dtype=np.int64)
    corners_per = 1 << ndim
    weights = np.empty((count, corners_per))
    columns = np.empty((count, corners_per), dtype=np.int64)
    for b in range(corners_per):
        weight = np.ones(count)
        flat = np.zeros(count, dtype=np.int64)
        for axis in range(ndim):
            high = int(bits[b, axis])
            index = quot[:, axis] + high
            if coarse._periodic[axis]:
                cells = int(np.asarray(coarse._cells)[axis])
                index = np.where(index >= cells, index - cells, index)
            flat = flat * int(cshape[axis]) + index
            weight *= fraction[:, axis] if high else 1.0 - fraction[:, axis]
        weights[:, b] = weight
        columns[:, b] = place[flat]
    keep = (weights != 0.0) & (columns >= 0)
    indptr = np.zeros(count + 1, dtype=np.int64)
    np.cumsum(keep.sum(axis=1), out=indptr[1:])
    integer = index_type(max(width, count, int(indptr[-1])))
    matrix = sparse.csr_matrix(
        (weights[keep], columns[keep].astype(integer), indptr.astype(integer)),
        shape=(count, width),
    )
    matrix.sum_duplicates()
    return matrix


def _mapped_prolongation(
    coarse: CompositeNodes,
    coarse_unknowns: np.ndarray,
    fine: CompositeNodes,
    fine_unknowns: np.ndarray,
    filled: sparse.csr_matrix | None,
) -> sparse.csr_matrix:
    """`prolongation` on a mapped hierarchy: shared nodes keep their value.

    A fine unknown at a coarse unknown is that coarse unknown alone; only the
    other fine unknowns are evaluated at their logical positions. Falls back to
    evaluating every fine unknown if the lattices are not nested on the same grid.
    ``filled`` is ``None`` when the coarse reduction is the identity (no hanging
    nodes), so only the coarse unknowns are evaluated.
    """

    def at_rows(rows: np.ndarray | None) -> sparse.csr_matrix:
        chosen = fine_unknowns if rows is None else fine_unknowns[rows]
        logical = (
            fine._origin[:, None] + fine.lattice[chosen].T * fine._spacing[:, None]
        )
        if filled is None:
            return _logical_evaluation(coarse, logical, coarse_unknowns)
        return sparse.csr_matrix(_logical_evaluation(coarse, logical) @ filled)

    if filled is not None and 2 * coarse_unknowns.size < fine_unknowns.size:
        return at_rows(None)
    steps = coarse._spacing / fine._spacing
    whole = np.rint(steps)
    scale = whole.astype(np.int64)
    shape = np.asarray(fine._cells, dtype=np.int64) + 1
    nested = bool(
        np.all(np.abs(steps - whole) < 1.0e-9)
        and np.all(whole > 0.0)
        and np.array_equal(np.asarray(coarse._cells) * scale, fine._cells)
        and np.array_equal(coarse._origin, fine._origin)
        and int(shape.prod(dtype=np.int64)) < (1 << 62)
    )
    if nested and filled is None:
        uniform = _uniform_mapped_prolongation(
            coarse, coarse_unknowns, fine, fine_unknowns, scale
        )
        if uniform is not None:
            return uniform
    if 2 * coarse_unknowns.size < fine_unknowns.size or not nested:
        return at_rows(None)
    fine_keys = _mapped_keys(fine.lattice[fine_unknowns], shape)
    coarse_keys = _mapped_keys(coarse.lattice[coarse_unknowns] * scale, shape)
    ordered = bool(coarse_keys.size < 2 or (np.diff(coarse_keys) > 0).all())
    if ordered:
        columns = np.arange(coarse_unknowns.size)
        sorted_keys = coarse_keys
    else:
        columns = np.argsort(coarse_keys)
        sorted_keys = coarse_keys[columns]
    position = np.searchsorted(sorted_keys, fine_keys)
    within = position < sorted_keys.size
    match = np.zeros(fine_keys.size, dtype=bool)
    match[within] = sorted_keys[position[within]] == fine_keys[within]
    matched_columns = columns[position[match]]
    rows = [np.flatnonzero(match)]
    indices = [matched_columns.astype(np.int64)]
    data = [np.ones(int(match.sum()))]
    unmatched = np.flatnonzero(~match)
    if unmatched.size:
        rest = at_rows(unmatched)
        rest.sort_indices()
        counts = np.diff(rest.indptr)
        rows.append(np.repeat(unmatched, counts))
        indices.append(rest.indices.astype(np.int64))
        data.append(rest.data)
    return sparse.csr_matrix(
        (
            np.concatenate(data),
            (np.concatenate(rows), np.concatenate(indices)),
        ),
        shape=(fine_unknowns.size, coarse_unknowns.size),
    )


def _prolongation_with(
    coarse: CompositeNodes,
    coarse_unknowns: np.ndarray,
    fine: CompositeNodes,
    fine_unknowns: np.ndarray,
    filled: sparse.csr_matrix | None,
) -> sparse.csr_matrix:
    """The prolongation matrix from the coarse function ``filled``."""
    if fine.mapped and coarse.mapped and fine.hierarchy.map is coarse.hierarchy.map:
        return _mapped_prolongation(
            coarse, coarse_unknowns, fine, fine_unknowns, filled
        )
    assert filled is not None
    points = fine.coordinates[fine_unknowns].T
    return sparse.csr_matrix(coarse.evaluation(points) @ filled)


def prolongation(
    coarse: CompositeNodes,
    coarse_unknowns: np.ndarray,
    fine: CompositeNodes,
    fine_unknowns: np.ndarray,
    filled: sparse.csr_matrix | None = None,
) -> sparse.csr_matrix:
    """The interpolation from the coarse space's unknowns to the fine one's.

    The coarse function (hanging nodes filled by its `CompositeNodes.reduction`,
    prescribed nodes zero) evaluated at the fine unknowns:
    ``(fine unknowns, coarse unknowns)``. ``filled`` is
    ``coarse.reduction[:, coarse_unknowns]``, for callers that take the rows in parts.
    On a mapped hierarchy the fine unknowns' logical positions are their lattice
    positions, so no map is inverted.
    """
    mapped = (
        fine.mapped and coarse.mapped and fine.hierarchy.map is coarse.hierarchy.map
    )
    if filled is None and mapped and not coarse.hanging.any():
        matrix = _prolongation_with(coarse, coarse_unknowns, fine, fine_unknowns, None)
    else:
        if filled is None:
            filled = coarse.reduction[:, coarse_unknowns]
        matrix = _prolongation_with(
            coarse, coarse_unknowns, fine, fine_unknowns, filled
        )
    # the round-off weights of a fine node on a coarse one would widen the stencils
    matrix.data[np.abs(matrix.data) < ROUND_OFF_WEIGHT] = 0.0
    matrix.eliminate_zeros()
    return matrix


def _linear_1d(n: int) -> sparse.csr_matrix:
    """Linear interpolation from every other of ``n`` nodes (and the last) to all ``n``.

    The coarse nodes are the even ones and, when ``n - 1`` is odd, the last one,
    whose interval then spans a single fine cell: ``(n, coarse nodes)``. Two
    nodes are not coarsened (the identity).
    """
    if n <= 2:
        return sparse.csr_matrix(sparse.identity(n))
    coarse = np.arange(0, n, 2)
    if coarse[-1] != n - 1:
        coarse = np.append(coarse, n - 1)
    fine = np.arange(n)
    right = np.clip(np.searchsorted(coarse, fine, side="right"), 1, coarse.size - 1)
    left = right - 1
    weight = (fine - coarse[left]) / (coarse[right] - coarse[left])
    rows = np.concatenate([fine, fine])
    columns = np.concatenate([left, right])
    values = np.concatenate([1.0 - weight, weight])
    matrix = sparse.csr_matrix((values, (rows, columns)), shape=(n, coarse.size))
    matrix.eliminate_zeros()
    return matrix


def _lattice_prolongations(
    shape: tuple[int, ...],
    fine_unknowns: np.ndarray,
    system: LinearSystem,
    unknowns: int,
) -> tuple[list[sparse.csr_matrix], list[np.ndarray]]:
    """Interpolations coarsening a structured node lattice, from ``shape`` down.

    For base levels that `_halved` cannot coarsen (an odd number of cells): the
    tensor product of `_linear_1d` along every axis, from the unknowns
    ``fine_unknowns`` (flat C-order indices into ``shape``) to the coarse nodes
    neither on a Dirichlet face of ``system`` nor without a fine unknown to
    interpolate to (inside a body). Stops once a level has at most ``unknowns``
    nodes or no axis shrinks. Returns the interpolations, the finest first, and the
    lattice coordinates of each coarse level's unknowns.
    """
    from patchwork.spaces.boundaries import faces_of

    result = []
    coordinates: list[np.ndarray] = []
    shape = tuple(int(n) for n in shape)
    while int(np.prod(shape)) > unknowns:
        factors = [_linear_1d(n) for n in shape]
        coarse_shape = tuple(int(np.shape(f)[1]) for f in factors)
        if coarse_shape == shape:
            break
        full = factors[0]
        for factor in factors[1:]:
            full = sparse.kron(full, factor, format="csr")
        keep = np.ones(coarse_shape, dtype=bool)
        for face, (axis, side) in faces_of(len(shape)).items():
            if isinstance(system.faces.get(face), Dirichlet):
                index: list[Any] = [slice(None)] * len(shape)
                index[axis] = 0 if side == 0 else -1
                keep[tuple(index)] = False
        matrix = sparse.csr_matrix(full[fine_unknowns][:, np.flatnonzero(keep)])
        matrix.eliminate_zeros()
        used = np.flatnonzero(np.diff(matrix.tocsc().indptr))
        coarse_unknowns = np.flatnonzero(keep)[used]
        if not coarse_unknowns.size:
            break
        result.append(sparse.csr_matrix(matrix[:, used]))
        coordinates.append(
            np.column_stack(np.unravel_index(coarse_unknowns, coarse_shape))
        )
        shape, fine_unknowns = coarse_shape, coarse_unknowns
    return result, coordinates


def _concatenated(
    structures: Sequence[tuple[np.ndarray, np.ndarray]],
    values: Iterable[np.ndarray],
    index: type = np.int64,
    kind: type = np.float64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """CSR matrices one after the other, for the ``multigrid_vcycle`` kernel.

    ``structures`` holds each matrix's row pointers and columns, ``values`` its
    values, one matrix at a time (a generator keeps a single matrix's values
    besides the result). Returns the row pointers (absolute positions), the
    start of each matrix's pointers, the columns (of type ``index``) and the values
    (of type ``kind``).
    """
    rows = sum(int(pointer.size) for pointer, _ in structures)
    entries = sum(int(pointer[-1]) for pointer, _ in structures)
    pointers = np.empty(rows, dtype=np.int64)
    starts = np.empty(len(structures), dtype=np.int64)
    columns = np.empty(entries, dtype=index)
    data = np.empty(entries, dtype=kind)
    row = position = 0
    for k, ((pointer, column), value) in enumerate(
        zip(structures, values, strict=True)
    ):
        size = int(pointer[-1])
        pointers[row : row + pointer.size] = pointer
        pointers[row : row + pointer.size] += position
        columns[position : position + size] = column[:size]
        data[position : position + size] = value[:size]
        starts[k] = row
        row += int(pointer.size)
        position += size
    return pointers, starts, columns, data


def _csr_parts(
    matrices: Sequence[sparse.csr_matrix],
) -> tuple[list[tuple[np.ndarray, np.ndarray]], Iterator[np.ndarray]]:
    """The structures and the values of CSR matrices, as `_concatenated` takes them."""
    return [(m.indptr, m.indices) for m in matrices], (m.data for m in matrices)


def _galerkin_of_diagonal(
    interpolation: sparse.csr_matrix,
    coarse: sparse.csr_matrix,
    left: sparse.csr_matrix | None = None,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """The map from a diagonal ``d`` of the fine operator to ``P^T diag(d) P``.

    Returns ``coarse`` on a pattern that holds ``P^T diag(d) P`` for every ``d``
    (with explicit zeros), and the matrix that maps ``d`` to that product's values
    on the pattern: ``sum_i P[i, a] d_i P[i, b]`` at the position of ``(a, b)``.
    With ``left`` (``Q``) the product is ``Q^T diag(d) P``, ``coarse`` holding its
    rows: some rows of the whole one when ``Q`` is some columns of ``P``.
    """
    p = sparse.csr_matrix(interpolation)
    p.sum_duplicates()
    q = p if left is None else sparse.csr_matrix(left)
    q.sum_duplicates()
    fine, size = np.shape(p)
    rows_of_coarse = int(np.shape(coarse)[0])
    rows = np.repeat(np.arange(fine), np.diff(q.indptr))
    per_entry = np.diff(p.indptr)[rows]
    first = np.repeat(np.arange(q.nnz), per_entry)
    row_of = rows[first]
    group = np.arange(first.size) - np.repeat(
        np.cumsum(per_entry) - per_entry, per_entry
    )
    second = p.indptr[row_of] + group
    pair_keys = q.indices[first].astype(np.int64) * size + p.indices[second]
    coarse = sparse.csr_matrix(coarse)
    coarse.sum_duplicates()
    coarse_rows = np.repeat(np.arange(rows_of_coarse), np.diff(coarse.indptr))
    coarse_keys = coarse_rows.astype(np.int64) * size + coarse.indices
    # `coarse` is sorted, and as a Galerkin product it nearly always holds every pair:
    # look them up there instead of sorting them all
    positions = np.searchsorted(coarse_keys, pair_keys)
    held = np.zeros(pair_keys.size, dtype=bool)
    inside = positions < coarse_keys.size
    held[inside] = coarse_keys[positions[inside]] == pair_keys[inside]
    if held.all():
        pattern = coarse
        entries = coarse_keys.size
    else:
        keys = np.union1d(coarse_keys, pair_keys[~held])
        values = np.zeros(keys.size)
        values[np.searchsorted(keys, coarse_keys)] = coarse.data
        indptr = np.concatenate(
            [[0], np.cumsum(np.bincount(keys // size, minlength=rows_of_coarse))]
        )
        pattern = sparse.csr_matrix(
            (values, (keys % size).astype(np.int64), indptr),
            shape=(rows_of_coarse, size),
        )
        positions = np.searchsorted(keys, pair_keys)
        entries = keys.size
    mapping = sparse.csr_matrix(
        (q.data[first] * p.data[second], (positions, row_of)),
        shape=(entries, fine),
    )
    return pattern, mapping


def _colour_groups(
    matrix: sparse.csr_matrix, coordinates: np.ndarray | None = None
) -> list[np.ndarray]:
    """The rows of ``matrix`` in colours that do not couple (for Gauss--Seidel).

    With the lattice ``coordinates`` of the rows, the parity colourings come
    first: red-black (the sum of the coordinates) and then one colour per parity
    of every coordinate, the first that leaves no two coupled rows in one colour.
    They keep the rows of a colour in lattice order, close in memory. Otherwise each colour is a maximal independent set of the remaining rows in the
    graph of ``matrix + matrix^T``: rows whose (fixed, pseudo-random) weight is
    the largest among their remaining neighbours join it, round after round,
    until no row next to none of the colour is left (Jones and Plassmann's
    method, vectorised). Returns the rows of each colour, in increasing order.
    """
    size = int(np.shape(matrix)[0])
    graph = sparse.csr_matrix(abs(matrix) + abs(matrix.T))
    graph.setdiag(0.0)
    graph.eliminate_zeros()
    graph.sort_indices()
    indptr, indices = graph.indptr, graph.indices
    if coordinates is not None and len(coordinates) == size:
        lattice = np.asarray(coordinates, dtype=np.int64) % 2
        rows = np.repeat(np.arange(size), np.diff(indptr))
        weights = 2 ** np.arange(lattice.shape[1])
        for colour in (lattice.sum(axis=1) % 2, lattice @ weights):
            if not np.any(colour[rows] == colour[indices]):
                return [
                    g
                    for g in (np.flatnonzero(colour == c) for c in np.unique(colour))
                    if g.size
                ]
    weights = 1.0 + np.random.default_rng(0).random(size)
    remaining = np.ones(size, dtype=bool)
    nonempty = np.diff(indptr) > 0
    starts = indptr[:-1][nonempty]
    groups = []
    while remaining.any():
        candidate = remaining.copy()
        colour = np.zeros(size, dtype=bool)
        while candidate.any():
            active = np.where(candidate, weights, 0.0)
            largest = np.zeros(size)
            if indices.size:
                largest[nonempty] = np.maximum.reduceat(active[indices], starts)
            chosen = candidate & (active > largest)
            colour |= chosen
            touched = np.zeros(size, dtype=bool)
            if indices.size:
                hits = np.zeros(size)
                hits[nonempty] = np.add.reduceat(chosen[indices].astype(float), starts)
                touched = hits > 0
            candidate &= ~chosen & ~touched
        groups.append(np.flatnonzero(colour))
        remaining &= ~colour
    return groups


def _colour_bounds(groups: list[list[np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """The colour ranges of the levels, numbered colour by colour, for the kernel.

    Returns the bounds of the colours within their level (one more than the colours
    per level) and where each level's bounds begin (one more than the levels).
    """
    starts: list[int] = []
    levels = [0]
    for level in groups:
        starts.extend(int(b) for b in np.cumsum([0, *(g.size for g in level)]))
        levels.append(len(starts))
    return np.asarray(starts, dtype=np.int64), np.asarray(levels, dtype=np.int64)


def _renumbered(
    matrix: sparse.csr_matrix, order: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``matrix[order][:, order]``'s pattern and where its values come from.

    Returns the row pointers, the columns and the positions in ``matrix.data`` of
    the renumbered matrix's values, so that a matrix of the same pattern is
    renumbered by indexing its values.
    """
    positions = sparse.csr_matrix(
        (np.arange(1.0, matrix.nnz + 1.0), matrix.indices, matrix.indptr),
        shape=matrix.shape,
    )
    renumbered = sparse.csr_matrix(positions[order][:, order])
    renumbered.sort_indices()
    source = np.rint(renumbered.data).astype(index_type(matrix.nnz)) - 1
    return (
        renumbered.indptr,
        renumbered.indices,
        source,
    )


def _unit_diagonal_where_empty(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    """``matrix`` with a one on the diagonal of its rows without a diagonal entry."""
    empty = matrix.diagonal() == 0.0
    if not empty.any():
        return matrix
    return sparse.csr_matrix(matrix + sparse.diags(empty.astype(float)))


def _orphans(interpolation: sparse.csr_matrix) -> np.ndarray:
    """The coarse nodes that are no fine unknown themselves, as a mask.

    A coarse node is normally also a fine unknown, which takes its value alone (weight
    one). Inside a body it is not: at most fine unknowns around it take a share of its
    value. Two orphans can reach the same single fine unknown; their columns of
    ``interpolation`` are then multiples of each other and ``P^T A P`` is singular. Only
    columns of orphans can depend on each other.
    """
    result = np.ones(np.shape(interpolation)[1], dtype=bool)
    alone = interpolation.data > 1.0 - ROUND_OFF_WEIGHT
    result[interpolation.indices[alone]] = False
    return result


def _regular_at(matrix: sparse.csr_matrix, orphans: np.ndarray) -> sparse.csr_matrix:
    """The coarse operator ``matrix`` with a slightly larger diagonal at its ``orphans``.

    It picks one of the coarse functions that interpolate to the same fine one; the
    correction on the fine level does not depend on which.
    """
    if not orphans.any():
        return matrix
    return sparse.csr_matrix(
        matrix
        + sparse.diags(np.where(orphans, ORPHAN_DIAGONAL * matrix.diagonal(), 0.0))
    )


def _galerkin(
    interpolation: sparse.csr_matrix, operator: sparse.csr_matrix, nodal: bool
) -> sparse.csr_matrix:
    """The coarse operator ``P^T A P``, with a one on the diagonal of its empty rows.

    ``nodal``: the unknowns are values at nodes, and their `_orphans` are kept regular.
    """
    coarse = _unit_diagonal_where_empty(
        sparse.csr_matrix(interpolation.T @ operator @ interpolation)
    )
    return _regular_at(coarse, _orphans(interpolation)) if nodal else coarse


def _largest_eigenvalue(
    matrix: sparse.csr_matrix,
    apply: Any,
    seed: int,
    iterations: int = POWER_ITERATIONS,
) -> float:
    """The largest eigenvalue of ``apply A``, by ``iterations`` from a random vector."""
    vector = np.random.default_rng(seed).standard_normal(np.shape(matrix)[0])
    largest = 1.0
    for _ in range(iterations):
        vector /= np.linalg.norm(vector)
        vector = apply(matrix @ vector)
        largest = float(np.linalg.norm(vector))
    return largest


def _interval(largest: float) -> tuple[float, float]:
    """PETSc's default interval for a Chebyshev smoother: [0.1, 1.1] x the estimate."""
    return 0.1 * largest, 1.1 * largest


def _lattice_keys(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``coords`` shifted to zero and the strides that encode one lattice point in int64."""
    low = coords.min(axis=0)
    # two spare radix slots per axis: stepping one axis by one lands outside the
    # existing points rather than wrapping into the next axis's digits
    span = coords.max(axis=0) - low + 3
    ndim = coords.shape[1]
    strides = np.ones(ndim, dtype=np.int64)
    total = 1
    for axis in range(ndim - 1, -1, -1):
        strides[axis] = total
        total *= int(span[axis])
        if total > (1 << 62):
            total = -1
            break
    if total < 0:
        raise OverflowError
    return coords - low, strides


def _line_axis(matrix: sparse.csr_matrix, coordinates: np.ndarray) -> int | None:
    """The lattice axis whose nearest-neighbour coupling dominates, if strongly anisotropic.

    ``coordinates`` are the integer lattice points of the operator's rows. A level is
    anisotropic when the sum of the nearest-neighbour couplings along one axis is at
    least `LINE_ANISOTROPY` times that along every other axis. ``None`` for isotropic
    or unstructured levels.
    """
    coords = np.asarray(coordinates, dtype=np.int64)
    size, ndim = coords.shape if coords.ndim == 2 else (0, 0)
    if ndim < 2 or size != int(np.shape(matrix)[0]):
        return None
    low = coords.min(axis=0)
    shifted = coords - low
    span = coords.max(axis=0) - low + 1
    volume = int(np.prod(span, dtype=np.int64))
    strengths = []
    if 0 < volume <= min(max(64 * size, 1 << 20), 4_000_000):
        strides = np.ones(ndim, dtype=np.int64)
        for axis in range(ndim - 2, -1, -1):
            strides[axis] = strides[axis + 1] * span[axis + 1]
        flat = shifted @ strides
        lookup = np.full(volume, -1, dtype=np.int32)
        lookup[flat] = np.arange(size, dtype=np.int32)
        for axis in range(ndim):
            within = shifted[:, axis] + 1 < span[axis]
            rows = np.flatnonzero(within)
            columns = lookup[flat[rows] + strides[axis]].astype(np.int64)
            inside = columns >= 0
            rows = rows[inside]
            columns = columns[inside]
            values = (
                np.asarray(matrix[rows, columns]).ravel() if rows.size else np.zeros(0)
            )
            strengths.append(float(np.abs(values).sum()))
    else:
        try:
            shifted, strides = _lattice_keys(coords)
        except OverflowError:
            return None
        keys = shifted @ strides
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        for axis in range(ndim):
            neighbours = keys + strides[axis]
            position = np.searchsorted(sorted_keys, neighbours)
            within = position < size
            rows = np.flatnonzero(within)
            if rows.size:
                inside = sorted_keys[position[within]] == neighbours[within]
                rows = rows[inside]
                columns = order[position[within][inside]]
            else:
                columns = np.zeros(0, dtype=np.int64)
            values = (
                np.asarray(matrix[rows, columns]).ravel() if rows.size else np.zeros(0)
            )
            strengths.append(float(np.abs(values).sum()))
    strongest = int(np.argmax(strengths))
    rest = strengths[:strongest] + strengths[strongest + 1 :]
    other = max(rest)
    if strengths[strongest] <= 0.0:
        return None
    if other > 0.0 and strengths[strongest] < LINE_ANISOTROPY * other:
        return None
    return strongest


class _Lines:
    """Direct tridiagonal solves along the lattice lines of one level.

    Every line holds the unknowns with the same other lattice coordinates, ordered
    along ``axis``. Renumbered line by line their blocks form one tridiagonal
    matrix (zero between lines), which LAPACK factors and solves in linear time.
    """

    def __init__(
        self,
        axis: int,
        index: np.ndarray,
        selection: np.ndarray,
        lower: np.ndarray,
        diagonal: np.ndarray,
        upper: np.ndarray,
    ) -> None:
        """Factor the tridiagonal matrix of the lines."""
        self.axis = axis
        self.index = index
        self.size = int(selection.size)
        self.selection = selection
        self.rows, self.length = index.shape
        factor = lapack.dgttrf(lower, diagonal, upper)  # pyright: ignore[reportAttributeAccessIssue]
        if factor[-1] != 0:
            raise np.linalg.LinAlgError("singular tridiagonal line block")
        self._factor = factor[:5]

    @classmethod
    def of(
        cls, matrix: sparse.csr_matrix, coordinates: np.ndarray, axis: int
    ) -> _Lines | None:
        """The lines of ``matrix`` along ``axis``, or ``None`` if too ragged."""
        coords = np.asarray(coordinates, dtype=np.int64)
        size = int(np.shape(matrix)[0])
        if coords.ndim != 2 or coords.shape[0] != size or size < 2:
            return None
        try:
            shifted, strides = _lattice_keys(coords)
        except OverflowError:
            return None
        other = [a for a in range(coords.shape[1]) if a != axis]
        line_key = shifted[:, other] @ strides[other]
        along = shifted[:, axis]
        order = np.lexsort((along, line_key))
        line_sorted = line_key[order]
        boundary = np.ones(size, dtype=bool)
        boundary[1:] = line_sorted[1:] != line_sorted[:-1]
        starts = np.flatnonzero(boundary)
        counts = np.diff(np.concatenate((starts, [size])))
        rows = starts.size
        length = int(counts.max()) if rows else 0
        if rows == 0 or rows * length > LINE_PADDING * size:
            return None
        line_of = np.repeat(np.arange(rows), counts)
        position = np.arange(size) - np.repeat(starts, counts)
        index = np.full((rows, length), -1, dtype=np.int64)
        index[line_of, position] = order
        valid = index >= 0
        selection = index[valid]
        diagonal = matrix.diagonal()[selection]
        if not np.all(np.isfinite(diagonal)) or np.any(diagonal <= 0.0):
            return None
        places = np.empty(size, dtype=np.int64)
        places[selection] = np.arange(size)
        left = index[:, :-1]
        right = index[:, 1:]
        together = (left >= 0) & (right >= 0)
        lower = np.zeros(size - 1)
        upper = np.zeros(size - 1)
        if together.any():
            rows_of = left[together]
            columns_of = right[together]
            at = places[rows_of]
            upper[at] = np.asarray(matrix[rows_of, columns_of]).ravel()
            lower[at] = np.asarray(matrix[columns_of, rows_of]).ravel()
        if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
            return None
        try:
            return cls(axis, index, selection, lower, diagonal, upper)
        except np.linalg.LinAlgError:
            return None

    def apply(self, vector: np.ndarray) -> np.ndarray:
        """``vector`` solved by the tridiagonal blocks of the lines."""
        result = np.empty(self.size)
        values = np.asarray(vector[self.selection], dtype=float)
        result[self.selection] = lapack.dgttrs(  # pyright: ignore[reportAttributeAccessIssue]
            *self._factor, values
        )[0]
        return result


def _chebyshev_smooth(
    matrix: sparse.csr_matrix,
    apply: Any,
    lower: float,
    upper: float,
    steps: int,
    x: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """``steps`` Chebyshev iterations on ``A x = b`` from ``x`` with ``apply`` as M^-1."""
    theta = 0.5 * (upper + lower)
    delta = 0.5 * (upper - lower)
    sigma = theta / delta
    rho = 1.0 / sigma
    residual = b - matrix @ x
    step = apply(residual) / theta
    for k in range(steps):
        x = x + step
        if k == steps - 1:
            break
        residual = residual - matrix @ step
        rho_next = 1.0 / (2.0 * sigma - rho)
        step = rho_next * rho * step + 2.0 * rho_next / delta * apply(residual)
        rho = rho_next
    return x


class _Level:
    """One level of the V-cycle: its operator and its smoother.

    Chebyshev iteration with Jacobi preconditioning (or a line preconditioner along
    the strongly coupled lattice axis, `_Lines`), else multicolour Gauss--Seidel over
    the rows ``groups`` of each colour (`_colour_groups`): forward through the
    colours, or backward.
    """

    def __init__(
        self,
        matrix: sparse.csr_matrix,
        steps: int,
        seed: int,
        estimate: bool = True,
        groups: list[np.ndarray] | None = None,
        bounds: tuple[float, float] | None = None,
        coordinates: np.ndarray | None = None,
    ) -> None:
        """Estimate the largest eigenvalue of the preconditioned operator.

        ``bounds`` gives the smoother's Jacobi interval instead.
        """
        self.matrix = matrix
        diagonal = matrix.diagonal()
        self.inverse_diagonal = 1.0 / diagonal
        self.steps = int(steps)
        self.chebyshev = bool(estimate)
        self.groups = groups
        self._lines: _Lines | None = None
        if not estimate:
            self.lower = self.upper = 0.0
        elif bounds is not None:
            self.lower, self.upper = bounds
        if estimate and coordinates is not None:
            axis = _line_axis(matrix, coordinates)
            if axis is not None:
                lines = _Lines.of(matrix, coordinates, axis)
                if lines is not None:
                    self._lines = lines
                    self._line_lower, self._line_upper = _interval(
                        _largest_eigenvalue(
                            matrix, lines.apply, seed, LINE_POWER_ITERATIONS
                        )
                    )
        if estimate and bounds is None:
            if self._lines is None:
                self.lower, self.upper = _interval(
                    _largest_eigenvalue(
                        matrix, lambda v: self.inverse_diagonal * v, seed
                    )
                )
            else:
                self.lower, self.upper = self._line_lower, self._line_upper

    def smooth(self, x: np.ndarray, b: np.ndarray, forward: bool = True) -> np.ndarray:
        """``steps`` Chebyshev iterations (or Gauss--Seidel sweeps) on ``A x = b`` from ``x``."""
        if not self.chebyshev:
            assert self.groups is not None
            off = sparse.csr_matrix(self.matrix - sparse.diags(self.matrix.diagonal()))
            order = self.groups if forward else self.groups[::-1]
            x = np.array(x, dtype=float)
            for _ in range(self.steps):
                for group in order:
                    x[group] = (b[group] - off[group] @ x) * self.inverse_diagonal[
                        group
                    ]
            return x
        if self._lines is not None:
            return _chebyshev_smooth(
                self.matrix,
                self._lines.apply,
                self._line_lower,
                self._line_upper,
                self.steps,
                x,
                b,
            )
        return _chebyshev_smooth(
            self.matrix,
            lambda v: self.inverse_diagonal * v,
            self.lower,
            self.upper,
            self.steps,
            x,
            b,
        )


def _moved_bounds(
    level: _Level,
    matrix: sparse.csr_matrix,
    rows: np.ndarray,
    seed: int,
) -> tuple[float, float] | None:
    """The smoother's interval for ``matrix``, which differs from ``level``'s in ``rows``.

    The interval of ``level``, widened if the changed rows alone (their block of
    the matrix) have a larger eigenvalue: a principal block of a symmetric matrix
    has none above the whole one's, and what the move brought is in it. ``None``
    (an estimate from the whole matrix) if every row is new.
    """
    if rows.all() or level.upper == 0.0:
        return None
    if not rows.any():
        return level.lower, level.upper
    chosen = np.flatnonzero(rows)
    block = matrix[chosen]
    row = np.repeat(np.arange(chosen.size), np.diff(block.indptr))
    on = np.flatnonzero(block.indices == chosen[row])
    inverse_diagonal = np.zeros(chosen.size)
    inverse_diagonal[row[on]] = 1.0 / block.data[on]
    sums = np.add.reduceat(np.abs(block.data), block.indptr[:-1])
    if (sums * inverse_diagonal).max() <= level.upper:
        return level.lower, level.upper  # Gershgorin: no eigenvalue of the block above
    block = block[:, chosen]
    largest = _largest_eigenvalue(block, lambda v: inverse_diagonal * v, seed)
    return _interval(max(largest, level.upper / 1.1))


def _moved_galerkin(
    old: tuple[sparse.csr_matrix, sparse.csr_matrix],
    interpolation: sparse.csr_matrix,
    points: np.ndarray,
    operator: sparse.csr_matrix,
    fine: LevelChange,
    coarse: LevelChange,
    nodal: bool,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """``P^T A P`` after a move, only the coarse rows that changed multiplied out.

    ``old`` holds the interpolation and the coarse operator before the move, ``points``
    the rows of ``interpolation`` that are new or changed (a mask), ``fine`` the change
    of ``operator`` and ``coarse`` that of the coarse unknowns, ``nodal`` as for
    `_galerkin`. A coarse row is a sum over the fine rows it interpolates to: it changes
    if one of them came, went or changed, or has an entry on a point whose interpolation
    changed. Returns the coarse operator and the mask of its new or changed rows.
    """
    before, old_coarse = old
    touched = fine.rows | points
    changed = points & (fine.source >= 0)
    if changed.any():
        touched |= rows_with(operator, points)
    rows = coarse.source < 0
    rows[columns_of(interpolation, touched)] = True
    # the old points that are gone, or were interpolated otherwise
    gone = np.concatenate((np.flatnonzero(fine.unknowns < 0), fine.source[changed]))
    lost = coarse.unknowns[columns_of(before, gone)]
    rows[lost[lost >= 0]] = True
    if 2 * int(rows.sum()) > rows.size:
        return _galerkin(interpolation, operator, nodal), np.ones_like(rows)
    picked = transposed_rows(interpolation, rows)
    source = np.where(rows, -1, coarse.source)
    result = spliced(
        old_coarse, picked @ operator @ interpolation, source, coarse.unknowns
    )
    result = _unit_diagonal_where_empty(result)
    if nodal:  # the kept rows have it already
        result = _regular_at(result, _orphans(interpolation) & rows)
    return result, rows


def _diagonal_ranges(operators: list[sparse.csr_matrix]) -> np.ndarray:
    """The smallest and the largest size of every level's diagonal (NaN if one is)."""
    sizes = [np.abs(matrix.diagonal()) for matrix in operators]
    return np.array([(size.min(), size.max()) for size in sizes]).T


def _dense_inverse(coarsest: sparse.csr_matrix, singular: bool) -> np.ndarray:
    """The inverse of the coarsest operator, as `VCycle._coarsest_solve` applies it."""
    matrix = coarsest.toarray()
    if not singular:
        return np.linalg.inv(matrix)
    # x[1:] = A[1:, 1:]^-1 (b[1:] - mean(b)), x[0] = 0
    dense = np.zeros_like(matrix)
    inverse = np.linalg.inv(matrix[1:, 1:])
    dense[1:, 1:] = inverse
    dense[1:, :] -= inverse.sum(axis=1)[:, None] / matrix.shape[0]
    return dense


class VCycle:
    """The V-cycle of given levels: their Galerkin operators, smoothers and compiled kernel.

    `CompositeMultigrid` builds the interpolations from a hierarchy and runs the Krylov
    iteration around it; `DistributedMultigrid` runs it on the levels it gathers.
    ``interpolations`` are from each level to the next finer one, the finest first,
    ``coordinates`` the lattice coordinates of every level's unknowns (for the colours of
    the Gauss--Seidel smoother; empty with Chebyshev). `take_levels` sets the operators.
    ``nodal`` is false for unknowns that are cell means, not values at nodes (`_galerkin`).
    """

    def __init__(
        self,
        interpolations: list[sparse.csr_matrix],
        coordinates: list[np.ndarray],
        *,
        smoother: str,
        smoothing_steps: int,
        num_threads: int,
        singular: bool = False,
        nodal: bool = True,
    ) -> None:
        """Keep the interpolations; no operators yet."""
        if smoother not in SMOOTHERS:
            raise ValueError(f"smoother must be one of {SMOOTHERS}, got {smoother!r}")
        self.interpolations = interpolations
        self.num_levels = len(interpolations) + 1
        self._coordinates = coordinates
        self.smoother = smoother
        self.smoothing_steps = int(smoothing_steps)
        self.num_threads = int(num_threads)
        self.singular = bool(singular)
        self.nodal = bool(nodal)
        self._patterns: list[tuple[np.ndarray, np.ndarray]] | None = None
        self._groups: list[list[np.ndarray]] = []
        self._orders: list[np.ndarray] = []
        # where each renumbered level's values are in its operator's data
        self._renumbering: list[np.ndarray] = []
        #: The type of its values, the interpolations and the restrictions.
        self._transfer: tuple | None = None
        self._has_orphans: bool | None = None
        # whether the cycle of the conjugate gradients may have single-precision vectors
        self._single_vectors = False
        self._restricted_ones: np.ndarray | None = None
        self._single_work: tuple[np.ndarray, ...] | None = None
        self._compiled: dict[str, Any] | None = None
        self._device_host: tuple[dict[str, Any], tuple] | None = None
        # the Chebyshev cycle on the device, made at the first CuPy vector
        self._device_cycle: DeviceCycle | None = None
        # device copies of the kernel's arguments and of the operator, for CuPy vectors
        self._device = DeviceOperators()

    def _value_type(
        self, operators: list[sparse.csr_matrix]
    ) -> tuple[type, np.ndarray | None]:
        """The type of the matrices' values in the compiled cycle: `CYCLE_VALUES` or double.

        Double where a diagonal is outside `SINGLE_RANGE` or not finite, and with
        `_orphans`, whose `ORPHAN_DIAGONAL` is not far above the round-off of single
        precision. The second result is `_diagonal_ranges` for `_allows_single_vectors`,
        ``None`` with double values.
        """
        if CYCLE_VALUES is np.float64:
            return np.float64, None
        if self._has_orphans is None:
            self._has_orphans = self.nodal and any(
                bool(_orphans(p).any()) for p in self.interpolations
            )
        if self._has_orphans:
            return np.float64, None
        ranges = _diagonal_ranges(operators)
        low, high = ranges
        if not (
            low.min() >= SINGLE_RANGE[0] and high.max() <= SINGLE_RANGE[1]
        ):  # NaN too
            return np.float64, None
        return CYCLE_VALUES, ranges

    def _allows_single_vectors(self, ranges: np.ndarray, dense: np.ndarray) -> bool:
        """Whether `_scaled_cycle` may have single-precision vectors.

        ``ranges`` are the `_diagonal_ranges`; ``dense`` is the inverse of the coarsest
        operator, which gives the smooth part of the solution for a right-hand side of
        ones (`VECTOR_GAIN`).
        """
        low, high = ranges
        if not (low.min() >= VECTOR_RANGE[0] and high.max() <= VECTOR_RANGE[1]):
            return False
        if (high > VECTOR_SPREAD * low).any():
            return False
        if self._restricted_ones is None:
            ones = np.ones(np.shape(self.interpolations[0])[0])
            for interpolation in self.interpolations:
                ones = interpolation.T @ ones
            self._restricted_ones = ones
        gain = float(high.max() * np.abs(dense @ self._restricted_ones).max())
        return gain <= VECTOR_GAIN

    def _compiled_arguments(
        self,
        operators: list[sparse.csr_matrix],
        previous: dict[str, Any] | None,
        structures: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    ) -> dict[str, Any]:
        """The arguments of the ``multigrid_vcycle`` kernel for these level operators.

        The structure of ``previous`` (the last arguments, given when every
        level's pattern is the same) is kept: then only the values are copied,
        from `_renumbering`. Otherwise the levels' renumbered patterns are
        ``structures`` (`_renumbered`), or found again.
        """
        sources = self._renumbering
        sizes = [int(np.shape(m)[0]) for m in operators]
        offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        index = index_type(max(sizes))
        kind, ranges = self._value_type(operators)
        # the coarsest level keeps its numbering
        dense = _dense_inverse(operators[-1], self.singular)
        self._single_vectors = ranges is not None and self._allows_single_vectors(
            ranges, dense
        )
        if previous is not None:
            # the pattern of the last arguments: only the values are new
            pointers, starts, columns, _ = previous["a"]
            values = np.concatenate(
                [m.data[source] for m, source in zip(operators, sources, strict=True)],
                dtype=kind,
                casting="same_kind",
            )
            a = (pointers, starts, columns, values)
        else:
            if structures is None:
                structures = [
                    _renumbered(m, order)
                    for m, order in zip(operators, self._orders, strict=True)
                ]
            a = _concatenated(
                [(pointer, column) for pointer, column, _ in structures],
                (
                    m.data[source]
                    for m, (_, _, source) in zip(operators, structures, strict=True)
                ),
                index,
                kind,
            )
        if self._transfer is None or self._transfer[0] is not kind:
            orders = self._orders
            interpolations = [
                sparse.csr_matrix(p[orders[k]][:, orders[k + 1]])
                for k, p in enumerate(self.interpolations)
            ]
            prolongations = _concatenated(*_csr_parts(interpolations), index, kind)
            interpolations = [sparse.csr_matrix(p.T) for p in interpolations]
            self._transfer = (
                kind,
                prolongations,
                _concatenated(*_csr_parts(interpolations), index, kind),
            )
            del interpolations
        _, p, r = self._transfer
        total = int(offsets[-1])
        colours = (
            previous["colours"]
            if previous is not None
            else _colour_bounds(self._groups)
        )
        return {
            "levels": len(operators),
            "offsets": offsets,
            "a": a,
            "p": p,
            "r": r,
            "coarse": np.ascontiguousarray(dense),
            "work": (
                previous["work"]
                if previous is not None
                else (np.zeros(total), np.zeros(total), np.zeros(total))
            ),
            "colours": colours,
            "order": (
                previous["order"]
                if previous is not None
                else self._orders[0].astype(index)
            ),
        }

    def take_levels(
        self,
        operators: list[sparse.csr_matrix],
        intervals: list[tuple[float, float] | None] | None = None,
    ) -> None:
        """Take the finest levels' ``operators``; the Galerkin products below, the smoothers and the kernel.

        ``intervals`` are the smoothers' (`_moved_bounds`), where they need no estimate.
        """
        operators = list(operators)
        for interpolation in self.interpolations[len(operators) - 1 :]:
            operators.append(_galerkin(interpolation, operators[-1], self.nodal))
        patterns = [(m.indptr, m.indices) for m in operators]
        old = self._patterns
        same = old is not None and len(old) == len(patterns)
        if same:
            assert old is not None
            same = all(
                np.array_equal(old_ptr, ptr) and np.array_equal(old_idx, idx)
                for (old_ptr, old_idx), (ptr, idx) in zip(old, patterns, strict=True)
            )
        self._patterns = patterns
        gauss_seidel = self.smoother == "gauss-seidel"
        if gauss_seidel and not same:
            self._groups = [
                _colour_groups(m, c)
                for m, c in zip(operators[:-1], self._coordinates, strict=False)
            ]
            # every level numbered colour by colour for the compiled cycle
            self._orders = [np.concatenate(g) for g in self._groups]
            self._orders.append(np.arange(np.shape(operators[-1])[0]))
            structures = [
                _renumbered(m, order)
                for m, order in zip(operators, self._orders, strict=True)
            ]
            # the renumbered patterns go into the kernel's arguments; a new
            # operator of the same pattern needs only where its values come from
            self._renumbering = [source for _, _, source in structures]
            self._transfer = None
        else:
            structures = None
        previous_levels = getattr(self, "levels", None)
        self.levels = [
            _Level(
                matrix,
                self.smoothing_steps,
                depth,
                estimate=not gauss_seidel,
                groups=self._groups[depth] if gauss_seidel else None,
                coordinates=(
                    self._coordinates[depth] if depth < len(self._coordinates) else None
                ),
                bounds=(
                    (previous_levels[depth].lower, previous_levels[depth].upper)
                    if intervals is None
                    and same
                    and previous_levels is not None
                    and depth < len(previous_levels)
                    else None
                    if intervals is None
                    else intervals[depth]
                ),
            )
            for depth, matrix in enumerate(operators[:-1])
        ]
        coarsest = operators[-1]
        self._coarsest_operator = coarsest
        self._coarsest = None  # factorised when the uncompiled cycle needs it
        # the last arguments only for their pattern: dropped before new ones are built
        previous = self._compiled if same else None
        self._compiled = None
        self._device_host = None
        self._device_cycle = None
        # one level is the coarsest solve alone: nothing to cycle over
        if (
            gauss_seidel
            and len(operators) > 1
            and np.shape(coarsest)[0] <= DENSE_COARSEST
        ):
            self._compiled = self._compiled_arguments(operators, previous, structures)

    def _coarsest_solve(self, b: np.ndarray) -> np.ndarray:
        """The coarsest level's direct solve (up to a constant if singular)."""
        if self._coarsest is None:
            # a singular coarsest operator (the constants): pin its first unknown
            start = 1 if self.singular else 0
            self._coarsest = scipy.sparse.linalg.splu(
                sparse.csc_matrix(self._coarsest_operator[start:, start:]),
                permc_spec="MMD_AT_PLUS_A",
            )
        if not self.singular:
            return self._coarsest.solve(b)
        result = np.zeros(b.size)
        result[1:] = self._coarsest.solve(b[1:] - b.mean())
        return result

    def _cycle(self, depth: int, b: np.ndarray) -> np.ndarray:
        """A V-cycle from level ``depth`` (0 the finest) on ``A x = b`` from zero."""
        if depth == self.num_levels - 1:
            return self._coarsest_solve(b)
        level = self.levels[depth]
        interpolation = self.interpolations[depth]
        x = level.smooth(np.zeros(b.size), b)
        residual = b - level.matrix @ x
        x = x + interpolation @ self._cycle(depth + 1, interpolation.T @ residual)
        return level.smooth(x, b, forward=False)

    def _device_arguments(self) -> dict[str, Any]:
        """The arguments of the ``multigrid_vcycle`` kernel on the device."""
        arguments = self._compiled
        assert arguments is not None
        keys = [key for key, value in arguments.items() if not isinstance(value, int)]
        # one host tuple per compiled set, so the copy is made once, not every cycle
        if self._device_host is None or self._device_host[0] is not arguments:
            self._device_host = (arguments, tuple(arguments[key] for key in keys))
        copies = self._device.array("vcycle", self._device_host[1])
        return {**arguments, **dict(zip(keys, copies, strict=True))}

    def _on_device(self) -> DeviceCycle | None:
        """The Chebyshev cycle on the device, or ``None`` where the host runs it."""
        if self.smoother != "chebyshev" or self.num_levels == 1:
            return None
        if self._device_cycle is None:
            matrices = [level.matrix for level in self.levels]
            if not fits([*matrices, *self.interpolations]):
                return None
            coarsest = self._coarsest_operator
            self._device_cycle = DeviceCycle(
                self.levels,
                self.interpolations,
                _dense_inverse(coarsest, self.singular)
                if np.shape(coarsest)[0] <= DENSE_COARSEST
                else self._coarsest_solve,
            )
        return self._device_cycle

    def _run_kernel(
        self, arguments: dict[str, Any], b: Any, work: Any, scale: float, **launch: int
    ) -> Any:
        """The ``multigrid_vcycle`` kernel with these vectors, on ``b * scale``."""
        from patchwork.kernels.multigrid_vcycle import kernel

        x = xp.get_array_module(b).empty(b.shape)
        kernel(
            arguments["levels"], arguments["offsets"], *arguments["a"],
            *arguments["p"], *arguments["r"], arguments["coarse"],
            *arguments["colours"], self.smoothing_steps, _usable(self.num_threads),
            scale, arguments["order"], b, x, *work,
            **launch,
        )  # fmt: skip
        return x

    def cycle(self, right_hand_side: np.ndarray) -> np.ndarray:
        """One V-cycle from zero: the preconditioner applied to ``right_hand_side``.

        With ``smoother="gauss-seidel"`` and a small coarsest level, the compiled
        ``multigrid_vcycle`` kernel. A CuPy ``right_hand_side`` gets a CuPy result:
        the kernel's CUDA version (one thread block of ``CUDA_BLOCK`` threads, the
        operators copied to the device once), or with Chebyshev smoothing a
        `DeviceCycle`. Only one level, or a coarsest level too large for the compiled
        Gauss--Seidel cycle, is a cycle on the host and two copies.
        """
        module = xp.get_array_module(right_hand_side)
        on_gpu = xp.is_gpu(right_hand_side)
        b = module.asarray(right_hand_side, dtype=float)
        arguments = self._compiled
        if arguments is None:
            if not on_gpu:
                return self._cycle(0, b)
            on_device = self._on_device()
            if on_device is not None:
                return on_device(b)
            return xp.to_cupy(self._cycle(0, xp.to_numpy(b)))
        launch = {}
        if on_gpu:
            arguments = self._device_arguments()
            launch = {"grid": 1, "block": CUDA_BLOCK}
        return self._run_kernel(
            arguments, module.ascontiguousarray(b), arguments["work"], 1.0, **launch
        )

    def _scaled_cycle(self, b: np.ndarray, norm: float) -> np.ndarray:
        """`cycle` with single-precision vectors where the operators allow them.

        Linear only to single precision: for conjugate gradients, which update the
        solution and the residual from the same direction, not for GMRES. ``norm`` is
        the norm of ``b``: the kernel divides ``b`` by a power of two of that size, so a
        source of any size stays within the range of its vectors.
        """
        arguments = self._compiled
        if arguments is None or not self._single_vectors:
            return self.cycle(b)
        size = int(arguments["offsets"][-1])
        if self._single_work is None or self._single_work[0].size != size:
            self._single_work = tuple(np.zeros(size, dtype=np.float32) for _ in "bxr")
        exponent = min(max(int(np.frexp(norm)[1]), -1000), 1000)
        scale = float(np.ldexp(1.0, -exponent))
        return self._run_kernel(arguments, b, self._single_work, scale)


@method(
    equations={
        "spaces": r"V_0 \subset \dots \subset V_L: \ \text{the composite nodes of the hierarchy without its finest levels, then of its base level coarsened by } 2^k",
        "interpolation": r"P_k = E_{k}\big(\mathbf{x}^{(k+1)}_\mathrm{free}\big)\, T_k \Big|_{\mathrm{free}}, \qquad A_{k} = P_k^\top A_{k+1} P_k \ (\text{Galerkin})",
        "cycle": r"\text{V-cycle: Chebyshev/Jacobi smoothing on } [0.1, 1.1]\,\lambda_{\max}(D^{-1}A) \text{ (or Gauss--Seidel), LU on } V_0; \ \text{CG (GMRES if } A \ne A^\top\text{)}, \ \|r\| \le \texttt{rtol}\,\|b\|",
        "diagonal": r"A_1 = P_0^\top (A + \operatorname{diag} d) P_0 = A_1^{\mathrm{ref}} + W d, \qquad W_{(a,b), i} = (P_0)_{ia} (P_0)_{ib}",
        "singular": r"b \to b - \bar b, \qquad \sum_p V_p (T\phi)_p = 0 \quad \text{(no Dirichlet face, no body; all nodes, the hanging ones too)}",
    },
    assumptions=(
        "the coarse spaces are nested in the fine one: a refinement level is a multigrid level",
        "the base level halves while every bound of its boxes is even and every axis keeps two cells; else its LU is the coarsest solve",
        "the whole system on every rank (like 'lu')",
        "a base level with an odd number of cells along an axis coarsens on its node lattice (linear interpolation)",
        "smoother='gauss-seidel': multicolour symmetric Gauss--Seidel, the V-cycle compiled (OpenMP over each colour) when the coarsest level is small",
        "point (Jacobi) smoothing: a strongly anisotropic coefficient (magnetized susceptibility) slows it down",
    ),
    references=(
        "W. L. Briggs, V. E. Henson and S. F. McCormick, A Multigrid Tutorial, 2nd ed., SIAM (2000)",
        "[McCormick and Thomas, Math. Comp. 46, 439 (1986)](https://doi.org/10.1090/S0025-5718-1986-0829618-0): the fast adaptive composite grid method",
        "[Adams, Brezina, Hu and Tuminaro, J. Comput. Phys. 188, 593 (2003)](https://doi.org/10.1016/S0021-9991(03)00194-3): Chebyshev smoothers",
    ),
    components=(CompositeNodes,),
)
class CompositeMultigrid(VCycle):
    """A geometric multigrid V-cycle over the levels of a hierarchy, preconditioning CG.

    See the module docstring. `solve` runs the Krylov iteration to ``rtol``;
    `cycle` applies one V-cycle (the preconditioner alone, e.g. for an outer
    nonlinear iteration's own Krylov method); `update` takes a new operator on
    the same unknowns (a new coefficient) and keeps the interpolations.

    Attributes:
        num_levels: The levels of the V-cycle (1: a direct solve).
        interpolations: ``P_k`` from each level to the next finer one, the
            finest first.
        hierarchies: The hierarchies of the coarse spaces, the finest first.
        iterations: The Krylov iterations of the last solve.
        residuals: The relative residual after each iteration of the last solve.
        history: The solutions that the next solve starts from (``warm_start``).
    """

    @staticmethod
    def _lattice_levels(
        fine: CompositeNodes,
        fine_unknowns: np.ndarray,
        system: LinearSystem,
        coarsest_unknowns: int,
    ) -> tuple[list[sparse.csr_matrix], list[np.ndarray]]:
        """The levels below a base level that `_halved` cannot coarsen (`_lattice_prolongations`).

        Only for a base level without refinement and periodic axes, whose nodes
        are the points of its lattice; otherwise none. Returns the interpolations
        and the lattice coordinates of each new level's unknowns.
        """
        hierarchy = fine.hierarchy
        if (
            hierarchy.max_level > 0
            or any(hierarchy.periodic)
            or fine.hanging.any()
            or fine_unknowns.size <= coarsest_unknowns
        ):
            return [], []
        shape = tuple(int(n) + 1 for n in hierarchy.base_shape)
        lattice = np.asarray(fine.lattice, dtype=np.int64)
        if fine.num_nodes != int(np.prod(shape)):
            return [], []  # a domain that does not fill its rectangle
        flat = np.asarray(np.ravel_multi_index(tuple(lattice.T), shape))
        return _lattice_prolongations(
            shape, flat[fine_unknowns], system, coarsest_unknowns
        )

    def _build_spaces(
        self, system: LinearSystem
    ) -> tuple[list[sparse.csr_matrix], list[np.ndarray]]:
        """The coarse spaces and the interpolations between them, all built.

        Returns the interpolations and the lattice coordinates of the levels below
        the last hierarchy (`_lattice_levels`).
        """
        fine, fine_unknowns = system.nodes, np.asarray(system.unknowns)
        geometric = _geometric_coarser_hierarchies(
            fine.hierarchy, self._coarsest_unknowns
        )
        self._geometric = geometric is not None
        self.hierarchies = (
            geometric
            if geometric is not None
            else coarser_hierarchies(fine.hierarchy, self._coarsest_unknowns)
        )
        interpolations: list[sparse.csr_matrix] = []
        for hierarchy in self.hierarchies:
            coarse = CompositeNodes(hierarchy, coarse=True)
            coarse_unknowns = _unknowns(coarse, system)
            if not coarse_unknowns.size:
                return interpolations, []
            interpolations.append(
                prolongation(coarse, coarse_unknowns, fine, fine_unknowns)
            )
            self._spaces.append((coarse, coarse_unknowns))
            fine, fine_unknowns = coarse, coarse_unknowns
        more, coordinates = self._lattice_levels(
            fine, fine_unknowns, system, self._coarsest_unknowns
        )
        return interpolations + more, coordinates

    def _move_spaces(
        self, system: LinearSystem, old: CompositeMultigrid, change: SystemChange
    ) -> tuple[list[sparse.csr_matrix], list[LevelChange], list[np.ndarray]]:
        """The coarse spaces after some patches moved, from those of ``old``.

        A coarse space without a patch that came or went is the old one. The
        interpolation to a point changes only if the point is new, or lies at a coarse
        cell that came or went or whose corners' values are interpolated otherwise.
        Returns the interpolations, the change of every level's unknowns (the finest
        first; the rows of the coarse ones are filled in by `_take_moved`) and the new or
        changed rows of every interpolation.
        """
        fine, fine_unknowns = system.nodes, np.asarray(system.unknowns)
        move = change.nodes.move
        self.hierarchies = list(old.hierarchies)
        changes: list[LevelChange] = [change]
        none = np.zeros(0, dtype=bool)
        interpolations, points = [], []
        for depth, (old_coarse, old_unknowns) in enumerate(old._spaces):
            top = move.finest - 1 - depth
            fresh = changes[-1].source < 0
            if top >= move.lowest:
                hierarchy = without_finest(fine.hierarchy, top)
                below = NodeChange(move.restricted(top), old_coarse)
                coarse = CompositeNodes(hierarchy, coarse=True, change=below)
                coarse_unknowns = _unknowns(coarse, system)
                numbers = renumbering(old_unknowns, coarse_unknowns, below.to_new)
                # the base cells whose coarse cells give their points other values
                cells, _ = below.affected(coarse, below.moved_rows)
                region = below.move.base_cells(coarse.cell_lower[cells])
                closure = move.closure(region, top + 1)
                fresh |= closure.holds(fine.lattice[fine_unknowns])
            else:
                coarse, coarse_unknowns = old_coarse, old_unknowns
                if top >= 0 and not move.same_ranks:
                    # the same nodes on patches of other ranks
                    coarse = copy(old_coarse)
                    coarse.hierarchy = without_finest(fine.hierarchy, top)
                    coarse._cell_ranks = coarse._node_ranks = None
                numbers = np.arange(old_unknowns.size)
            source = inverse(numbers, coarse_unknowns.size)
            self.hierarchies[depth] = coarse.hierarchy
            before = old.interpolations[depth]
            if (
                fresh.any()
                or not is_identity(changes[-1].source, int(np.shape(before)[0]))
                or not is_identity(numbers, coarse_unknowns.size)
            ):
                rows = prolongation(coarse, coarse_unknowns, fine, fine_unknowns[fresh])
                kept = np.where(fresh, -1, changes[-1].source)
                interpolations.append(spliced(before, rows, kept, numbers))
            else:
                interpolations.append(before)
            points.append(fresh)
            self._spaces.append((coarse, coarse_unknowns))
            changes.append(LevelChange(numbers, source, none))
            fine, fine_unknowns = coarse, coarse_unknowns
        # the lattice levels below the last hierarchy: its base level has not moved
        for interpolation in old.interpolations[len(old._spaces) :]:
            interpolations.append(interpolation)
            points.append(np.zeros(int(np.shape(interpolation)[0]), dtype=bool))
            numbers = np.arange(int(np.shape(interpolation)[1]))
            changes.append(LevelChange(numbers, numbers, none))
        return interpolations, changes, points

    def _take_moved(
        self,
        system: LinearSystem,
        old: CompositeMultigrid,
        changes: list[LevelChange],
        points: list[np.ndarray],
    ) -> None:
        """The levels of ``system``'s operator, from those of ``old`` outside the changed rows."""
        operator = sparse.csr_matrix(system.matrix, dtype=float)
        operator.sum_duplicates()
        self.symmetric, self.singular = bool(system.symmetric), bool(system.singular)
        self.matrix = self._reference = operator
        operators = [operator]
        old_operators = [
            *(level.matrix for level in old.levels),
            old._coarsest_operator,
        ]
        for depth, interpolation in enumerate(self.interpolations):
            coarse, changes[depth + 1].rows = _moved_galerkin(
                (old.interpolations[depth], old_operators[depth + 1]),
                interpolation,
                points[depth],
                operators[-1],
                changes[depth],
                changes[depth + 1],
                self.nodal,
            )
            operators.append(coarse)
            self.coarse_rows.append(int(changes[depth + 1].rows.sum()))
        if self.interpolations:
            self._reference_coarse = operators[1]
        intervals = [
            _moved_bounds(level, matrix, change.rows, depth)
            for depth, (level, matrix, change) in enumerate(
                zip(old.levels, operators, changes, strict=False)
            )
        ]
        self.take_levels(operators, intervals)
        if not system.reaction:
            self._stiffness = self.matrix
        self._system = system

    @sp.profile("patchwork.multigrid_setup", tags=PROFILE_TAGS)
    def __init__(
        self,
        system: LinearSystem,
        rtol: float = 1.0e-10,
        max_iterations: int = 200,
        smoothing_steps: int = 2,
        coarsest_unknowns: int = COARSEST_UNKNOWNS,
        smoother: str = "chebyshev",
        num_threads: int | None = None,
        warm_start: int = 0,
        _moved: tuple[CompositeMultigrid, SystemChange] | None = None,
    ) -> None:
        """Build the coarse spaces and their interpolations, then the levels."""
        self.rtol = float(rtol)
        self.max_iterations = int(max_iterations)
        self.history = SolutionHistory(warm_start)
        self._reference: sparse.csr_matrix | None = None
        self._diagonal_map: sparse.csr_matrix | None = None
        self._diagonal_positions: np.ndarray | None = None
        self._off_diagonal: np.ndarray | None = None
        self._diagonal_ready = False
        self._stiffness: sparse.csr_matrix | None = None
        self._reaction_maps: (
            list[tuple[sparse.csr_matrix, sparse.csr_matrix]] | None
        ) = None
        # all nodes from the unknowns (hanging nodes interpolated), for
        # `update_reaction`: built when a reaction map is first asked for
        self._node_transfer: sparse.csr_matrix | None = None
        self._reaction_nodes = (system.nodes, np.asarray(system.unknowns))
        #: The system whose operator this is; ``None`` once it has taken another one.
        self._system: LinearSystem | None = None
        fine = system.nodes
        fine_unknowns = np.asarray(system.unknowns)
        self._coarsest_unknowns = int(coarsest_unknowns)
        #: The nodes and unknowns of the coarse spaces, the finest first: what a
        #: solver on a moved hierarchy takes over.
        self._spaces: list[tuple[CompositeNodes, np.ndarray]] = []
        #: Whether the coarse spaces are the geometrically coarsened mapped hierarchies.
        self._geometric = False
        dropped_move = _moved is not None and getattr(_moved[0], "_geometric", False)
        if dropped_move:
            _moved = None
        changes: list[LevelChange] = []
        points: list[np.ndarray] = []
        if _moved is None:
            interpolations, more_coordinates = self._build_spaces(system)
        else:
            interpolations, changes, points = self._move_spaces(system, *_moved)
            more_coordinates = _moved[0]._lattice_coordinates
        self._lattice_coordinates = more_coordinates
        # lattice coordinates of every level's unknowns, for the colours of
        # Gauss-Seidel and the lines of the Chebyshev smoother on mapped levels
        if smoother == "gauss-seidel" or fine.hierarchy.mapped:
            coordinates = [
                np.asarray(nodes.lattice)[unknowns]
                for nodes, unknowns in ((fine, fine_unknowns), *self._spaces)
            ] + more_coordinates
        else:
            coordinates = []
        super().__init__(
            interpolations,
            coordinates,
            smoother=smoother,
            smoothing_steps=smoothing_steps,
            num_threads=_num_threads() if num_threads is None else num_threads,
        )
        # the control volumes of the hanging nodes go to the nodes they hang from:
        # sum_p V_p phi_p over all nodes, phi on the unknowns
        nodes = system.nodes
        self._volumes = (nodes.reduction.T @ nodes.volumes)[system.unknowns]
        self.iterations = 0
        self.residuals: list[float] = []
        #: The rows of every level's operator that were multiplied out, the finest
        #: coarse level first: fewer than all after a move (`setup_moved`).
        self.coarse_rows: list[int] = []
        if _moved is None:
            self.update(system)
            if dropped_move and self.interpolations:
                # a move of a geometrically coarsened mapped hierarchy rebuilds every
                # coarse operator rather than keeping rows of the old ones
                self.coarse_rows = [
                    int(np.shape(level.matrix)[0]) for level in self.levels[1:]
                ]
                self.coarse_rows.append(int(np.shape(self._coarsest_operator)[0]))
        else:
            self._take_moved(system, _moved[0], changes, points)

    @sp.profile("patchwork.multigrid_update", tags=PROFILE_TAGS)
    def update(self, system: LinearSystem) -> None:
        """Take the operator of ``system`` (same unknowns): the Galerkin products and smoothers.

        An operator that differs from the one of the last full update only on its
        diagonal (a new reaction, as in the Newton steps of a Boltzmann species)
        takes the first coarse level as that level's operator plus the
        Galerkin image of the diagonal change, a precomputed linear map
        (`_galerkin_of_diagonal`).
        """
        self.update_operator(
            system.matrix,
            symmetric=system.symmetric,
            singular=system.singular,
            copy=False,
        )
        if not system.reaction:
            # the operator without a reaction, which `update_reaction` adds to
            self._stiffness = self.matrix
            self._reaction_maps = None
        self._reaction_nodes = (system.nodes, np.asarray(system.unknowns))
        self._system = system

    def _take(self, operator: sparse.csr_matrix, change: np.ndarray | None) -> None:
        """The levels of ``operator``: the reference's plus a diagonal ``change``, or new."""
        self.matrix = operator
        self.history.retarget(operator.__matmul__)
        self._system = None
        if change is None:
            self._reference = operator
            self._off_diagonal = None
            self._diagonal_positions = None
            self._diagonal_ready = False
        operators = [operator]
        if self.interpolations:
            if change is None:
                self._diagonal_map = None
                first = self.interpolations[0]
                coarse = _galerkin(first, operator, self.nodal)
                self._reference_coarse = coarse
            else:
                if self._diagonal_map is None:
                    self._reference_coarse, self._diagonal_map = _galerkin_of_diagonal(
                        self.interpolations[0], self._reference_coarse
                    )
                base = self._reference_coarse
                coarse = sparse.csr_matrix(
                    (
                        base.data + self._diagonal_map @ change,
                        base.indices,
                        base.indptr,
                    ),
                    shape=base.shape,
                )
            operators.append(coarse)
        self.take_levels(operators)

    def update_reaction(self, weights: np.ndarray) -> None:
        r"""Take the operator without a reaction plus the lumped reaction ``weights``.

        The operator becomes $K + T^\top \operatorname{diag}(w)\, T$: $K$ the
        operator of the last `update` whose system had no reaction, $T$ the
        interpolation of all nodes from the unknowns (the hanging nodes from the
        nodes they hang from) and $w$ one weight per node, e.g. the control
        volume times the reaction coefficient (`NodalPoisson.set_reaction`).
        The fine operator and the first coarse one are $K$'s and its Galerkin
        product plus precomputed linear maps of $w$ (`_galerkin_of_diagonal` of
        $T$ and of $T P_0$), so a Newton step's Jacobian is taken without a
        product on the finest levels, with refined patches too.
        """
        stiffness = self._stiffness
        if stiffness is None:
            raise ValueError("update_reaction needs an update without a reaction first")
        if self._reaction_maps is None:
            if self._node_transfer is None:
                nodes, unknowns = self._reaction_nodes
                self._node_transfer = sparse.csr_matrix(nodes.reduction[:, unknowns])
            transfer = self._node_transfer
            maps = [_galerkin_of_diagonal(transfer, stiffness)]
            if self.interpolations:
                first = self.interpolations[0]
                coarse = _galerkin(first, stiffness, self.nodal)
                maps.append(
                    _galerkin_of_diagonal(sparse.csr_matrix(transfer @ first), coarse)
                )
            self._reaction_maps = maps
        weights = np.asarray(weights, dtype=float)
        operators = [
            sparse.csr_matrix(
                (base.data + mapping @ weights, base.indices, base.indptr),
                shape=base.shape,
            )
            for base, mapping in self._reaction_maps
        ]
        self.matrix = operators[0]
        self._system = None
        self.take_levels(operators)
        self.history.retarget(operators[0].__matmul__)

    def _find_diagonal_positions(self) -> None:
        """Find the diagonal entries of `_reference` and the off-diagonal mask, once."""
        if self._diagonal_ready:
            return
        reference = self._reference
        if reference is None:
            return
        rows = np.repeat(np.arange(np.shape(reference)[0]), np.diff(reference.indptr))
        on = reference.indices == rows
        self._off_diagonal = ~on
        positions = np.flatnonzero(on)
        complete = positions.size == np.shape(reference)[0]
        self._diagonal_positions = positions if complete else None
        self._diagonal_ready = True

    def update_diagonal(self, diagonal: np.ndarray) -> None:
        """Take the operator of the last full update with ``diagonal`` on its diagonal.

        The cheap update of a Newton iteration whose Jacobian changes only on
        the diagonal (a reaction): nothing is compared or copied but the values
        (`update_operator` takes a whole matrix instead).
        """
        reference = self._reference
        if reference is None:
            raise ValueError(
                "update_diagonal needs a full update with every diagonal entry first"
            )
        self._find_diagonal_positions()
        if self._diagonal_positions is None:
            raise ValueError(
                "update_diagonal needs a full update with every diagonal entry first"
            )
        operator = sparse.csr_matrix(
            (reference.data.copy(), reference.indices, reference.indptr),
            shape=reference.shape,
        )
        diagonal = np.asarray(diagonal, dtype=float)
        operator.data[self._diagonal_positions] = diagonal
        self._take(operator, diagonal - reference.data[self._diagonal_positions])

    def _diagonal_change(self, operator: sparse.csr_matrix) -> np.ndarray | None:
        """``operator``'s diagonal minus the reference's, if nothing else changed."""
        reference = self._reference
        if (
            reference is None
            or reference.shape != operator.shape
            or not np.array_equal(reference.indptr, operator.indptr)
            or not np.array_equal(reference.indices, operator.indices)
        ):
            return None
        self._find_diagonal_positions()
        assert self._off_diagonal is not None
        off = self._off_diagonal
        if not np.array_equal(operator.data[off], reference.data[off]):
            return None
        return operator.diagonal() - reference.diagonal()

    def update_operator(
        self,
        matrix: sparse.spmatrix,
        *,
        symmetric: bool | None = None,
        singular: bool | None = None,
        copy: bool = True,
    ) -> None:
        """Take a new operator on the same unknowns, as `update` (see there).

        For callers that assemble the operator themselves, such as a Newton
        iteration adding a reaction to the diagonal; ``symmetric`` and ``singular``
        default to those of the last operator. ``copy=False`` keeps ``matrix``'s
        arrays instead of a copy, for a caller that does not change them
        afterwards (`update`: a `LinearSystem`'s matrix is replaced, not changed).
        """
        operator = sparse.csr_matrix(matrix, dtype=float, copy=copy)
        operator.sum_duplicates()
        if symmetric is not None:
            self.symmetric = bool(symmetric)
        if singular is not None:
            self.singular = bool(singular)
        self._take(operator, self._diagonal_change(operator))

    def _device_product(self, x: Any) -> Any:
        """``self.matrix @ x`` for a CuPy ``x``: by the cycle's kernel, else a segment sum."""
        on_device = self._on_device()
        if on_device is not None:
            return on_device.product(x, xp.get_array_module(x).empty_like(x))
        return self._device.product("matrix", self.matrix, x)

    @property
    def preconditioner(self) -> scipy.sparse.linalg.LinearOperator:
        """The V-cycle as a SciPy `LinearOperator`, as `AMGSolver.preconditioner`."""
        return self.as_linear_operator()

    def as_linear_operator(self) -> scipy.sparse.linalg.LinearOperator:
        """The V-cycle as a SciPy `LinearOperator` (a preconditioner ``M``)."""
        size = int(np.shape(self.matrix)[0])
        return scipy.sparse.linalg.LinearOperator(
            (size, size),
            matvec=self.cycle,  # pyright: ignore[reportCallIssue]
            dtype=float,  # pyright: ignore[reportCallIssue] (else SciPy runs a cycle to find it)
        )

    def _not_converged(self) -> RuntimeError:
        """The error of a CG that used up its iterations."""
        return RuntimeError(
            f"the multigrid solve did not converge in {self.max_iterations} "
            f"iterations (relative residual {self.residuals[-1]:.2e})"
        )

    def _conjugate_gradients(
        self, b: np.ndarray, size: float, norm: float
    ) -> np.ndarray:
        """Preconditioned CG from zero on the host, each step one compiled kernel.

        ``size`` is the norm of ``b``, ``norm`` the one that the tolerance refers to.
        """
        from patchwork.kernels.csr_cg_step import kernel

        x = np.zeros(b.size)
        # on the threads of the compiled cycle; beside SciPy's cycle on one
        threads = _usable(self.num_threads) if self._compiled is not None else 1
        matrix = self.matrix
        residual = np.array(b)
        direction, image = np.zeros(b.size), np.zeros(b.size)
        sums = np.zeros(3)
        for iteration in range(1, self.max_iterations + 1):
            z = self._scaled_cycle(residual, size)
            kernel(
                matrix.indptr, matrix.indices, matrix.data, threads,
                np.ascontiguousarray(z), direction, image, x, residual, sums,
            )  # fmt: skip
            size = float(np.sqrt(sums[2]))
            relative = size / norm
            self.residuals.append(relative)
            if relative <= self.rtol:
                self.iterations = iteration
                return x
        raise self._not_converged()

    def _device_conjugate_gradients(self, b: Any, norm: float) -> Any:
        """Preconditioned CG from zero on the device, for a CuPy ``b``."""
        module = xp.get_array_module(b)
        from patchwork.kernels.csr_cg_step import MOST_ENTRIES  # noqa: PLC0415

        on_device = self._on_device()
        if (
            on_device is None
            or on_device._operator is None
            or on_device._operator[2].size > MOST_ENTRIES
        ):
            product = self._device_product
            x = module.zeros(b.size)
            residual = b.copy()
            z = self.cycle(residual)
            direction = z.copy()
            rz = residual @ z
            for iteration in range(1, self.max_iterations + 1):
                image = product(direction)
                alpha = rz / (direction @ image)
                x += alpha * direction
                residual -= alpha * image
                relative = float(module.linalg.norm(residual)) / norm
                self.residuals.append(relative)
                if relative <= self.rtol:
                    self.iterations = iteration
                    return x
                z = self.cycle(residual)
                rz_next = residual @ z
                direction = z + (rz_next / rz) * direction
                rz = rz_next
            raise self._not_converged()
        from patchwork.kernels.csr_cg_step import kernel

        x = module.zeros(b.size)
        residual = b.copy()
        direction = module.zeros(b.size)
        image = module.zeros(b.size)
        sums = module.zeros(3)
        for iteration in range(1, self.max_iterations + 1):
            z = on_device(residual)
            kernel(*on_device._operator, 1, z, direction, image, x, residual, sums)
            relative = float(np.sqrt(float(sums[2]))) / norm
            self.residuals.append(relative)
            if relative <= self.rtol:
                self.iterations = iteration
                return x
        raise self._not_converged()

    def _gmres(self, b: np.ndarray, size: float, norm: float) -> np.ndarray:
        """Right-preconditioned GMRES (SciPy) from zero, for a non-symmetric operator."""
        x, info = scipy.sparse.linalg.gmres(
            self.matrix,
            b,
            rtol=self.rtol * (norm / size),
            atol=0.0,
            restart=50,
            maxiter=self.max_iterations,
            M=self.as_linear_operator(),
            # SciPy's value is relative to ``b``
            callback=lambda value: self.residuals.append(value * (size / norm)),
            callback_type="pr_norm",
        )
        self.iterations = len(self.residuals)
        if info != 0:
            raise RuntimeError(
                f"the multigrid solve did not converge in {self.max_iterations} "
                f"iterations (GMRES info {info})"
            )
        return x

    @sp.profile("patchwork.multigrid_solve", tags=PROFILE_TAGS)
    def solve(self, right_hand_side: np.ndarray) -> np.ndarray:
        """The unknowns for the right-hand side (of all rows), to ``rtol``.

        A singular operator (no Dirichlet face, no body) gets the right-hand side
        without its mean and gives the solution of zero volume-weighted mean.

        A CuPy right-hand side gets a CuPy solution: a symmetric operator is solved
        by CG on the device (the V-cycle's CUDA kernel with
        ``smoother="gauss-seidel"``), a non-symmetric one by GMRES on the host.
        """
        module = xp.get_array_module(right_hand_side)
        on_gpu = xp.is_gpu(right_hand_side)
        b = module.asarray(right_hand_side, dtype=float)
        if on_gpu and not self.symmetric:
            return xp.to_cupy(self.solve(xp.to_numpy(b)))
        if self.singular:
            b = b - b.mean()
        self.iterations = 0
        self.residuals = []
        norm = float(module.linalg.norm(b))

        def krylov(rest: Any, size: float) -> Any:
            if not self.symmetric:
                return self._gmres(rest, size, norm)
            if on_gpu:
                return self._device_conjugate_gradients(rest, norm)
            return self._conjugate_gradients(rest, size, norm)

        def product(x: Any) -> Any:
            return self._device_product(x) if on_gpu else self.matrix @ x

        if norm == 0.0:
            return module.zeros(b.size)
        threads = self.num_threads if self._compiled is not None and not on_gpu else 1
        with _blas_limited(threads):
            x = self.history.solve(b, norm, self.rtol, product, krylov)
        if self.singular:
            volumes = self._volumes
            if on_gpu:
                volumes = self._device.array("volumes", volumes)
            x -= (volumes @ x) / float(volumes.sum())
        return x


class MultigridBackend(Backend):
    """Geometric multigrid over the patches (`CompositeMultigrid`), on every rank.

    Any hierarchy, conditions, embedded bodies (GMRES) and the singular
    operators (the solution of zero volume-weighted mean). The tolerance is
    relative: a direct solver's answer to about ``rtol`` times the condition
    number. With `NodalPoisson.set_coefficient` the interpolations are kept
    and only the Galerkin operators are built again.

    ``warm_start=k`` starts each solve from the combination of the last ``k`` solutions
    with the smallest residual (`SolutionHistory`): fewer iterations for a source that
    changes smoothly in time, hardly any for the noise of particles. A solution then
    depends on the solves before it, within the tolerance; a new operator on the same
    unknowns keeps them with their images recomputed for it (`SolutionHistory.retarget`).

    The Chebyshev smoother solves along the strongly coupled lattice lines on the
    host when a level is strongly anisotropic, as the polar metric of the annulus
    makes it (`_Lines`); elsewhere it is point Jacobi.

    ``matrix_free`` lets `NodalPoisson` solve the lumped scheme of a Cartesian hierarchy in 2D
    or 3D without a matrix (`patchwork.solvers.stencil_multigrid`), with the same discrete
    operator, a much cheaper setup and less memory. Where that does not apply
    (`patchwork.solvers.stencil_multigrid.why_assembled`), or with ``False``, the operator and the
    coarse ones are assembled. By default they are too without a compiler, where the matrices of
    SciPy are faster than loops over the patches in NumPy; ``True`` takes the stencils there as well.
    """

    name = "multigrid"
    device = True

    def __init__(
        self,
        rtol: float = 1.0e-10,
        max_iterations: int = 200,
        smoothing_steps: int = 2,
        coarsest_unknowns: int = COARSEST_UNKNOWNS,
        smoother: str = "chebyshev",
        num_threads: int | None = None,
        warm_start: int = 0,
        matrix_free: bool | None = None,
    ) -> None:
        """The options of `CompositeMultigrid`, and ``matrix_free`` (see the class)."""
        self.matrix_free = matrix_free
        self.options: dict[str, Any] = {
            "rtol": rtol,
            "max_iterations": max_iterations,
            "smoothing_steps": smoothing_steps,
            "coarsest_unknowns": coarsest_unknowns,
            "smoother": smoother,
            "num_threads": num_threads,
            "warm_start": warm_start,
        }

    def unsupported(self, system: LinearSystem) -> str | None:
        """Every system: also the singular ones."""
        if system.mass == "centered":
            return (
                "geometric multigrid with point smoothing does not converge for the "
                "strongly anisotropic coefficients of mass='centered': "
                "use backend='lu' (or 'petsc' up to a ratio of about 1e4)"
            )
        return None

    def setup(self, system: LinearSystem) -> CompositeMultigrid:
        """Build the levels."""
        return CompositeMultigrid(system, **self.options)

    def setup_moved(
        self, system: LinearSystem, solver: Any, old: LinearSystem, change: SystemChange
    ) -> CompositeMultigrid | None:
        """The levels of ``system`` from ``solver``'s of ``old``, before some patches moved.

        ``None`` if they cannot serve: the solver has taken another operator since, or
        the Dirichlet faces (the coarse unknowns) differ.
        """
        faces = [
            {
                face
                for face, condition in one.faces.items()
                if isinstance(condition, Dirichlet)
            }
            for one in (old, system)
        ]
        if (
            type(solver) is not CompositeMultigrid
            or solver._system is not old
            or faces[0] != faces[1]
        ):
            return None
        return CompositeMultigrid(system, **self.options, _moved=(solver, change))

    def __repr__(self) -> str:
        """The backend and its options."""
        options = ", ".join(f"{key}={value!r}" for key, value in self.options.items())
        if self.matrix_free is not None:
            options += f", matrix_free={self.matrix_free}"
        return f"MultigridBackend({options})"


BACKENDS[MultigridBackend.name] = MultigridBackend
