r"""Cell-centered composite linear solves on a static patch hierarchy.

`CellOperator` solves $-\nabla\cdot(a\nabla u) + c\,u = f$ for one
value per *leaf cell* (a cell of a patch that no finer patch covers), with a
variable diffusion coefficient ``a`` (real, positive) and reaction ``c`` (real or
complex), in the Cartesian plane or in the axisymmetric r–z plane of the
hierarchy (``AMRHierarchy(geometry=...)``). On an orthogonal mapped hierarchy
(the identity and the annulus) the faces take the orthogonal two-point flux. On
a non-orthogonal map (Colella, core-disc, tokamak) the face flux is the physical
normal area vector dotted with a physical gradient reconstructed from the two
cells across the face and the tangential differences of their neighbours, second
order on smooth fields including at the kinks of the core-disc and tokamak maps;
that path is 2D, on uniform or symmetric coarse–fine hierarchies, with periodic
and Dirichlet or Neumann sides. In r–z it also takes the curl-curl of an azimuthal vector component,
$\nabla\times(a\nabla\times A_\phi\hat\phi) = -a(\nabla^2 - 1/r^2)A_\phi$ for
constant ``a``, the operator of a magnetoquasistatic field driven by azimuthal
currents (``component="azimuthal"``).

Away from coarse–fine faces, on a Cartesian, r–z or orthogonal mapped hierarchy
with ``coarse_fine="symmetric"`` everywhere, the operator is assembled from an
energy, so it is symmetric (complex symmetric, not Hermitian, for a complex
``c``):

$$
E(u) = \sum_\text{faces} a_f\,c_f\,(v_f^\top u)^2 + \sum_\text{cells} c_i V_i u_i^2,
$$

where across a face between two cells of one size $v_f^\top u = w_+u_+ -
w_-u_-$ and $c_f$ is the face area over the distance of the centres.
Two treatments of a coarse–fine face are there; both interpolate the coarse
value along the face. ``coarse_fine="symmetric"``, the only one on a mapped
hierarchy and its default, keeps the energy: the value is interpolated to
the middle of the fine face, quadratically from the coarse cell and its two
neighbours along the face (linearly or not at all where they are missing), so
the face difference is consistent; the coarse cells then share that face's
coupling by the interpolation weights. The operator stays symmetric, which
makes an energy balance (power absorbed equals power delivered) hold to
round-off, and is second order in the mean; next to a coarse–fine edge the
error is first order, since the difference of the fine centre and the coarse
value is centred a quarter cell off the face. In 1D a face is a point, and the
coarse value is that of the coarse cell itself. In 3D a face has two directions
along it: the coarse value is the coarse cell's plus the quadratic corrections
along each of them (five coarse cells), exact for fields quadratic along each
direction separately and second order otherwise. ``coarse_fine="conservative"``,
the default elsewhere, instead builds a fine ghost value beyond the face,
quadratic through the two fine cells and the interpolated coarse value, and adds
that face flux to the fine cell and takes it from the coarse one: second order
everywhere and conservative face by face, but not symmetric. The weights are $w = 1$ for a
scalar, and for an azimuthal component across a radial face $w = r$ (the
axial field is $(1/r)\,\partial_r(rA)$) with $c_f$ divided by
$r_f r_m$, the face's radius times the mean radius of the two values (which is
$r_f^2$ only midway between them). On the axis an azimuthal component vanishes: the half cell
between the axis and the first centre, where it grows linearly, adds
$4\pi\,\Delta z\,a\,u^2$ (without it the curl-free $1/r$ field is
nearly free next to the axis).

Faces of the domain take `Dirichlet` values (at the
middle of each boundary face, half a cell from the centre) or
`Neumann` gradients, as for
`NodalPoisson`; periodic axes take none, nor does the
axis of a cylindrical domain. Bodies inside the domain
(`EmbeddedDirichlet`) hold the cells whose centres they
contain at their value; across a face from a free cell to a body cell the
surface is located along the line of the centres and the free cell couples to
the surface value at its distance. A floating body (`EmbeddedFloating`)
is one more unknown, its uniform value ``U``: its surface couplings enter the
energy as $s\,(w\,u - w_s U)^2$, so its row is the net flux into it, set to
the body's ``source`` (the integral of ``f`` over it; zero for an isolated
conductor), and its couplings are symmetric. `cell_body` makes a body of
leaf cells given by a mask, with its surface on their faces.

`CellOperator.gradient` and `CellOperator.curl` differentiate a
solution with the operator's own faces: every face gives the difference of its two
values (the weighted ones, ``w u``) over their distance, located half way between
them, with the same coarse–fine interpolation as the operator, the surfaces of the
bodies and the conditions of the domain's faces; a cell takes, along each axis,
the linear interpolation to its centre of the (face-length weighted) estimates on
its two sides. That is exact for linear fields and for the uniform axial field
``A_phi = B r / 2``, and second order on smooth ones.
"""

from __future__ import annotations

import math
import warnings
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg
import scope_profiler as sp
from methodcard import ConvergenceProblem, method

from patchwork._profiling import PROFILE_TAGS
from patchwork.solvers.backends import (
    AMGBackend,
    Backend,
    DeviceOperators,
    LUBackend,
    PetscBackend,
    one_blas_thread,
)
from patchwork.solvers.cell_fast import (
    ROUNDING,
    CompiledCellCycle,
    CompiledCellSolver,
    NotConvergedError,
    ZeroDiagonalError,
    central_nested_eligible,
    parse_conditions,
)
from patchwork.solvers.device_krylov import Basis, gmres_cycle
from patchwork.solvers.distributed_multigrid import threads_per_rank
from patchwork.solvers.multigrid import (
    COARSEST_UNKNOWNS,
    DENSE_COARSEST,
    VCycle,
    _moved_bounds,
    _moved_galerkin,
    _num_threads,
    _usable,
    coarser_hierarchies,
    without_finest,
)
from patchwork.solvers.reuse import (
    CellSystemChange,
    LevelChange,
    copy_solver,
    hierarchy_layout,
    require_layout,
    require_scalars,
)
from patchwork.solvers.warm_start import SolutionHistory
from patchwork.spaces.boundaries import (
    FACES,
    INNER,
    Body,
    Dirichlet,
    EmbeddedDirichlet,
    EmbeddedFloating,
    Neumann,
    _surface_crossing,
    faces_of,
)
from patchwork.spaces.cells import CellValue, CompositeCells
from patchwork.spaces.leaves import span_along
from patchwork.spaces.mass import index_type
from patchwork.spaces.moves import (
    CellChange,
    PatchMove,
    inverse,
    is_identity,
    renumbering,
    same_among_kept,
    spliced,
)

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import AMRHierarchy

COMPONENTS = ("scalar", "azimuthal")
#: The corrections a solve with a reused factorization may take before the
#: operator is factorized again (`CellOperator`, ``reuse_factorization``).
MAX_REUSE_ITERATIONS = 8
#: The share of the base cells in and next to a move above which every row is
#: assembled again (`CellOperator.rebuild`).
MAX_ASSEMBLED_SHARE = 0.6


def _orthogonal_mapped(cells: CompositeCells) -> bool:
    """Whether the map's coordinate lines meet at right angles in every leaf cell."""
    mapping = cells.hierarchy.map
    assert mapping is not None
    metric = mapping.metric(cells._logical_centers(cells.lattice, cells.span))
    ndim = cells.hierarchy.ndim
    for a in range(ndim):
        for b in range(a + 1, ndim):
            scale = np.sqrt(metric[a, a] * metric[b, b])
            if np.any(np.abs(metric[a, b]) > 1.0e-12 * scale):
                return False
    return True


def _face_points(
    ndim: int, axis: int, position: np.ndarray, middle: np.ndarray
) -> tuple[np.ndarray, ...]:
    """The middle of faces normal to ``axis``, one array per axis: ``(x,)``, ``(x, y)`` or ``(x, y, z)``.

    In 3D ``middle`` is ``(m, 2)``, along the two other axes in increasing order.
    """
    if ndim == 1:
        return (position,)
    if ndim == 3:
        others = iter(middle.T)
        return tuple(position if a == axis else next(others) for a in range(3))
    return (position, middle) if axis == 0 else (middle, position)


def _extent(count: np.ndarray) -> np.ndarray:
    """The size of faces in finest-lattice faces: ``count``, its product in 3D."""
    count = np.asarray(count)
    return count.prod(axis=1).astype(float) if count.ndim == 2 else count.astype(float)


def _adjoint_solve(rows: list[np.ndarray], rhs: np.ndarray) -> np.ndarray:
    """Solve ``A^T y = rhs`` in batches, ``rows`` the rows of ``A``.

    Falls back to the pseudoinverse on the rows where ``A`` is close to
    singular, so degenerate faces behave as with ``np.linalg.pinv``.
    """
    count, ndim = rhs.shape
    out = np.empty((count, ndim))
    if not count:
        return out
    if ndim == 2:
        r0, r1 = rows
        det = r0[:, 0] * r1[:, 1] - r0[:, 1] * r1[:, 0]
        scale = np.hypot(r0[:, 0], r0[:, 1]) * np.hypot(r1[:, 0], r1[:, 1])
        good = np.abs(det) > 1.0e-12 * scale
        safe = np.where(good, det, 1.0)
        out[:, 0] = (rhs[:, 0] * r1[:, 1] - rhs[:, 1] * r1[:, 0]) / safe
        out[:, 1] = (r0[:, 0] * rhs[:, 1] - r0[:, 1] * rhs[:, 0]) / safe
    else:
        r0, r1, r2 = rows
        c1 = np.cross(r1, r2)
        c2 = np.cross(r2, r0)
        c0 = np.cross(r0, r1)
        det = np.einsum("fc,fc->f", r0, c1)
        scale = (
            np.linalg.norm(r0, axis=1)
            * np.linalg.norm(r1, axis=1)
            * np.linalg.norm(r2, axis=1)
        )
        good = np.abs(det) > 1.0e-12 * scale
        safe = np.where(good, det, 1.0)
        out[:, 0] = np.einsum("fc,fc->f", rhs, c1) / safe
        out[:, 1] = np.einsum("fc,fc->f", rhs, c2) / safe
        out[:, 2] = np.einsum("fc,fc->f", rhs, c0) / safe
    bad = ~good
    if bad.any():
        a = np.stack([row[bad] for row in rows], axis=1)
        inverse = np.linalg.pinv(a)
        out[bad] = np.einsum("fc,fci->fi", rhs[bad], inverse)
    return out


_NONORTHOGONAL_CACHE: weakref.WeakKeyDictionary[Any, dict[tuple, dict[str, Any]]] = (
    weakref.WeakKeyDictionary()
)
#: Per hierarchy and layout: whether a mapped hierarchy is orthogonal at the leaf
#: centres and its leaf-cell volumes, shared by the operators on the same layout.
_MAPPED_LAYOUT_CACHE: weakref.WeakKeyDictionary[Any, dict[tuple, dict[str, Any]]] = (
    weakref.WeakKeyDictionary()
)


def _evaluate_complex(value: Any, *coordinates: np.ndarray) -> np.ndarray:
    """A face value at points (one array per axis), complex allowed."""
    result: Any = value(*coordinates) if callable(value) else value
    dtype = complex if np.iscomplexobj(result) else float
    return np.broadcast_to(np.asarray(result, dtype=dtype), coordinates[0].shape).copy()


def _is_symmetry(condition: Dirichlet | Neumann | None) -> bool:
    """Whether a face condition is a zero gradient, across which a field is mirrored."""
    return (
        isinstance(condition, Neumann)
        and not callable(condition.gradient)
        and bool(condition.gradient == 0.0)
    )


def _taken(value: Any, chosen: np.ndarray) -> Any:
    """The entries ``chosen`` of the arrays in ``value``, whose names stay."""
    if isinstance(value, tuple):
        return tuple(_taken(item, chosen) for item in value)
    return value[chosen] if isinstance(value, np.ndarray) else value


def _joined(values: list[Any]) -> Any:
    """The arrays in ``values`` one after the other; a name is that of the first."""
    first = values[0]
    if isinstance(first, tuple):
        return tuple(_joined(list(items)) for items in zip(*values, strict=True))
    return np.concatenate(values) if isinstance(first, np.ndarray) else first


def _solve(
    factorization: Any, right_hand_side: np.ndarray, complex_matrix: bool
) -> np.ndarray:
    """Solve with a real or complex LU for a real or complex right-hand side."""
    if not complex_matrix and np.iscomplexobj(right_hand_side):
        real = factorization.solve(np.ascontiguousarray(np.real(right_hand_side)))
        if not np.any(np.imag(right_hand_side)):
            return real
        imag = factorization.solve(np.ascontiguousarray(np.imag(right_hand_side)))
        return real + 1j * imag
    return factorization.solve(right_hand_side)


#: From this share of a cell's diagonal on that a negative reaction takes away, the LU orders
#: with ``COLAMD``. The LU then pivots off the diagonal, which ``MMD_AT_PLUS_A`` does not
#: foresee: at a share of 1 on 100 x 100 cells it takes 7 s and 30 million entries, ``COLAMD``
#: 0.02 s and 0.8 million. Below it ``COLAMD`` has up to twice the entries. The larger the
#: mesh, the earlier it pays: from about 0.05 on 100 x 100 and 0.01 on 500 x 500 cells; on
#: 830 x 830 ``MMD_AT_PLUS_A`` takes 7 s at 0.01 (``COLAMD`` 5 s) and over 45 s at 0.02.
COLAMD_REACTION = 0.01

#: The condition number from which an operator with a negative reaction is refused as singular:
#: about two digits of the solution would be right. Singular ones have at least 8e13 on up to
#: 830 x 830 cells, a reaction 1e-13 away from an eigenvalue has 1e13.
SINGULAR_CONDITION = 2.0e13


def _condition(factorization: Any, matrix: Any) -> float:
    """The condition number of ``matrix`` with its rows and columns scaled, by inverse iteration.

    Two steps from a random vector: one leaves it 1e3 too small if a single vector of
    many is in the null space.
    """
    size = matrix.shape[0]
    rows = np.bincount(matrix.indices, weights=np.abs(matrix.data), minlength=size)
    scale = np.sqrt(rows)
    vector = np.random.default_rng(0).standard_normal(size).astype(matrix.dtype)
    growth = 0.0
    for _ in range(2):
        vector = scale * factorization.solve(
            scale * vector / float(np.linalg.norm(vector))
        )
        growth = float(np.linalg.norm(vector))
        if not np.isfinite(growth):
            return np.inf
    return growth


def _cancelled(matrix: Any) -> int:
    """The rows whose diagonal is zero, up to rounding, beside their other entries."""
    diagonal = np.abs(matrix.diagonal())
    if not np.any(diagonal <= 1.0e-12 * np.abs(matrix.data).max(initial=0.0)):
        return 0
    rows = np.asarray(abs(matrix).sum(axis=1)).ravel()
    return int(np.count_nonzero((diagonal <= 1.0e-12 * rows) & (rows > 0.0)))


#: Up to this many unknowns in 1D and 2D `CellOperator(backend="auto")` takes the LU where
#: the compiled multigrid does not fit, above it the multigrid of assembled levels. A solve
#: with the LU is 14 times faster at 250000; at 631000 the first solve, with the setup, takes
#: as long as the multigrid's, at a million 1.4 times as long with 3 times the memory.
AUTO_LU_UNKNOWNS = 700_000

#: The same in 3D, where the fill of the LU grows much faster: with a body its setup
#: takes 1.2 times as long as the multigrid's at 19000 and 1.6 times at 31000, where it
#: pays off after 11 solves; at 64000 it takes 4.5 times as long, with 4 times the memory.
AUTO_LU_UNKNOWNS_3D = 20_000

#: The limit once a source was a CuPy array: the multigrid solves it on the device, the LU
#: on the host. Above it the LU is factorized at the first host solve, not before.
AUTO_LU_UNKNOWNS_ON_DEVICE = 4096

#: The limit on several ranks, where only rank 0 runs the multigrid and every rank has
#: the LU: on 2 ranks with one thread each the multigrid takes 1.2 to 1.6 times the LU's
#: solve at 23000 cells, 1.3 times at 32000 and 1.0 to 1.2 times from 40000 to 55000. Its
#: setup is at least 10 times faster, but below the limit no rank waits for another.
AUTO_LU_UNKNOWNS_ON_RANKS = 40000

#: What `CellOperator(backend="auto")` counts to leave the compiled multigrid for the LU: a
#: solve of the LU takes as long as about 6 iterations of the multigrid (3 to 9 on one
#: thread), and as 16 (8 to 34) with more threads above `AUTO_THREADED_CELLS` cells.
#: Counted and not timed, so that a run repeats itself and every rank decides alike.
AUTO_LU_SOLVE = 6.0
AUTO_LU_SOLVE_THREADED = 16.0
AUTO_THREADED_CELLS = 65_000

#: The setup of the LU, assembly included, in solves of the LU (23 to 51). ``"auto"`` goes on
#: with the LU once the solves with one coefficient have cost this much more than the LU's:
#: after 7 to 22 solves with a jump of 100 in the coefficient on one thread.
AUTO_LU_SETUP = 32.0

#: Solves of up to this many iterations do not count: smooth coefficients take 7 or 8, where
#: the LU gains little and needs about 10 times the memory.
AUTO_FAST_ITERATIONS = 11

#: Below this many leaf cells the compiled structured-cell solver is not used:
#: the compact Python multigrid has less setup and is the reference on small meshes.
#: On one thread the LU's solve is 2 times faster at 4096 cells, 1.5 to 2.2 at 16000, 0.8 to
#: 1.4 from 40000 to 260000 and 1.6 to 1.9 at 324000. But it pays off only after about 40
#: solves or more, and takes 9 to 28 times as long with a new coefficient before every solve.
#: With a jump of 100 in the coefficient it is 3 to 6 times faster and pays off after 8 to 16
#: solves, and a new coefficient takes 4 to 9 times as long. It needs about 10 times the memory.
FAST_MULTIGRID_MIN_CELLS = 4096


@dataclass(frozen=True)
class CellSystem:
    """An assembled cell operator as the iterative backends receive it.

    Attributes:
        matrix: The operator on the unknowns (free cells, then floating bodies).
        cells: The `CompositeCells` of the hierarchy.
        free: Leaf-cell numbers of the free cells.
        num_unknowns: Number of unknowns, floating bodies included.
        floating: Number of floating bodies.
        embedded: The bodies of the operator.
        symmetric: Whether the matrix is symmetric (``coarse_fine="symmetric"``,
            or no coarse–fine face makes the conservative variant unsymmetric).
        complex: Whether the matrix has complex entries.
        comm: The communicator of the hierarchy.
    """

    matrix: Any
    cells: CompositeCells
    free: np.ndarray
    num_unknowns: int
    floating: int
    embedded: tuple[Body, ...]
    symmetric: bool
    complex: bool
    comm: Any
    singular: bool = False


def _ranks(comm: Any) -> int:
    """The number of ranks of ``comm``, one without a communicator."""
    return 1 if comm is None else int(comm.Get_size())


#: Why a cell multigrid refuses several ranks.
ONE_RANK = (
    "the cell multigrid of assembled levels runs on one rank; on several ranks only the "
    "compiled one does, with its default options, on one centred n x n patch per level with "
    f"more than {FAST_MULTIGRID_MIN_CELLS} cells, a constant reaction, constant conditions "
    "and no bodies: use backend='auto' or 'lu'"
)


def _cell_prolongation(
    coarse: CompositeCells,
    fine: CompositeCells,
    fine_free: np.ndarray,
    coarse_lookup: np.ndarray,
) -> sparse.csr_matrix:
    """Bilinear interpolation from the coarse free cells to the fine free cells.

    Every fine cell centre lies in a coarse leaf cell ``c``. Along each axis it
    interpolates linearly between the centre of ``c`` and that of the coarse
    neighbour beyond the face on the side of the fine centre (a tensor
    product); at a wall, a body or a missing neighbour the weight stays on
    ``c``. On a mapped hierarchy with the same map at both levels the
    interpolation is in logical coordinates, where the cells are boxes.
    ``coarse_lookup`` maps a coarse leaf-cell number to its unknown column, or
    -1 where the coarse cell is solid/not an unknown.
    """
    ndim = fine.hierarchy.ndim
    mapped = (
        fine.mapped and coarse.mapped and fine.hierarchy.map is coarse.hierarchy.map
    )
    if mapped:
        # interpolate in logical coordinates, where the map's cells are boxes
        points = fine.logical_lower[fine_free] + 0.5 * fine.logical_span[fine_free]
        centre_all = coarse.logical_lower + 0.5 * coarse.logical_span
        size_all = coarse.logical_span

        def locate(values: np.ndarray) -> np.ndarray:
            return coarse.locate_logical(values.T)

    else:
        points = fine.centers[fine_free]
        centre_all = coarse.centers
        size_all = coarse.sizes

        def locate(values: np.ndarray) -> np.ndarray:
            return coarse.locate(values.T)

    count = points.shape[0]
    columns = int(np.count_nonzero(coarse_lookup >= 0))
    if count == 0:
        return sparse.csr_matrix((0, columns))
    containing = locate(points)
    valid = containing >= 0
    containing = np.where(valid, containing, 0)
    neighbours: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    for axis in range(ndim):
        centre = centre_all[containing, axis]
        sign = np.where(points[:, axis] >= centre, 1.0, -1.0)
        size = size_all[containing, axis]
        probe = centre_all[containing].copy()
        probe[:, axis] += sign * (0.5 * size + 1.0e-9 * size)
        neighbour = locate(probe)
        available = (neighbour >= 0) & (neighbour != containing)
        neighbour = np.where(available, neighbour, containing)
        far = centre_all[neighbour, axis]
        difference = far - centre
        with np.errstate(divide="ignore", invalid="ignore"):
            weight = np.where(
                available & (np.abs(difference) > 0.0),
                (points[:, axis] - centre) / difference,
                0.0,
            )
        neighbours.append(neighbour)
        weights.append(np.clip(weight, 0.0, 1.0))
    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    vals_list: list[np.ndarray] = []
    for mask in range(1 << ndim):
        bits = [(mask >> axis) & 1 for axis in range(ndim)]
        weight = np.ones(count)
        for axis, bit in enumerate(bits):
            weight *= weights[axis] if bit else (1.0 - weights[axis])
        if sum(bits) > 1:
            probe = centre_all[containing].copy()
            for axis, bit in enumerate(bits):
                if bit:
                    direction = np.sign(
                        centre_all[neighbours[axis], axis]
                        - centre_all[containing, axis]
                    )
                    size = size_all[containing, axis]
                    probe[:, axis] += direction * (0.5 * size + 1.0e-9 * size)
            cells = locate(probe)
            cells = np.where(cells >= 0, cells, containing)
        else:
            cells = containing.copy()
            for axis, bit in enumerate(bits):
                if bit:
                    cells = neighbours[axis]
        column = coarse_lookup[cells]
        keep = valid & (weight != 0.0) & (column >= 0)
        rows_list.append(np.flatnonzero(keep))
        cols_list.append(column[keep])
        vals_list.append(weight[keep])
    return sparse.csr_matrix(
        (
            np.concatenate(vals_list),
            (np.concatenate(rows_list), np.concatenate(cols_list)),
        ),
        shape=(count, columns),
    )


def _places(cells: CompositeCells, free: np.ndarray) -> np.ndarray:
    """The unknown of every leaf cell, -1 for the cells that are not ``free``."""
    places = np.full(cells.num_cells, -1, dtype=np.int64)
    places[free] = np.arange(free.size)
    return places


def _coarse_free_cells(cells: CompositeCells, embedded: tuple[Body, ...]) -> np.ndarray:
    """Free leaf cells of a coarse level: their centres are in no body."""
    if not embedded:
        return np.arange(cells.num_cells)
    owner = np.full(cells.num_cells, -1, dtype=np.int64)
    points = cells.centers.T
    for number, body in enumerate(embedded):
        owner[np.asarray(body.inside(points), dtype=bool)] = number
    return np.nonzero(owner < 0)[0]


def _cell_level_coordinates(
    cells: CompositeCells, free: np.ndarray
) -> np.ndarray | None:
    """Integer lattice coordinates of a uniform cell level, else ``None``.

    Fine and coarse leaf cells at different levels share no lattice indexing, so
    only a level whose free cells all have the same span is coloured or smoothed
    along lattice lines.
    """
    if not free.size:
        return None
    span = cells.span[free]
    if not np.all(span == span[0]):
        return None
    return np.asarray(cells.index[free])


class CellMultigrid:
    r"""Cell-centred geometric multigrid preconditioning CG or GMRES.

    The coarse spaces are the `CompositeCells` of the coarser hierarchies
    (`coarser_hierarchies`), with bilinear prolongation from their cell centres
    to the fine ones (in logical coordinates on a mapped hierarchy); floating
    bodies keep one unknown at every level, mapped by the identity. The coarse operators are the Galerkin products $P^\top A P$
    via `patchwork.solvers.multigrid.VCycle`, smoothed by Chebyshev—Jacobi
    (the default, fast in NumPy, along lattice lines on strongly anisotropic mapped
    levels) or multicolour Gauss--Seidel. Symmetric
    operators use CG, unsymmetric ones GMRES, both from zero to ``rtol``.

    The base level is coarsened until it has at most ``coarsest_unknowns`` cells, which
    are solved directly. A large limit is slow in 3D: the LU of 32768 cells takes 20 s.

    A CuPy right-hand side is solved on the device by the same iterations. The levels
    go on there until the coarsest has a dense inverse (`COARSEST_UNKNOWNS`), however
    large ``coarsest_unknowns`` is: its LU would run on the host in every cycle.

    Attributes:
        matrix: The finest operator.
        iterations: The Krylov iterations of the last solve.
        residuals: The relative residual after each iteration of the last solve.
        last_residual: The last relative residual computed.
    """

    def _build_spaces(
        self,
        system: CellSystem,
        coarsest_unknowns: int,
        spaces: list[tuple[CompositeCells, np.ndarray]],
    ) -> list[sparse.csr_matrix]:
        """The coarse spaces below ``spaces``, added to it, and their interpolations."""
        floating = int(system.floating)
        interpolations: list[sparse.csr_matrix] = []
        fine_cells, fine_free = (
            spaces[-1] if spaces else (system.cells, np.asarray(system.free))
        )
        hierarchies = coarser_hierarchies(system.cells.hierarchy, coarsest_unknowns)
        for hierarchy in hierarchies[len(spaces) :]:
            coarse_cells = CompositeCells(hierarchy)
            coarse_free = _coarse_free_cells(coarse_cells, system.embedded)
            if not coarse_free.size and not floating:
                break
            prolongation = _cell_prolongation(
                coarse_cells, fine_cells, fine_free, _places(coarse_cells, coarse_free)
            )
            if floating:
                prolongation = sparse.csr_matrix(
                    sparse.block_diag(
                        (prolongation, sparse.identity(floating, format="csr")),
                        format="csr",
                    )
                )
            interpolations.append(prolongation)
            spaces.append((coarse_cells, coarse_free))
            fine_cells, fine_free = coarse_cells, coarse_free
        return interpolations

    def _move_spaces(
        self, system: CellSystem, old: CellMultigrid, change: CellSystemChange
    ) -> tuple[list[sparse.csr_matrix], list[LevelChange], list[np.ndarray]] | None:
        """The coarse spaces after some patches moved, from those of ``old``.

        A coarse space without a patch that came or went is the old one. The
        interpolation to a cell looks at the coarse cell around its centre and at that
        one's neighbours: it changes only if the cell is new, or if a coarse cell came
        or went in the base cells next to its own. Returns the interpolations, the
        change of every level's unknowns (the finest first; the rows of the coarse
        ones are filled in by `_take_moved`) and the new or changed rows of every
        interpolation. ``None`` if a coarse cell that stays is in a body now and was not
        before, or the other way round (a body whose shape changed).
        """
        move, floating = change.move, int(system.floating)
        fine_cells, fine_free = system.cells, np.asarray(system.free)
        changes: list[LevelChange] = [change]
        interpolations, points = [], []
        above = move  # that of the finer level
        for depth, (old_cells, old_free) in enumerate(old._spaces):
            top = move.finest - 1 - depth
            fresh = changes[-1].source < 0
            if top >= move.lowest:
                below = CellChange(move.restricted(top), old_cells)
                coarse_cells = CompositeCells(
                    without_finest(system.cells.hierarchy, top), change=below
                )
                coarse_free = _coarse_free_cells(coarse_cells, system.embedded)
                if not same_among_kept(old_free, coarse_free, below.to_new):
                    return None
                numbers = renumbering(old_free, coarse_free, below.to_new)
                near = move.near(below.move.region)
                fresh[: fine_free.size] |= above.cells_in(
                    near, fine_cells.lattice[fine_free]
                )
                above = below.move
            else:
                coarse_cells, coarse_free = old_cells, old_free
                if system.embedded and not np.array_equal(
                    _coarse_free_cells(old_cells, system.embedded), old_free
                ):
                    return None
                numbers = np.arange(old_free.size)
            if not coarse_free.size and not floating:
                break
            numbers = np.concatenate(
                (numbers, coarse_free.size + np.arange(floating, dtype=np.int64))
            )
            columns = coarse_free.size + floating
            before = old.vcycle.interpolations[depth]
            if (
                fresh.any()
                or not is_identity(changes[-1].source, int(np.shape(before)[0]))
                or not is_identity(numbers, columns)
            ):
                rows = _cell_prolongation(
                    coarse_cells,
                    fine_cells,
                    fine_free[fresh[: fine_free.size]],
                    _places(coarse_cells, coarse_free),
                )
                rows = sparse.csr_matrix(
                    (rows.data, rows.indices, rows.indptr),
                    shape=(int(np.shape(rows)[0]), columns),
                )
                kept = np.where(fresh, -1, changes[-1].source)
                interpolations.append(spliced(before, rows, kept, numbers))
            else:
                interpolations.append(before)
            points.append(fresh)
            changes.append(
                LevelChange(numbers, inverse(numbers, columns), np.zeros(0, dtype=bool))
            )
            self._spaces.append((coarse_cells, coarse_free))
            fine_cells, fine_free = coarse_cells, coarse_free
        return interpolations, changes, points

    def _take_moved(
        self, old: CellMultigrid, changes: list[LevelChange], points: list[np.ndarray]
    ) -> None:
        """The levels of the operator, from those of ``old`` outside the changed rows."""
        cycle = old.vcycle
        old_operators = [
            *(level.matrix for level in cycle.levels),
            cycle._coarsest_operator,
        ]
        operators = [self.matrix]
        for depth, interpolation in enumerate(self.vcycle.interpolations):
            coarse, changes[depth + 1].rows = _moved_galerkin(
                (cycle.interpolations[depth], old_operators[depth + 1]),
                interpolation,
                points[depth],
                operators[-1],
                changes[depth],
                changes[depth + 1],
                nodal=False,
            )
            operators.append(coarse)
            self.coarse_rows.append(int(changes[depth + 1].rows.sum()))
        intervals = [
            _moved_bounds(level, matrix, change.rows, depth)
            for depth, (level, matrix, change) in enumerate(
                zip(cycle.levels, operators, changes, strict=False)
            )
        ]
        self.vcycle.take_levels(operators, intervals)

    def _build_compiled_cycle(self) -> None:
        """Keep the compiled Chebyshev cycle when its conditions hold."""
        self._compiled_cycle = None
        cycle = self.vcycle
        if (
            cycle.smoother != "chebyshev"
            or cycle.num_levels < 2
            or cycle.singular
            or np.shape(cycle._coarsest_operator)[0] > DENSE_COARSEST
        ):
            return
        if any(getattr(level, "_lines", None) is not None for level in cycle.levels):
            return
        self._compiled_cycle = CompiledCellCycle(cycle)

    def __init__(
        self,
        system: CellSystem,
        *,
        rtol: float = 1.0e-10,
        max_iterations: int = 200,
        smoothing_steps: int = 2,
        coarsest_unknowns: int = COARSEST_UNKNOWNS,
        smoother: str = "chebyshev",
        num_threads: int | None = None,
        warm_start: int = 0,
        _moved: tuple[CellMultigrid, CellSystemChange] | None = None,
    ) -> None:
        """Build the coarse spaces, interpolations and Galerkin operators."""
        if system.complex or np.iscomplexobj(system.matrix):
            raise ValueError("geometric multigrid solves real operators")
        self.rtol = float(rtol)
        self.max_iterations = int(max_iterations)
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        self.matrix = sparse.csr_matrix(system.matrix, dtype=float)
        self.symmetric = bool(system.symmetric)
        #: The solutions that the next solve starts from (``warm_start``).
        self.history = SolutionHistory(warm_start)
        self.iterations = 0
        self.updates = 0
        self.residuals: list[float] = []
        self.last_residual = 0.0
        #: The cells and free cells of the coarse spaces, the finest first: what a
        #: solver on a moved hierarchy takes over.
        self._spaces: list[tuple[CompositeCells, np.ndarray]] = []
        # what the levels of the device need of the system, which are made at the first
        # CuPy right-hand side: their interpolations, and their cycle
        self._geometry = replace(system, matrix=None)
        self._further: list[sparse.csr_matrix] | None = None
        self._deep: VCycle | None = None
        self._device = DeviceOperators()
        self._basis = Basis()
        #: The rows of every coarse operator that were multiplied out, the finest
        #: first: fewer than all after a move, none listed for a fresh setup.
        self.coarse_rows: list[int] = []
        changes: list[LevelChange] = []
        points: list[np.ndarray] = []
        spaces = None if _moved is None else self._move_spaces(system, *_moved)
        if spaces is None:
            _moved = None
            self._spaces = []
            interpolations = self._build_spaces(system, coarsest_unknowns, self._spaces)
        else:
            interpolations, changes, points = spaces
        if smoother == "gauss-seidel" or system.cells.mapped:
            coordinates: list[Any] = [
                _cell_level_coordinates(cells, np.asarray(free))
                for cells, free in ((system.cells, system.free), *self._spaces)
            ]
        else:
            coordinates = []
        self.vcycle = VCycle(
            interpolations,
            coordinates,
            smoother=smoother,
            smoothing_steps=int(smoothing_steps),
            num_threads=_num_threads() if num_threads is None else int(num_threads),
            nodal=False,
        )
        if _moved is None:
            self.vcycle.take_levels([self.matrix])
        else:
            self._take_moved(_moved[0], changes, points)
        self._compiled_cycle: CompiledCellCycle | None = None
        self._build_compiled_cycle()

    def _cycle(self, vector: np.ndarray) -> np.ndarray:
        """One V-cycle from zero, compiled when available."""
        if self._compiled_cycle is not None:
            return self._compiled_cycle.cycle(vector)
        return self.vcycle.cycle(vector)

    def update(self, system: CellSystem) -> None:
        """Take a new operator on the same unknowns, keeping the multigrid spaces.

        The interpolations stay; the finest operator and the coarse Galerkin
        operators of the new matrix are rebuilt on the same spaces (the
        smoother bounds, colouring and compiled layout are reused when the
        pattern is unchanged). The Krylov iteration solves the new matrix to
        ``rtol``.
        """
        self.symmetric = bool(system.symmetric)
        self.history.clear()
        self.matrix = sparse.csr_matrix(system.matrix, dtype=float)
        self.vcycle.matrix = self.matrix  # pyright: ignore[reportAttributeAccessIssue]
        self.vcycle.take_levels([self.matrix])
        self._build_compiled_cycle()
        self._deep = None
        self.updates += 1

    def _device_vcycle(self) -> VCycle:
        """The cycle for CuPy vectors: `vcycle`, with more levels if its coarsest is large."""
        cycle = self.vcycle
        coarsest = cycle._coarsest_operator
        if cycle.smoother != "chebyshev" or np.shape(coarsest)[0] <= DENSE_COARSEST:
            return cycle
        if self._deep is None:
            if self._further is None:
                self._further = self._build_spaces(
                    self._geometry, COARSEST_UNKNOWNS, list(self._spaces)
                )
            if not self._further:
                return cycle
            deep = VCycle(
                [*cycle.interpolations, *self._further],
                [],
                smoother=cycle.smoother,
                smoothing_steps=cycle.smoothing_steps,
                num_threads=cycle.num_threads,
                nodal=False,
            )
            bounds: list[tuple[float, float] | None] = [
                (level.lower, level.upper) for level in cycle.levels
            ]
            deep.take_levels(
                [*(level.matrix for level in cycle.levels), coarsest],
                bounds + [None] * len(self._further),
            )
            self._deep = deep
        return self._deep

    def _device_product(self, cycle: VCycle) -> Callable[[Any], Any]:
        """The product of `matrix` with a CuPy vector."""
        on_device = cycle._on_device()
        if on_device is None:
            return lambda x: self._device.product("matrix", self.matrix, x)
        return lambda x: on_device.product(x, xp.get_array_module(x).empty_like(x))

    def _conjugate_gradients(self, b: Any, norm: float) -> Any:
        """Preconditioned CG from zero, on the device for a CuPy ``b``."""
        module = xp.get_array_module(b)
        cycle, product = self.vcycle, self.matrix.__matmul__
        on_device = None
        if xp.is_gpu(b):
            cycle = self._device_vcycle()
            product = self._device_product(cycle)
            on_device = cycle._on_device()
        if on_device is not None and on_device._operator is not None:
            from patchwork.kernels.csr_cg_step import (  # noqa: PLC0415
                MOST_ENTRIES,
                kernel,
            )

            if on_device._operator[2].size <= MOST_ENTRIES:
                x = module.zeros_like(b)
                residual = b.copy()
                direction = module.zeros_like(b)
                image = module.zeros_like(b)
                sums = module.zeros(3)
                for iteration in range(1, self.max_iterations + 1):
                    z = on_device(residual)
                    kernel(
                        *on_device._operator, 1, z, direction, image, x, residual, sums
                    )
                    values = xp.to_numpy(sums)
                    curvature, square = float(values[1]), float(values[2])
                    if not np.isfinite(curvature) or curvature <= 0.0:
                        raise NotConvergedError(
                            "the multigrid-preconditioned CG solve broke down "
                            f"(curvature {curvature!r}, relative residual "
                            f"{self.last_residual:.2e})"
                        )
                    relative = float(np.sqrt(square)) / norm
                    self.residuals.append(relative)
                    self.iterations = iteration
                    self.last_residual = relative
                    if relative <= self.rtol:
                        return x
                raise NotConvergedError(
                    "the multigrid solve did not converge in "
                    f"{self.max_iterations} iterations "
                    f"(relative residual {self.last_residual:.2e})"
                )
        if not xp.is_gpu(b) and self._compiled_cycle is not None:
            from patchwork.kernels.csr_cg_step import kernel  # noqa: PLC0415

            threads = _usable(self.vcycle.num_threads)
            matrix = self.matrix
            x = np.zeros_like(b)
            residual = np.array(b)
            direction = np.zeros_like(b)
            image = np.zeros_like(b)
            sums = np.zeros(3)
            for iteration in range(1, self.max_iterations + 1):
                z = self._compiled_cycle.cycle(residual)
                kernel(
                    matrix.indptr,
                    matrix.indices,
                    matrix.data,
                    threads,
                    np.ascontiguousarray(z),
                    direction,
                    image,
                    x,
                    residual,
                    sums,
                )
                curvature = float(sums[1])
                if not np.isfinite(curvature) or curvature <= 0.0:
                    raise NotConvergedError(
                        "the multigrid-preconditioned CG solve broke down "
                        f"(curvature {curvature!r}, relative residual "
                        f"{self.last_residual:.2e})"
                    )
                relative = float(np.sqrt(sums[2])) / norm
                self.residuals.append(relative)
                self.iterations = iteration
                self.last_residual = relative
                if relative <= self.rtol:
                    return x
            raise NotConvergedError(
                "the multigrid solve did not converge in "
                f"{self.max_iterations} iterations "
                f"(relative residual {self.last_residual:.2e})"
            )
        x = module.zeros_like(b)
        residual = b.copy()
        z = cycle.cycle(residual)
        direction = z.copy()
        rz = float(residual @ z)
        for iteration in range(1, self.max_iterations + 1):
            image = product(direction)
            curvature = float(direction @ image)
            if not np.isfinite(curvature) or curvature <= 0.0:
                raise NotConvergedError(
                    "the multigrid-preconditioned CG solve broke down "
                    f"(curvature {curvature!r}, relative residual "
                    f"{self.last_residual:.2e})"
                )
            alpha = rz / curvature
            x += alpha * direction
            residual -= alpha * image
            relative = float(module.linalg.norm(residual)) / norm
            self.residuals.append(relative)
            self.iterations = iteration
            self.last_residual = relative
            if relative <= self.rtol:
                return x
            z = cycle.cycle(residual)
            rz_next = float(residual @ z)
            if rz == 0.0:
                break
            direction = z + (rz_next / rz) * direction
            rz = rz_next
        raise NotConvergedError(
            "the multigrid solve did not converge in "
            f"{self.max_iterations} iterations "
            f"(relative residual {self.last_residual:.2e})"
        )

    def _attainable(self, solution: np.ndarray, b: np.ndarray) -> float:
        """The residual that rounding leaves in double precision: a direct solve's.

        With large jumps of the coefficient it can be above ``rtol`` times the norm of
        ``b``: the terms of ``A x`` are then much larger than ``b``.
        """
        terms = abs(self.matrix) @ np.abs(solution) + np.abs(b)
        return ROUNDING * float(np.finfo(float).eps) * float(np.linalg.norm(terms))

    def _gmres(self, b: np.ndarray, size: float, norm: float) -> np.ndarray:
        """Right-preconditioned GMRES from zero on the true residual.

        ``size`` is the norm of ``b``, ``norm`` the one that the tolerance refers to.
        """
        restart = max(1, min(50, self.max_iterations))
        cycles = max(1, (self.max_iterations + restart - 1) // restart)
        counted = [0]

        def counter(value: float) -> None:
            # SciPy's value is relative to the residual at the start of the cycle
            counted[0] += 1
            self.iterations = counted[0]
            self.last_residual = float(value) * size / norm
            self.residuals.append(self.last_residual)

        def product(vector: np.ndarray) -> np.ndarray:
            return self._cycle(vector)

        preconditioned = sparse.linalg.LinearOperator(
            self.matrix.shape,
            matvec=lambda vector: self.matrix @ product(vector),
            dtype=float,
        )
        solution, residual = np.zeros_like(b), b
        for _ in range(cycles):
            y, _ = scipy.sparse.linalg.gmres(
                preconditioned,
                residual,
                rtol=0.0,
                atol=self.rtol * norm,
                restart=restart,
                maxiter=1,
                callback=counter,
                callback_type="pr_norm",
            )
            solution = solution + product(y)
            residual = b - self.matrix @ solution
            size = float(np.linalg.norm(residual))
            self.last_residual = size / norm
            if size <= max(self.rtol * norm, self._attainable(solution, b)):
                return solution
        raise NotConvergedError(
            "the multigrid solve did not converge in "
            f"{self.iterations} iterations "
            f"(relative residual {self.last_residual:.2e})"
        )

    def _gmres_on_device(self, b: Any, size: float, norm: float) -> Any:
        """`_gmres` for a CuPy ``b``: the same restarts and the same test of the residual."""
        restart = max(1, min(50, self.max_iterations))
        cycles = max(1, (self.max_iterations + restart - 1) // restart)
        module = xp.get_array_module(b)
        cycle = self._device_vcycle()
        product = self._device_product(cycle)

        def report(value: float) -> None:
            self.iterations += 1
            self.last_residual = value / norm
            self.residuals.append(self.last_residual)

        solution, residual = module.zeros_like(b), b
        for _ in range(cycles):
            y = gmres_cycle(
                lambda vector: product(cycle.cycle(vector)),
                residual,
                size,
                self.rtol * norm,
                restart,
                self._basis,
                report,
            )
            if y is None:
                self.last_residual = float("nan")
                break
            solution = solution + cycle.cycle(y)
            residual = b - product(solution)
            size = float(module.linalg.norm(residual))
            self.last_residual = size / norm
            if size <= self.rtol * norm or size <= self._attainable(
                xp.to_numpy(solution), xp.to_numpy(b)
            ):
                return solution
            if not np.isfinite(size):
                break
        raise NotConvergedError(
            "the multigrid solve did not converge in "
            f"{self.iterations} iterations "
            f"(relative residual {self.last_residual:.2e})"
        )

    def _solve_on_device(self, right_hand_side: Any) -> Any:
        """`_solve_real` for a CuPy right-hand side: the unknowns on the device."""
        module = xp.get_array_module(right_hand_side)
        b = module.asarray(right_hand_side, dtype=float)
        exponent = int(np.frexp(float(abs(b).max()))[1]) if b.size else 0
        b = module.ldexp(b, module.int32(-exponent))
        norm = float(module.linalg.norm(b))
        self.iterations = 0
        self.residuals = []
        self.last_residual = 0.0 if norm == 0.0 else 1.0
        if norm == 0.0:
            return module.zeros_like(b)

        def krylov(rest: Any, size: float) -> Any:
            if self.symmetric:
                return self._conjugate_gradients(rest, norm)
            return self._gmres_on_device(rest, size, norm)

        product = self._device_product(self._device_vcycle())
        solution = self.history.solve(b, norm, self.rtol, product, krylov)
        return module.ldexp(solution, module.int32(exponent))

    def _solve_real(self, right_hand_side: np.ndarray) -> np.ndarray:
        """Solve a real right-hand side, starting from zero."""
        b = np.ascontiguousarray(right_hand_side, dtype=float)
        # by a power of two, so that no norm over- or underflows
        exponent = int(np.frexp(np.abs(b).max(initial=0.0))[1])
        b = np.ldexp(b, -exponent)
        norm = float(np.linalg.norm(b))
        self.iterations = 0
        self.residuals = []
        self.last_residual = 0.0 if norm == 0.0 else 1.0
        if norm == 0.0:
            return np.zeros_like(b)

        def krylov(rest: np.ndarray, size: float) -> np.ndarray:
            if self.symmetric:
                return self._conjugate_gradients(rest, norm)
            return self._gmres(rest, size, norm)

        with one_blas_thread():
            solution = self.history.solve(
                b, norm, self.rtol, self.matrix.__matmul__, krylov
            )
        return np.ldexp(solution, exponent)

    def solve(self, right_hand_side: np.ndarray) -> np.ndarray:
        """The unknowns for the right-hand side, to ``rtol``; a real CuPy one on the device."""
        if xp.is_gpu(right_hand_side):
            return self._solve_on_device(right_hand_side)
        rhs = np.asarray(right_hand_side)
        if np.iscomplexobj(rhs):
            if not np.any(np.imag(rhs)):
                return self._solve_real(np.real(rhs))
            return self._solve_real(np.real(rhs)) + 1j * self._solve_real(np.imag(rhs))
        return self._solve_real(rhs)


class CellMultigridBackend:
    """Cell-centred geometric multigrid (`CellMultigrid`).

    For `CellOperator`; the coarse spaces are the cell hierarchies of
    `coarser_hierarchies`, interpolated bilinearly (in logical coordinates on a
    mapped hierarchy) and smoothed by Chebyshev (``smoother="chebyshev"``, the
    default) or multicolour Gauss--Seidel. Refuses complex systems, and more than
    one rank unless `CellOperator` can take its compiled solver, which then runs
    on rank 0; the complex operators fall back to the LU in `CellOperator`.

    ``warm_start=k`` starts each solve from the combination of the last ``k`` solutions
    with the smallest residual (`SolutionHistory`): fewer iterations for a source that
    changes smoothly in time, hardly any for the noise of particles. A solution then
    depends on the solves before it, within the tolerance; a new operator forgets them.
    """

    name = "multigrid"

    def __init__(
        self,
        rtol: float = 1.0e-10,
        max_iterations: int = 200,
        smoothing_steps: int = 2,
        coarsest_unknowns: int = COARSEST_UNKNOWNS,
        smoother: str = "chebyshev",
        num_threads: int | None = None,
        warm_start: int = 0,
    ) -> None:
        """Keep the options of `CellMultigrid`."""
        self.rtol = float(rtol)
        self.max_iterations = int(max_iterations)
        self.smoothing_steps = int(smoothing_steps)
        self.coarsest_unknowns = int(coarsest_unknowns)
        self.smoother = smoother
        self.num_threads = num_threads
        self.warm_start = warm_start

    def unsupported(self, system: CellSystem) -> str | None:
        """Complex systems, several ranks and a cancelled diagonal."""
        if system.complex:
            return "geometric multigrid solves real operators only"
        if _ranks(system.comm) > 1:
            return ONE_RANK
        cancelled = _cancelled(system.matrix)
        if cancelled:
            return (
                f"geometric multigrid needs a diagonal: the reaction cancels that of "
                f"{cancelled} unknowns; use backend='auto' or 'lu'"
            )
        return None

    def setup(
        self,
        system: CellSystem,
        _moved: tuple[CellMultigrid, CellSystemChange] | None = None,
    ) -> CellMultigrid:
        """Build the levels."""
        reason = self.unsupported(system)
        if reason is not None:
            raise ValueError(reason)
        return CellMultigrid(
            system,
            rtol=self.rtol,
            max_iterations=self.max_iterations,
            smoothing_steps=self.smoothing_steps,
            coarsest_unknowns=self.coarsest_unknowns,
            smoother=self.smoother,
            num_threads=self.num_threads,
            warm_start=self.warm_start,
            _moved=_moved,
        )

    def __repr__(self) -> str:
        """The backend with its options."""
        return (
            f"CellMultigridBackend(rtol={self.rtol!r}, "
            f"max_iterations={self.max_iterations!r}, "
            f"smoother={self.smoother!r})"
        )


class CellAutoBackend:
    """The default for `CellOperator`: LU up to `AUTO_LU_UNKNOWNS`, else multigrid.

    In 3D the limit is `AUTO_LU_UNKNOWNS_3D`, and for CuPy sources at most
    `AUTO_LU_UNKNOWNS_ON_DEVICE`. The compiled multigrid of `CellOperator` does not go
    through here: where it fits, it is taken above `FAST_MULTIGRID_MIN_CELLS` cells, and
    left for the LU once many slow solves with one coefficient would have paid for it.

    On a complex operator it takes the LU. On several ranks too, unless `CellOperator`
    can take its compiled multigrid, which it does above `AUTO_LU_UNKNOWNS_ON_RANKS`.
    Mapped hierarchies take the same geometric multigrid above the same limit. Where
    the multigrid does not converge, `CellOperator` goes on with the LU.
    """

    name = "auto"

    def __init__(self, rtol: float = 1.0e-10) -> None:
        """The LU and the multigrid candidate."""
        self.rtol = float(rtol)
        self.lu = LUBackend()
        self.multigrid = CellMultigridBackend(rtol=rtol)

    def choose(
        self, system: CellSystem, device: bool = False
    ) -> LUBackend | CellMultigridBackend:
        """The backend ``system`` gets, with ``device`` the one for CuPy sources."""
        hierarchy = system.cells.hierarchy
        limit = AUTO_LU_UNKNOWNS_3D if hierarchy.ndim == 3 else AUTO_LU_UNKNOWNS
        if device:
            limit = min(limit, AUTO_LU_UNKNOWNS_ON_DEVICE)
        if (
            system.complex
            or _ranks(system.comm) > 1
            or system.num_unknowns <= limit
            or self.multigrid.unsupported(system) is not None
        ):
            return self.lu
        return self.multigrid

    def unsupported(self, system: CellSystem) -> str | None:
        """What the chosen backend cannot solve."""
        chosen = self.choose(system)
        if isinstance(chosen, CellMultigridBackend):
            return chosen.unsupported(system)
        return chosen.unsupported(system)  # type: ignore[arg-type]

    def setup(self, system: CellSystem) -> Any:
        """Set up the chosen backend."""
        chosen = self.choose(system)
        if isinstance(chosen, CellMultigridBackend):
            return chosen.setup(system)
        return chosen.setup(system)  # type: ignore[arg-type]

    def __repr__(self) -> str:
        """The backend with its tolerance."""
        return f"CellAutoBackend(rtol={self.rtol!r})"


#: The cell operator's backends by name.
CELL_BACKENDS: dict[str, type] = {
    "lu": LUBackend,
    "multigrid": CellMultigridBackend,
    "amg": AMGBackend,
    "petsc": PetscBackend,
    "auto": CellAutoBackend,
}


def cell_backend_of(
    backend: str | Backend | CellMultigridBackend | CellAutoBackend,
    rtol: float = 1.0e-10,
) -> Any:
    """A cell backend from its name (with its default options), or the backend itself."""
    if isinstance(backend, (CellMultigridBackend, CellAutoBackend)):
        return backend
    if isinstance(backend, Backend):
        if backend.name == "multigrid" and not isinstance(
            backend, CellMultigridBackend
        ):
            options = getattr(backend, "options", None)
            if isinstance(options, Mapping):
                return CellMultigridBackend(**options)
        return backend
    if backend not in CELL_BACKENDS:
        raise ValueError(
            f"backend must be one of {sorted(CELL_BACKENDS)} or a Backend, "
            f"got {backend!r}"
        )
    if backend in ("auto", "multigrid", "amg", "petsc"):
        return CELL_BACKENDS[backend](rtol=rtol)
    return CELL_BACKENDS[backend]()


def _refined(n: int) -> AMRHierarchy:
    """A unit square of ``n`` by ``n`` cells with two nested patches (for the problems)."""
    from patchwork.mesh.hierarchy import AMRHierarchy

    mesh = AMRHierarchy(base_shape=(n, n))
    mesh.add_patch(level=1, box=((n // 2, 3 * n // 2),) * 2)
    mesh.add_patch(level=2, box=((3 * n // 2, 5 * n // 2),) * 2)
    return mesh


def _manufactured(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The manufactured solution of the convergence problems."""
    return np.sin(np.pi * x) * np.cos(1.3 * y) + 0.2 * x * y


def _manufactured_gradient(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Its gradient, ``(n, 2)``."""
    return np.stack(
        [
            np.pi * np.cos(np.pi * x) * np.cos(1.3 * y) + 0.2 * y,
            -1.3 * np.sin(np.pi * x) * np.sin(1.3 * y) + 0.2 * x,
        ],
        axis=1,
    )


def _diffusion(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 1.0 + 0.5 * np.sin(2.0 * x + y)


def _reaction(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 2.0 + x


def _manufactured_source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``-div(a grad u) + c u`` of the manufactured solution."""
    ux, uy = _manufactured_gradient(x, y).T
    laplacian = -(np.pi**2 + 1.69) * np.sin(np.pi * x) * np.cos(1.3 * y)
    ax, ay = np.cos(2.0 * x + y), 0.5 * np.cos(2.0 * x + y)
    divergence = ax * ux + ay * uy + _diffusion(x, y) * laplacian
    return -divergence + _reaction(x, y) * _manufactured(x, y)


def _cell_problem() -> ConvergenceProblem:
    """Variable coefficients on two nested patches, in the volume-weighted L2 norm."""

    def error(spacing: float) -> float:
        faces = {face: Dirichlet(_manufactured) for face in faces_of(2)}
        solver = CellOperator(
            _refined(round(1.0 / spacing)),
            diffusion=_diffusion,
            reaction=_reaction,
            faces=faces,
        )
        x, y = solver.cells.centers.T
        difference = solver.solve(_manufactured_source) - _manufactured(x, y)
        return float(np.sqrt(np.sum(np.abs(difference) ** 2 * solver.cells.volumes)))

    return ConvergenceProblem(error, steps=[1 / 16, 1 / 32, 1 / 64])


def _gradient_problem() -> ConvergenceProblem:
    """The gradient of the manufactured solution on two nested patches, maximum norm."""

    def error(spacing: float) -> float:
        faces = {face: Dirichlet(_manufactured) for face in faces_of(2)}
        solver = CellOperator(
            _refined(round(1.0 / spacing)), faces=faces, factorize=False
        )
        x, y = solver.cells.centers.T
        gradient = solver.gradient(_manufactured(x, y))
        return float(np.abs(gradient - _manufactured_gradient(x, y)).max())

    return ConvergenceProblem(error, steps=[1 / 16, 1 / 32, 1 / 64])


@method(
    equations={
        "problem": r"-\nabla\cdot(a\nabla u) + c\,u = f, \qquad a \ge 0, \quad c \in \mathbb{R} \text{ or } \mathbb{C}",
        "curl_curl": r"\nabla\times\big(a\,\nabla\times(A_\phi\hat\phi)\big) + c\,A_\phi = f, \qquad \nabla\times(A_\phi\hat\phi) = \Big(-\partial_z A_\phi,\ \tfrac{1}{r}\partial_r(rA_\phi)\Big)",
        "energy": r"E(u) = \sum_{\text{faces } f} a_f\,c_f\,(v_f^\top u)^2 + \sum_{\text{cells } i} c_i V_i u_i^2, \qquad v_f^\top u = w_+ u_+ - w_- u_-, \qquad c_f = \frac{A_f}{d_f}",
        "azimuthal_conductance": r"w = r, \qquad c_f = \frac{A_f}{r_f\, r_m\, d_f} \quad \text{(radial face of } A_\phi\text{; } r_m \text{ the mean radius of the two values)}",
        "face_mean": r"a_f = \frac{2 a_- a_+}{a_- + a_+} \ \text{(harmonic, the default)}, \qquad a_f = \tfrac12(a_- + a_+) \ \text{(arithmetic)}",
        "symmetric_coarse_fine": r"u^* = \tfrac12\delta(\delta - 1)\,u_\mathrm{below} + (1 - \delta^2)\,u_C + \tfrac12\delta(\delta + 1)\,u_\mathrm{above}, \qquad \delta = \frac{k + \frac12}{r} - \frac12, \qquad d_f = \tfrac12 (h_f + h_c) \quad \text{(uniform; on a graded axis the Lagrange weights through the physical centres)}",
        "conservative_ghost": r"u_\mathrm{ghost} = \frac{1-r}{3+r}\,u_\mathrm{inner} + \frac{2(r-1)}{r+1}\,u_\mathrm{fine} + \frac{8}{(r+1)(r+3)}\,u^*, \qquad F = a_f A_f\,\frac{(wu)_\mathrm{ghost} - (wu)_\mathrm{fine}}{h_f}",
        "dirichlet_wall": r"A_{ii} \mathrel{+}= \frac{a A_f}{h/2}, \qquad b_i \mathrel{+}= \frac{a A_f}{h/2}\, u_D",
        "neumann_wall": r"b_i \mathrel{+}= a\,A_f\,g",
        "axis": r"A_{ii} \mathrel{+}= 4\pi\,\Delta z\,a \quad \text{for } A_\phi = u\,r/r_c \text{ on } 0 < r < r_c",
        "body": r"A_{ii} \mathrel{+}= \frac{a_\mathrm{free} A_f}{\theta\, d_f}, \qquad b_i \mathrel{+}= \frac{a_\mathrm{free} A_f}{\theta\, d_f}\, U_k",
    },
    order=2,
    assumptions=(
        r"the matrix is $\partial E / \partial u$ up to a factor 2: symmetric, complex symmetric (not Hermitian) for complex $c$; the conservative coarse-fine faces make it unsymmetric",
        r"symmetric coarse-fine faces: second order in the mean, first order in the maximum norm next to a coarse-fine edge; linear or no interpolation where a neighbour along the face is missing, the mirror image beyond a `Neumann(0.0)` wall or the axis",
        "conservative coarse-fine faces: one flux, into the fine cell and out of the coarse one; linear ghost without the next fine cell",
        "bodies: a two-point flux to the surface (not Shortley-Weller), about first order in the maximum norm",
        'the order is in the volume-weighted $L_2$ norm, for both coarse-fine treatments; `coarse_fine` is "conservative" by default, "symmetric" on a mapped hierarchy (the only one it takes)',
        "SuperLU on every rank; variable $a$ with the azimuthal component is assembled but only constant $a$ is tested",
    ),
    references=(
        'D. F. Martin and K. L. Cartwright, Solving Poisson\'s equation using adaptive mesh refinement, Tech. Rep. UCB/ERL M96/66, UC Berkeley (1996): quadratic coarse-fine interpolation as in `coarse_fine="conservative"`',
    ),
    components=(CompositeCells,),
    problem=_cell_problem,
)
class CellOperator:
    r"""Solve $-\nabla\cdot(a\nabla u) + c\,u = f$ on the leaf cells of a hierarchy.

    The operator is assembled once and its backend set up once; with the direct
    LU `solve` then costs two triangular solves, with the iterative backends a
    Krylov iteration preconditioned by the multigrid. `set_reaction` changes the
    diagonal for a new ``c`` without assembling the faces again, and
    `set_diffusion` reassembles the face values on the kept pattern. ``diffusion`` (``a``, real and positive)
    and ``reaction`` (``c``, real or complex) are `CellValue`s; the face
    coefficient is the harmonic mean of its two cells (``mean="arithmetic"``
    for the plain mean). ``coarse_fine`` is ``"conservative"`` or
    ``"symmetric"``, the two treatments of coarse–fine faces of the module
    docstring. Not given, it is ``"conservative"``, and ``"symmetric"`` on a
    mapped hierarchy, which takes no other. A solver or an energy balance that
    needs a symmetric matrix (conjugate gradients, a Cholesky factorization) has
    to ask for ``"symmetric"``. ``component`` is ``"scalar"``, or in r–z
    ``"azimuthal"`` for the curl-curl of an azimuthal vector component (see the
    module docstring).

    ``faces`` maps ``"x_lower"``, ``"x_upper"``, ``"y_lower"``, ``"y_upper"``
    (only the first two in 1D, and ``"z_lower"``, ``"z_upper"`` in 3D; and ``"inner"``, the edges of a domain that
    does not fill its rectangle) to a
    `Dirichlet` or `Neumann`
    condition; a face that is not listed is a grounded Dirichlet face. Periodic
    axes take none, and nor does the axis of a cylindrical domain
    (``"x_lower"`` when the radius starts at 0): no flux for a scalar, zero for
    an azimuthal component. A Neumann gradient is the outward normal derivative
    of ``u``; an azimuthal component takes only the natural (zero) condition on
    a radial face. ``embedded`` are bodies at fixed values
    (`EmbeddedDirichlet`) or floating
    (`EmbeddedFloating`), the last one listed wins where they overlap;
    ``min_fraction`` bounds how close to a free cell's centre their surface may
    be, as a fraction of the distance of the centres. ``diffusion`` may be zero
    on some cells (a face between two such cells then carries nothing). With
    ``factorize=False`` the backend (the LU or the iterative solver) is set up on the first `solve`, not
    before: an operator only assembled (for `stiffness`, `apply`,
    `gradient` or `curl`) never needs it, nor a condition that
    anchors it.

    With ``reuse_factorization`` a new matrix (`set_reaction`, `set_diffusion`)
    is not factorized: `solve` corrects the solution of the last factorization
    (defect correction) to the relative residual ``rtol``, and factorizes only
    when that takes more than `MAX_REUSE_ITERATIONS` iterations or stalls. For a time step
    whose coefficients change little from step to step (an implicit diffusion
    with the density in its coefficients), most steps then cost a few triangular
    solves instead of a factorization; `last_solve` tells which it was.

    ``backend`` picks the linear solver: ``"auto"`` (the default) takes the
    compiled multigrid where it fits (more than `FAST_MULTIGRID_MIN_CELLS` cells, one
    centred ``n x n`` patch per level, a constant reaction, constant conditions, no
    bodies), else the direct LU up to `AUTO_LU_UNKNOWNS` unknowns (`AUTO_LU_UNKNOWNS_3D`
    in 3D) and the geometric multigrid (`CellMultigrid`) above that. After the first CuPy
    source it takes `CellMultigrid`, which solves on the device, already above
    `AUTO_LU_UNKNOWNS_ON_DEVICE`; ``"lu"`` is the direct
    SuperLU path (the old bit-for-bit path, with `reuse_factorization`);
    ``"multigrid"`` is `CellMultigrid` (bilinear cell-centred coarsening over
    the hierarchy, Chebyshev--Jacobi smoothing, CG for symmetric operators and
    GMRES for conservative coarse–fine faces); ``"amg"`` is
    `patchwork.solvers.backends.AMGBackend` (pyamg); ``"petsc"`` is
    `PetscBackend` (petsc4py). A complex reaction ``c`` falls back to the LU
    for every iterative backend (documented rule). Mapped hierarchies take the
    geometric multigrid (interpolation in logical coordinates) above the same
    limits and refuse the other iterative backends with a clear error.
    Where the compiled multigrid takes many iterations (16 to 34 with a jump of 100 in the
    coefficient), ``"auto"`` counts them and goes on with the LU once the solves with one
    coefficient have cost as much more than the LU's as its setup takes (`AUTO_LU_SETUP`),
    after 7 to 22 solves on one thread. It goes back at a new coefficient if the last one had
    too few solves to pay for the LU. For many solves with a smooth coefficient on one thread
    and a small mesh, ``"lu"`` can be about 2 times faster.
    On one rank ``"auto"`` goes on with the LU once `CellMultigrid` does not converge, as on
    strongly indefinite operators (a large negative reaction); ``"multigrid"`` raises there.

    On several ranks every rank holds the whole operator and solves with its own LU.
    Only where the compiled multigrid fits (one centred ``n x n`` patch per level, a
    constant reaction, constant conditions, no bodies) rank 0 solves with it and sends the
    solution to the others: with ``"multigrid"``, and with ``"auto"`` above
    `AUTO_LU_UNKNOWNS_ON_RANKS` cells, until it goes on with the LU as on one rank.
    From there on each rank solves for its own source, so give all of them the same one.
    Building the operator (`rebuild` too) and `solve` are then collective, and the source of
    rank 0 counts. More ranks do not make it faster, more threads of rank 0 do. Everywhere else
    the iterative backends refuse several ranks. ``rtol`` is the
    reuse tolerance of the LU; a backend built from its name solves
    iteratively to ``max(rtol, 1e-10)``, and an explicit backend object uses
    its own ``rtol`` and options. ``factorize=False`` sets the backends up on
    the first `solve`, and `set_diffusion` and `set_reaction` rebuild or update
    the chosen solver; `set_conditions` updates the right-hand side's prescribed
    values, and reassembles when a condition kind or the embedded bodies change.

    Attributes:
        cells: The `CompositeCells` of the hierarchy.
        solid: Whether a leaf cell is inside a body (fixed or floating).
        free: Leaf-cell numbers of the free cells; the unknowns are these, then
            one per floating body.
        stiffness: The face couplings on all leaf cells (CSR, ``n x n``), with
            the walls' and surfaces' diagonal terms; rows and columns of body
            cells are zero.
        floating_coupling: The couplings of the free cells to the floating
            bodies (CSR, free cells by floating bodies; ``-s w w_s``).
        matrix: The operator on the unknowns (CSC), scaled by the cell volumes:
            ``matrix @ u`` is ``V (-div(a grad u) + c u)`` on the free cells, and
            the net flux into each floating body.
        backend: The selected backend object (`Backend`); its ``name`` is
            ``"auto"``, ``"lu"``, ``"multigrid"``, ``"amg"`` or ``"petsc"``.
        solver: The iterative solver set up by the backend (a `CellMultigrid`,
            `AMGSolver` or `PetscSystem`), or ``None`` on the LU path or
            without unknowns.
    """

    # Conditions ----------------------------------------------------------------#
    @staticmethod
    def _face_conditions(
        hierarchy: AMRHierarchy, faces: Mapping[str, Dirichlet | Neumann] | None
    ) -> dict[str, Dirichlet | Neumann]:
        known = faces_of(hierarchy.ndim)
        unknown = set(faces or ()) - set(known) - {INNER}
        if unknown:
            raise ValueError(
                f"unknown faces {sorted(unknown)}; expected {[*known, INNER]}"
            )
        result: dict[str, Dirichlet | Neumann] = {}
        for face, (axis, side) in known.items():
            no_condition = hierarchy.periodic[axis] or (
                hierarchy.on_axis and axis == 0 and side == 0
            )
            if no_condition:
                if faces and face in faces:
                    what = "the axis" if not hierarchy.periodic[axis] else "periodic"
                    raise ValueError(f"{face} is {what}: it takes no condition")
                continue
            result[face] = (faces or {}).get(face, Dirichlet(0.0))
        result[INNER] = (faces or {}).get(INNER, Dirichlet(0.0))
        return result

    def _classify_bodies(self) -> None:
        cells = self.cells
        self._owner = np.full(cells.num_cells, -1, dtype=np.int64)
        for number, body in enumerate(self._embedded):
            inside = np.asarray(body.inside(cells.centers.T), dtype=bool)
            self._owner[inside] = number
        self.solid = self._owner >= 0
        # the column of each floating body among the extra unknowns, -1 if fixed
        self._float_column = np.full(len(self._embedded), -1, dtype=np.int64)
        floating = [
            number
            for number, body in enumerate(self._embedded)
            if isinstance(body, EmbeddedFloating)
        ]
        self._float_column[floating] = np.arange(len(floating))
        self._floating = tuple(floating)

    def _face_mean(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if self._mean == "harmonic":
            total = a + b
            safe = np.where(total > 0.0, total, 1.0)
            return np.where(total > 0.0, 2.0 * a * b / safe, 0.0)
        return 0.5 * (a + b)

    def _weight(self, axis: int, cells: np.ndarray) -> np.ndarray:
        """``w`` of cells across faces normal to ``axis``.

        ``r`` for a radial face of an azimuthal component, else 1.
        """
        if self._azimuthal and axis == 0:
            return self.cells.centers[cells, 0]
        return np.ones(cells.shape)

    def _conductance(
        self,
        axis: int,
        area: np.ndarray,
        position: np.ndarray,
        distance: np.ndarray,
        middle: np.ndarray | None = None,
    ) -> np.ndarray:
        """``c`` of faces: the area over the distance.

        For a radial face of an azimuthal component, also over ``r_f r_m``: the
        face's radius and ``middle``, the mean radius of the two values it
        couples (cell centres, a wall, a surface). Then ``c (r_+ A_+ - r_- A_-)^2``
        is the energy of a uniform axial field over the dual cell exactly, and
        ``A = B r / 2`` stays a null field across coarse–fine faces too.
        """
        if self._azimuthal and axis == 0:
            radius = position if middle is None else middle
            return area / (position * radius * distance)
        return area / distance

    def _mirror(self, axis: int, side: int) -> float:
        """The sign of the mirror image across the domain's face ``side`` of ``axis``.

        ``+1`` across a face with no gradient (an azimuthal component's radial
        faces excepted, whose natural condition is no axial field) and across
        the axis for a scalar, ``-1`` across the axis for an azimuthal
        component; 0 where there is no image (a value or a gradient on the
        face).
        """
        hierarchy = self.cells.hierarchy
        if axis == 0 and side == 0 and hierarchy.on_axis:
            return -1.0 if self._azimuthal else 1.0
        name = next(face for face, (a, s) in FACES.items() if a == axis and s == side)
        condition = self._faces.get(name)
        if not _is_symmetry(condition) or (self._azimuthal and axis == 0):
            return 0.0
        return 1.0

    def _along_face(
        self, other: int, coarse: np.ndarray, start: np.ndarray, count: np.ndarray
    ) -> tuple[np.ndarray, ...]:
        """The coarse neighbours along ``other`` and the weights of `_interpolation`.

        ``start`` and ``count`` are the fine faces' extent along ``other``. Returns
        the neighbours below and above (the coarse cell itself where there is
        none) and the weights of the coarse cell and of the two neighbours (with
        the sign of a mirror image).
        """
        cells = self.cells
        span = span_along(cells.span, other)[coarse]
        lattice = cells.lattice[coarse]
        # physical positions along the face: its middle, the coarse centre and
        # (below) its neighbours', which differ in size from it on a graded axis
        positions = cells._positions[other]
        middle = 0.5 * (positions[start] + positions[start + count])
        centre = cells.centers[coarse, other]
        size_centre = cells.sizes[coarse, other]
        places = []
        neighbours = []
        for side, sign in enumerate((-1, 1)):
            spot = lattice.copy()
            spot[:, other] += sign * span
            size = cells.owner.shape[other]
            mirror = 0.0
            if self.cells.hierarchy.periodic[other]:
                spot[:, other] %= size
                inside = np.ones(coarse.size, dtype=bool)
            else:
                inside = (spot[:, other] >= 0) & (spot[:, other] < size)
                mirror = self._mirror(other, side)
            found = np.full(coarse.size, -1, dtype=np.int64)
            found[inside] = cells.owner[tuple(spot[inside].T)]
            valid = found >= 0
            valid[valid] &= (
                cells.level[found[valid]] == cells.level[coarse[valid]]
            ) & np.all(cells.lattice[found[valid]] == spot[valid], axis=1)
            valid[valid] &= ~self.solid[found[valid]]
            # beyond a symmetric face of the domain: the mirror image
            factor = np.ones(coarse.size)
            if mirror:
                beyond = ~inside
                valid |= beyond
                factor[beyond] = mirror
            neighbour = np.where(valid & inside, found, coarse)
            neighbours.append((neighbour, valid, factor))
            # the neighbour's centre (a mirror image has the coarse cell's size)
            places.append(
                centre + sign * 0.5 * (size_centre + cells.sizes[neighbour, other])
            )
        (below, has_below, f_below), (above, has_above, f_above) = neighbours
        x_below, x_above = places
        both = has_below & has_above
        only_below = has_below & ~has_above
        only_above = has_above & ~has_below
        w_centre = np.ones(coarse.size)
        w_below = np.zeros(coarse.size)
        w_above = np.zeros(coarse.size)
        if cells.hierarchy.axis_nodes[other] is None:
            # a uniform axis: the weights in units of the coarse cell
            delta = (start + 0.5 * count - (lattice[:, other] + 0.5 * span)) / span
            w_below[both] = 0.5 * delta[both] * (delta[both] - 1.0)
            w_centre[both] = 1.0 - delta[both] ** 2
            w_above[both] = 0.5 * delta[both] * (delta[both] + 1.0)
            w_centre[only_below] = 1.0 + delta[only_below]
            w_below[only_below] = -delta[only_below]
            w_centre[only_above] = 1.0 - delta[only_above]
            w_above[only_above] = delta[only_above]
            return below, above, w_centre, f_below * w_below, f_above * w_above
        # a graded axis: Lagrange weights at the middle of the face through the centres
        x, b, c, a = middle[both], x_below[both], centre[both], x_above[both]
        w_below[both] = (x - c) * (x - a) / ((b - c) * (b - a))
        w_centre[both] = (x - b) * (x - a) / ((c - b) * (c - a))
        w_above[both] = (x - b) * (x - c) / ((a - b) * (a - c))
        x, b, c = middle[only_below], x_below[only_below], centre[only_below]
        w_centre[only_below] = (x - b) / (c - b)
        w_below[only_below] = (c - x) / (c - b)
        x, c, a = middle[only_above], centre[only_above], x_above[only_above]
        w_centre[only_above] = (a - x) / (a - c)
        w_above[only_above] = (x - c) / (a - c)
        return below, above, w_centre, f_below * w_below, f_above * w_above

    def _interpolation(
        self, axis: int, coarse: np.ndarray, start: np.ndarray, count: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cells and weights interpolating coarse values to the middle of fine faces.

        Along the face (the other axis; in 3D the sum of the corrections along
        both, ``u_c + sum_t (q_t - u_c)`` with ``q_t`` the interpolation along
        ``t``): quadratic through the coarse cell and
        its two neighbours of the same size, linear where one is missing (a
        finer patch, a body, a wall with a value or a gradient), the coarse
        value where both are. Across a face of the domain with no gradient
        (``Neumann(0.0)``), and across the axis of an r–z domain, the missing
        neighbour is the coarse cell's mirror image (its own value; minus it
        for an azimuthal component on the axis, which vanishes there), so a
        field symmetric about the wall, such as one that does not vary along
        it, is interpolated exactly up to the wall. In 1D the face is a point:
        the coarse cell's own value, with weight 1 (the two others are 0).
        """
        cells = self.cells
        ndim = cells.hierarchy.ndim
        if ndim == 1:
            ones, zeros = np.ones(coarse.size), np.zeros(coarse.size)
            return (
                np.stack([coarse, coarse, coarse], axis=1),
                np.stack([ones, zeros, zeros], axis=1),
            )
        if ndim == 2:
            below, above, w_centre, w_below, w_above = self._along_face(
                1 - axis, coarse, start, count
            )
            return (
                np.stack([coarse, below, above], axis=1),
                np.stack([w_centre, w_below, w_above], axis=1),
            )
        # 3D: the sum of the corrections along the two tangential axes
        columns, weights = [coarse], [np.ones(coarse.size)]
        for column, other in enumerate(a for a in range(3) if a != axis):
            below, above, w_centre, w_below, w_above = self._along_face(
                other, coarse, start[:, column], count[:, column]
            )
            weights[0] = weights[0] + (w_centre - 1.0)
            columns += [below, above]
            weights += [w_below, w_above]
        return np.stack(columns, axis=1), np.stack(weights, axis=1)

    def _ghost(
        self,
        axis: int,
        fine: np.ndarray,
        coarse: np.ndarray,
        fine_below: np.ndarray,
        start: np.ndarray,
        count: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Columns and coefficients of ``(w u)_ghost - (w u)_fine`` at coarse–fine faces.

        The ghost is half a fine cell beyond the face, quadratic through the next
        fine cell, the fine cell and the coarse value interpolated along the
        face (linear without the next fine cell).
        """
        cells = self.cells
        h_fine = cells.sizes[fine, axis]
        h_coarse = cells.sizes[coarse, axis]
        # normal coordinates from the face, toward the coarse side positive
        n_fine = -0.5 * h_fine
        n_inner = -1.5 * h_fine
        n_coarse = 0.5 * h_coarse
        n_ghost = 0.5 * h_fine
        coarse_cells, coarse_weights = self._interpolation(axis, coarse, start, count)

        # the next fine cell away from the face
        spot = cells.lattice[fine].copy()
        step = span_along(cells.span, axis)[fine]
        spot[:, axis] += np.where(fine_below, -step, step)
        size = cells.owner.shape[axis]
        if cells.hierarchy.periodic[axis]:
            spot[:, axis] %= size
            inside = np.ones(fine.size, dtype=bool)
        else:
            inside = (spot[:, axis] >= 0) & (spot[:, axis] < size)
        inner = np.full(fine.size, -1, dtype=np.int64)
        inner[inside] = cells.owner[tuple(spot[inside].T)]
        has_inner = inner >= 0
        has_inner[has_inner] &= (
            cells.level[inner[has_inner]] == cells.level[fine[has_inner]]
        ) & (np.all(cells.lattice[inner[has_inner]] == spot[has_inner], axis=1))
        has_inner[has_inner] &= ~self.solid[inner[has_inner]]
        inner = np.where(has_inner, inner, fine)

        def lagrange(x, nodes, k):
            result = np.ones_like(x)
            for m, node in enumerate(nodes):
                if m != k:
                    result = result * (x - node) / (nodes[k] - node)
            return result

        quad = (n_inner, n_fine, n_coarse)
        w_inner = np.where(has_inner, lagrange(n_ghost, quad, 0), 0.0)
        w_fine = np.where(
            has_inner,
            lagrange(n_ghost, quad, 1),
            (n_coarse - n_ghost) / (n_coarse - n_fine),
        )
        w_coarse = np.where(
            has_inner,
            lagrange(n_ghost, quad, 2),
            (n_ghost - n_fine) / (n_coarse - n_fine),
        )
        # D = (w u)_ghost - (w u)_fine, over the columns inner, fine and coarse cells
        columns = np.concatenate([inner[:, None], fine[:, None], coarse_cells], axis=1)
        w = self._weight(axis, columns.reshape(-1)).reshape(columns.shape)
        coefficients = (
            np.concatenate(
                [
                    w_inner[:, None],
                    (w_fine - 1.0)[:, None],
                    w_coarse[:, None] * coarse_weights,
                ],
                axis=1,
            )
            * w
        )
        return columns, coefficients

    def _memo(self, key: tuple, compute: Callable[[], Any]) -> Any:
        """``compute()``, kept: the geometry of the operator, found at its first assembly.

        That of the rows after a move alone (`_assemble_moved`) is not kept.
        """
        if self._part is not None:
            return compute()
        if key not in self._geometry:
            self._geometry[key] = compute()
        return self._geometry[key]

    def _conservative_fluxes(
        self,
        axis: int,
        fine: np.ndarray,
        coarse: np.ndarray,
        fine_below: np.ndarray,
        start: np.ndarray,
        count: np.ndarray,
        strength_times_distance: np.ndarray,
        face_position: np.ndarray,
    ) -> None:
        """Coarse–fine faces as one flux, into the fine cell and out of the coarse one.

        A ghost value half a fine cell beyond the face, quadratic through the
        next fine cell, the fine cell and the coarse value interpolated along
        the face (linear without the next fine cell); the flux is its
        difference with the fine value over a fine cell.
        """
        cells = self.cells
        h_fine = cells.sizes[fine, axis]
        columns, coefficients = self._memo(
            ("ghost", axis),
            lambda: self._ghost(axis, fine, coarse, fine_below, start, count),
        )
        # the face's strength with the distance of a fine cell, between the fine
        # centre and the ghost, whose mean radius is the face's own
        strength = strength_times_distance / h_fine
        if self._azimuthal and axis == 0:
            centres = 0.5 * (cells.centers[fine, 0] + cells.centers[coarse, 0])
            strength = strength * centres / face_position
        rows, cols, vals = [], [], []
        for row, sign in ((fine, -1.0), (coarse, 1.0)):
            factor = sign * strength * self._weight(axis, row)
            for k in range(columns.shape[1]):
                rows.append(row)
                cols.append(columns[:, k])
                vals.append(factor * coefficients[:, k])
        self._unsymmetric.append(
            (np.concatenate(rows), np.concatenate(cols), np.concatenate(vals))
        )

    def _fractions(self, outside: np.ndarray, inside: np.ndarray) -> np.ndarray:
        """Fraction of each centre line from an outside cell at which a body starts."""
        cells = self.cells
        hierarchy = cells.hierarchy
        result = np.ones(outside.size)
        for number, body in enumerate(self._embedded):
            mine = self._owner[inside] == number
            if not mine.any():
                continue
            start = cells.centers[outside[mine]].T
            step = cells.centers[inside[mine]].T - start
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

    def _surfaces(
        self,
        axis: int,
        faces: dict[str, np.ndarray],
        cut: np.ndarray,
        area: np.ndarray,
        position: np.ndarray,
        distance: np.ndarray,
        diagonal: np.ndarray,
    ) -> None:
        """Faces from a free cell to a body cell: the free cell sees the surface.

        Its coupling is the face's over the distance to the surface instead of
        the next centre; for a radial face of an azimuthal component the
        surface's radius ``r_s`` is the weight of the surface value and the
        coupling is ``area / (r_f r_s d)``, as for a radial wall.
        """
        cells = self.cells
        low, high = faces["low"][cut], faces["high"][cut]
        free_low = ~self.solid[low]
        outside = np.where(free_low, low, high)
        inside = np.where(free_low, high, low)
        fraction = self._fractions(outside, inside)
        normal = fraction * distance[cut]
        kappa = self.diffusion[outside]
        if self._azimuthal and axis == 0:
            surface = cells.centers[outside, 0] + fraction * (
                cells.centers[inside, 0] - cells.centers[outside, 0]
            )
            middle = 0.5 * (cells.centers[outside, 0] + surface)
            strength = kappa * area[cut] / (position[cut] * middle * normal)
            wall_weight = surface
        else:
            strength = kappa * area[cut] / normal
            wall_weight = np.ones(outside.size)
        weight = self._weight(axis, outside)
        np.add.at(diagonal, outside, strength * weight**2)
        bodies = self._owner[inside]
        column = self._float_column[bodies]
        fixed = column < 0
        self._wall_cells.append(outside[fixed])
        self._wall_strength.append((strength * weight)[fixed])
        self._wall_weight.append(wall_weight[fixed])
        self._wall_value.append(("body", bodies[fixed]))
        floating = ~fixed
        if floating.any():
            self._float_cells.append(outside[floating])
            self._float_cross.append((strength * weight * wall_weight)[floating])
            self._float_self.append((strength * wall_weight**2)[floating])
            self._float_body.append(column[floating])

    def _face_geometry(self, axis: int) -> tuple[dict, tuple]:
        """The faces normal to ``axis`` between two cells, and their metric."""
        faces = self.cells.faces(axis, self._part)
        return faces, self.cells.face_metric(
            axis, faces["plane"], faces["start"], faces["count"]
        )

    def _interior(
        self,
        axis: int,
        stencil_cells: list[np.ndarray],
        stencil_weights: list[np.ndarray],
        strengths: list[np.ndarray],
        diagonal: np.ndarray,
    ) -> None:
        """The faces normal to ``axis`` between two cells: stencils, or surfaces."""
        cells = self.cells
        recipe = None
        keep_recipe = self._part is None and not self.solid.any()
        if keep_recipe:
            recipe = self._geometry.get(("interior", axis))
        if recipe is not None:
            low, high, geom = recipe["low"], recipe["high"], recipe["geom"]
            strength_all = (
                self._face_mean(self.diffusion[low], self.diffusion[high]) * geom
            )
            if recipe["conservative"] is not None:
                fine, coarse, low_fine, start, count = recipe["conservative"]
                self._conservative_fluxes(
                    axis,
                    fine,
                    coarse,
                    low_fine,
                    start,
                    count,
                    strength_all[recipe["fc_faces"]] * recipe["fc_distance"],
                    recipe["fc_position"],
                )
            stencil_cells.append(recipe["index"])
            stencil_weights.append(recipe["weight"])
            strengths.append(strength_all[recipe["keep_faces"]])
            return
        faces, (area, position, _) = self._memo(
            ("faces", axis), lambda: self._face_geometry(axis)
        )
        low_all, high_all = faces["low"], faces["high"]
        distance = 0.5 * (cells.sizes[low_all, axis] + cells.sizes[high_all, axis])
        kappa = self._face_mean(self.diffusion[low_all], self.diffusion[high_all])
        middle = 0.5 * (cells.centers[low_all, axis] + cells.centers[high_all, axis])
        geometry = self._conductance(axis, area, position, distance, middle)
        strength_all = kappa * geometry

        solid_low, solid_high = self.solid[low_all], self.solid[high_all]
        regular = ~solid_low & ~solid_high
        cut = solid_low ^ solid_high
        if cut.any():
            self._surfaces(axis, faces, cut, area, position, distance, diagonal)

        low, high = low_all[regular], high_all[regular]
        strength = strength_all[regular]
        regular_indices = np.flatnonzero(regular)
        start, count = faces["start"][regular], faces["count"][regular]
        width = (
            6 if cells.hierarchy.ndim == 3 else 4
        )  # the fine cell, the coarse stencil
        index = np.zeros((low.size, width), dtype=np.int64)
        weight = np.zeros((low.size, width))
        level_low, level_high = cells.level[low], cells.level[high]
        index[:, 0] = high
        weight[:, 0] = self._weight(axis, high)
        same = level_low == level_high
        index[same, 1] = low[same]
        weight[same, 1] = -self._weight(axis, low[same])
        fine_coarse = ~same
        conservative_recipe = None
        fc_faces = fc_distance = fc_position = None
        keep_faces = regular_indices
        if fine_coarse.any() and self.coarse_fine == "conservative":
            low_fine = level_low > level_high
            fine = np.where(low_fine, low, high)[fine_coarse]
            coarse = np.where(low_fine, high, low)[fine_coarse]
            start_fc, count_fc = start[fine_coarse], count[fine_coarse]
            conservative_recipe = (
                fine,
                coarse,
                low_fine[fine_coarse],
                start_fc,
                count_fc,
            )
            fc_faces = regular_indices[fine_coarse]
            fc_distance = distance[regular][fine_coarse]
            fc_position = position[regular][fine_coarse]
            self._conservative_fluxes(
                axis,
                fine,
                coarse,
                low_fine[fine_coarse],
                start_fc,
                count_fc,
                (strength * distance[regular])[fine_coarse],
                fc_position,
            )
            keep = same
            index, weight, strength = index[keep], weight[keep], strength[keep]
            keep_faces = regular_indices[keep]
        elif fine_coarse.any():
            # the finer cell's value against the coarse one interpolated to the
            # middle of the face, along it
            low_fine = level_low > level_high
            fine = np.where(low_fine, low, high)[fine_coarse]
            coarse = np.where(low_fine, high, low)[fine_coarse]
            coarse_cells, coarse_weights = self._memo(
                ("interpolation", axis),
                lambda: self._interpolation(
                    axis, coarse, start[fine_coarse], count[fine_coarse]
                ),
            )
            index[fine_coarse, 0] = fine
            weight[fine_coarse, 0] = self._weight(axis, fine)
            index[fine_coarse, 1:] = coarse_cells
            weight[fine_coarse, 1:] = -coarse_weights * self._weight(
                axis, coarse_cells.reshape(-1)
            ).reshape(coarse_cells.shape)
        stencil_cells.append(index)
        stencil_weights.append(weight)
        strengths.append(strength)
        if keep_recipe:
            self._geometry[("interior", axis)] = {
                "low": low_all,
                "high": high_all,
                "geom": geometry,
                "index": index,
                "weight": weight,
                "keep_faces": keep_faces,
                "conservative": conservative_recipe,
                "fc_faces": fc_faces,
                "fc_distance": fc_distance,
                "fc_position": fc_position,
            }

    @staticmethod
    def _face_names(axis: int, boundary: dict[str, np.ndarray]) -> np.ndarray:
        """The name of the part of the boundary every boundary face is on."""
        names = np.full(boundary["cell"].size, INNER, dtype=object)
        for face, (face_axis, side) in FACES.items():
            if face_axis == axis:
                names[boundary["rectangle"] & (boundary["side"] == side)] = face
        return names

    def _boundary_geometry(self, axis: int) -> tuple[dict, tuple, np.ndarray]:
        """The free cells' faces on the domain's boundary normal to ``axis``, their metric and names."""
        cells = self.cells
        boundary = cells.boundary(axis, self._part)
        keep = ~self.solid[boundary["cell"]]
        boundary = {key: value[keep] for key, value in boundary.items()}
        metric = cells.face_metric(
            axis, boundary["plane"], boundary["start"], boundary["count"]
        )
        return boundary, metric, self._face_names(axis, boundary)

    def _domain_boundary(self, axis: int, diagonal: np.ndarray) -> None:
        """Dirichlet and Neumann faces of the domain, and the axis."""
        cells = self.cells
        hierarchy = cells.hierarchy
        boundary, (area, position, middle), names = self._memo(
            ("boundary", axis), lambda: self._boundary_geometry(axis)
        )
        cell = boundary["cell"]
        if not cell.size:
            return
        on_axis = np.zeros(cell.size, dtype=bool)
        if hierarchy.on_axis and axis == 0:
            on_axis = names == "x_lower"
            if self._azimuthal:
                # the half cell between the axis and the first centre
                start, count = boundary["start"], boundary["count"]
                if hierarchy.axis_nodes[1] is None:
                    length = count * cells._spacing[1]
                else:
                    z = cells._positions[1]
                    length = z[start + count] - z[start]
                np.add.at(
                    diagonal,
                    cell[on_axis],
                    self.diffusion[cell[on_axis]] * 4.0 * np.pi * length[on_axis],
                )
        half = 0.5 * cells.sizes[cell, axis]
        kappa = self.diffusion[cell]
        weight = self._weight(axis, cell)
        coordinates = _face_points(hierarchy.ndim, axis, position, middle)
        if hierarchy.mapped:
            coordinates = hierarchy.physical_points(coordinates)
        for face, condition in self._faces.items():
            mine = (names == face) & ~on_axis
            if not mine.any():
                continue
            points = tuple(values[mine] for values in coordinates)
            if isinstance(condition, Dirichlet):
                strength = kappa[mine] * self._conductance(
                    axis,
                    area[mine],
                    position[mine],
                    half[mine],
                    0.5 * (cells.centers[cell[mine], axis] + position[mine]),
                )
                np.add.at(diagonal, cell[mine], strength * weight[mine] ** 2)
                self._wall_cells.append(cell[mine])
                self._wall_strength.append(strength * weight[mine])
                self._wall_weight.append(
                    position[mine]
                    if (self._azimuthal and axis == 0)
                    else np.ones(int(mine.sum()))
                )
                self._wall_value.append(("face", face, points))
            else:
                if self._azimuthal and axis == 0:
                    gradient = _evaluate_complex(condition.gradient, *points)
                    if np.any(gradient != 0.0):
                        raise ValueError(
                            "an azimuthal component takes only the natural "
                            "(zero) condition on a radial face"
                        )
                    continue
                self._flux_cells.append(cell[mine])
                self._flux.append((face, points, kappa[mine], area[mine]))

    # Assembly ------------------------------------------------------------------#
    def _entries(
        self,
        stencil_cells: list[np.ndarray],
        stencil_weights: list[np.ndarray],
        unsymmetric: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        n: int,
    ) -> dict[str, Any]:
        """The entries of the assembly and where each goes in the stiffness.

        A stencil entry is the product of two of its columns' weights times the
        strength of its face: ``entry_face`` and ``entry_weight`` (only the pairs of
        columns with weights; a face between two cells of one size has two). Then
        the conservative coarse–fine entries and the diagonal. ``bincount`` of the
        values over ``csr`` gives the data of the CSR stiffness, whose pattern is
        ``csr_indices`` and ``csr_indptr``.
        """
        integer = index_type(n)
        if n == 0:
            return {
                "entry_face": np.zeros(0, dtype=integer),
                "entry_weight": np.zeros(0),
                "csr": np.zeros(0, dtype=integer),
                "csr_size": 0,
                "csr_indices": np.zeros(0, dtype=integer),
                "csr_indptr": np.zeros(1, dtype=integer),
            }
        keys: list[np.ndarray] = []
        faces: list[np.ndarray] = []
        weights: list[np.ndarray] = []
        # the faces of all axes, numbered as their strengths are, one pair of
        # stencil columns at a time (the order of the sums)
        total = sum(index.shape[0] for index in stencil_cells)
        firsts = np.cumsum([0] + [index.shape[0] for index in stencil_cells])
        width = stencil_cells[0].shape[1] if stencil_cells else 0
        for p in range(width):
            for q in range(width):
                for first, index, weight in zip(
                    firsts, stencil_cells, stencil_weights, strict=False
                ):
                    keep = (weight[:, p] != 0.0) & (weight[:, q] != 0.0)
                    if not keep.any():
                        continue
                    rows = index[keep, p]
                    columns = index[keep, q]
                    keys.append(rows.astype(np.int64) * n + columns)
                    faces.append(
                        (first + np.flatnonzero(keep)).astype(index_type(total))
                    )
                    weights.append((weight[:, p] * weight[:, q])[keep])
        for rows, columns, _ in unsymmetric:
            keys.append(rows.astype(np.int64) * n + columns)
        every = np.arange(n, dtype=np.int64)
        keys.append(every * n + every)
        all_keys = np.concatenate(keys)
        del keys
        # every (row, column) once, sorted: the CSR pattern and the position of
        # every contribution in its data
        unique, inverse = np.unique(all_keys, return_inverse=True)
        del all_keys
        csr_indices = (unique % n).astype(integer)
        counts = np.bincount(unique // n, minlength=n)
        csr_indptr = np.zeros(n + 1, dtype=integer)
        csr_indptr[1:] = np.cumsum(counts)
        del unique
        return {
            "entry_face": np.concatenate(faces) if faces else np.zeros(0, int),
            "entry_weight": np.concatenate(weights) if weights else np.zeros(0),
            "csr": inverse.astype(index_type(inverse.size), copy=False),
            "csr_size": int(csr_indptr[-1]),
            "csr_indices": csr_indices,
            "csr_indptr": csr_indptr,
        }

    def _couplings(
        self,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], np.ndarray]:
        """The stencils of the faces, their strengths and the walls' diagonal terms.

        The boundary couplings go in lists of their own. Of the faces of the cells
        ``_part`` only, if it is set.
        """
        cells = self.cells
        stencil_cells: list[np.ndarray] = []
        stencil_weights: list[np.ndarray] = []
        strengths: list[np.ndarray] = []
        diagonal = np.zeros(cells.num_cells)
        # boundary couplings: diagonal terms and the right-hand side they lift,
        # per prescribed value (filled by _update_values)
        self._wall_cells: list[np.ndarray] = []
        self._wall_strength: list[np.ndarray] = []
        self._wall_weight: list[np.ndarray] = []
        self._wall_value: list[tuple[Any, ...]] = []
        self._flux_cells: list[np.ndarray] = []
        self._flux: list[tuple[Any, ...]] = []
        # floating surfaces: the free cells, s w w_s, s w_s^2 and the body's column
        self._float_cells: list[np.ndarray] = []
        self._float_cross: list[np.ndarray] = []
        self._float_self: list[np.ndarray] = []
        self._float_body: list[np.ndarray] = []
        # conservative coarse-fine fluxes: rows, columns and values
        self._unsymmetric: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for axis in range(cells.hierarchy.ndim):
            self._interior(axis, stencil_cells, stencil_weights, strengths, diagonal)
            self._domain_boundary(axis, diagonal)
        return stencil_cells, stencil_weights, strengths, diagonal

    def _mapped_layout_cache(self) -> dict[str, Any] | None:
        """What the operators on this mapped hierarchy and layout share."""
        if not self._share_geometry or not self.cells.mapped:
            return None
        hierarchy = self.cells.hierarchy
        table = _MAPPED_LAYOUT_CACHE.setdefault(hierarchy, {})
        return table.setdefault(self._layout, {})

    def _reduce(self) -> None:
        """The stiffness of the free cells and the couplings of the floating bodies."""
        cells = self.cells
        n = cells.num_cells
        self.free = np.nonzero(~self.solid)[0]
        self._symmetric = not self._one_sided.any()
        assert self._stiffness is not None
        if self.free.size == n:
            # no bodies: the free block is the whole matrix, kept as CSC for the LU
            self._stiffness_free = self._stiffness.tocsc()
        else:
            self._stiffness_free = self._stiffness[self.free][:, self.free].tocsc()
        cache = self._mapped_layout_cache()
        if cache is not None and "volumes" not in cells._cache and "volumes" in cache:
            cells._cache["volumes"] = cache["volumes"]
        self._volumes_free = cells.volumes[self.free]
        if cache is not None and "volumes" not in cache:
            cache["volumes"] = cells._cache["volumes"]
        self._position = np.full(n, -1, dtype=np.int64)
        self._position[self.free] = np.arange(self.free.size)
        count = len(self._floating)
        if self._float_cells:
            rows = self._position[np.concatenate(self._float_cells)]
            cols = np.concatenate(self._float_body)
            cross = -np.concatenate(self._float_cross)
            own = np.bincount(
                cols, weights=np.concatenate(self._float_self), minlength=count
            )
        else:
            rows = cols = np.zeros(0, dtype=np.int64)
            cross, own = np.zeros(0), np.zeros(count)
        if count and np.any(own <= 0.0):
            lonely = [self._floating[k] for k in np.flatnonzero(own <= 0.0)]
            raise ValueError(f"floating bodies {lonely} touch no free cell")
        self.floating_coupling = sparse.csr_matrix(
            (cross, (rows, cols)), shape=(self.free.size, count)
        )
        self._floating_self = sparse.diags(own) if count else sparse.csr_matrix((0, 0))

    def _condition_signature(self) -> tuple:
        """The face conditions that change the non-orthogonal geometry's stencils."""
        return tuple(
            sorted(
                (name, type(condition).__name__, _is_symmetry(condition))
                for name, condition in self._faces.items()
            )
        )

    def _build_nonorthogonal_geometry(self) -> dict[str, Any]:
        """The face fluxes of a non-orthogonal mapped hierarchy, without coefficients.

        The physical gradient at a face is reconstructed from the two cells across
        it and the tangential differences of their neighbours: the vector across
        the two centres gives one equation for the gradient, the averaged
        tangential differences along the remaining axes the others. The flux is
        the physical normal area vector of the face dotted with that gradient.
        That is exact for a linear field where the face geometry is affine, and
        second order on smooth ones, including across the kink faces of the
        tokamak and core-disc maps. A Dirichlet face adds the prescribed value at
        the face midpoint as the normal equation and the values at the
        neighbouring boundary faces as the tangential ones.

        A coarse-fine face takes the coarse value interpolated along the face to
        the fine face midpoint (the symmetric coarse-fine treatment), so its
        normal equation is the difference of the fine cell and that interpolated
        coarse value over the vector from the interpolated coarse centre to the
        fine centre. A cell without a same-level tangential neighbour along one
        side averages its finer leaf cells across that face instead, so a
        one-cell coarse strip at a wall or beside a patch keeps the equation.
        Periodic axes wrap both the face and the tangential stencil.
        """
        cells = self.cells
        hierarchy = cells.hierarchy
        mapping = hierarchy.map
        assert mapping is not None
        ndim = hierarchy.ndim
        owner = cells.owner
        lower = np.asarray(hierarchy.lower_bound, dtype=float)
        spacing = cells._spacing

        # every stiffness entry is kappa_face times a geometric weight
        face_low_parts: list[np.ndarray] = []
        face_high_parts: list[np.ndarray] = []
        entry_face: list[np.ndarray] = []
        entry_row: list[np.ndarray] = []
        entry_col: list[np.ndarray] = []
        entry_weight: list[np.ndarray] = []
        wall_groups: list[tuple[np.ndarray, np.ndarray, np.ndarray, tuple]] = []
        flux_groups: list[tuple[np.ndarray, str, tuple, np.ndarray]] = []

        def add_group(
            low: np.ndarray,
            high: np.ndarray,
            columns: np.ndarray,
            weights: np.ndarray,
        ) -> None:
            """Add a face group's normal and tangential parts to the entries."""
            offset = sum(part.size for part in face_low_parts)
            face_low_parts.append(low)
            face_high_parts.append(high)
            faces, positions = np.nonzero(weights != 0.0)
            if not faces.size:
                return
            faces = faces.astype(np.int64) + offset
            cells_here = columns[faces - offset, positions]
            weights_here = weights[faces - offset, positions]
            entry_face.append(np.concatenate((faces, faces)))
            entry_row.append(
                np.concatenate((high[faces - offset], low[faces - offset]))
            )
            entry_col.append(np.concatenate((cells_here, cells_here)))
            entry_weight.append(np.concatenate((weights_here, -weights_here)))

        def add_diagonal(cells_here: np.ndarray, weights: np.ndarray) -> None:
            """Add a diagonal (Dirichlet) term of the stiffness."""
            offset = sum(part.size for part in face_low_parts)
            face_low_parts.append(cells_here)
            face_high_parts.append(cells_here)
            keep = np.flatnonzero(weights != 0.0)
            if not keep.size:
                return
            entry_face.append(offset + keep)
            entry_row.append(cells_here[keep])
            entry_col.append(cells_here[keep])
            entry_weight.append(weights[keep])

        spans = [span_along(cells.span, axis) for axis in range(ndim)]
        finer_cache: dict[
            tuple[int, int, int], tuple[np.ndarray, np.ndarray] | None
        ] = {}

        def finer_side(
            cell_index: int, other: int, sign: int
        ) -> tuple[np.ndarray, np.ndarray] | None:
            """The finer leaf cells across one side of a face, averaged over the face.

            Returns ``(cells, weights)`` with weights summing to one, or ``None``
            when the side has no finer neighbour.
            """
            key = (cell_index, other, sign)
            if key in finer_cache:
                return finer_cache[key]
            if cells.level[cell_index] == hierarchy.max_level:
                finer_cache[key] = None
                return None
            step = spans[other][cell_index]
            lattice_cell = cells.lattice[cell_index]
            coordinate = int(lattice_cell[other]) + (step if sign > 0 else -1)
            size_other = owner.shape[other]
            result: tuple[np.ndarray, np.ndarray] | None = None
            if hierarchy.periodic[other]:
                coordinate %= size_other
            elif coordinate < 0 or coordinate >= size_other:
                finer_cache[key] = None
                return None
            ranges: list[np.ndarray] = []
            for axis in range(ndim):
                if axis == other:
                    ranges.append(np.array([coordinate], dtype=np.int64))
                    continue
                length = int(spans[axis][cell_index])
                positions = int(lattice_cell[axis]) + np.arange(
                    length, dtype=np.int64
                )
                if hierarchy.periodic[axis]:
                    positions %= owner.shape[axis]
                else:
                    keep = (positions >= 0) & (positions < owner.shape[axis])
                    positions = positions[keep]
                if not positions.size:
                    finer_cache[key] = None
                    return None
                ranges.append(positions)
            neighbours = owner[np.ix_(*ranges)].reshape(-1)
            neighbours = neighbours[neighbours >= 0]
            if neighbours.size:
                unique, counts = np.unique(neighbours, return_counts=True)
                finer = cells.level[unique] > cells.level[cell_index]
                if np.any(finer):
                    unique = unique[finer]
                    weights = counts[finer].astype(float)
                    weights /= weights.sum()
                    result = (unique, weights)
            finer_cache[key] = result
            return result

        def tangential_side(
            cell: np.ndarray, other: int
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            """The tangential difference and its stencil at each cell's own level.

            Returns the vector across the stencil, its columns and weights of
            the field difference, and which cells have no neighbour along
            ``other`` in either direction. A side without a same-level neighbour
            uses the average of the finer leaf cells across that face.
            """
            count = cell.size
            tang_cells = np.repeat(cell[:, None], 2, axis=1)
            tang_weights = np.zeros((count, 2))
            difference = np.zeros((count, ndim))
            step = span_along(cells.span, other)[cell]
            lattice = cells.lattice[cell]
            size = owner.shape[other]
            if np.any(step >= size):
                raise NotImplementedError(
                    "a non-orthogonal mapped CellOperator needs at least two "
                    "cells along every axis"
                )
            found: list[np.ndarray] = []
            valid: list[np.ndarray] = []
            for sign in (-1, 1):
                spot = lattice.copy()
                spot[:, other] += sign * step
                if hierarchy.periodic[other]:
                    spot[:, other] %= size
                    inside = np.ones(count, dtype=bool)
                else:
                    inside = (spot[:, other] >= 0) & (spot[:, other] < size)
                neighbour = np.full(count, -1, dtype=np.int64)
                neighbour[inside] = owner[tuple(spot[inside].T)]
                ok = neighbour >= 0
                ok[ok] &= (
                    cells.level[neighbour[ok]] == cells.level[cell[ok]]
                ) & np.all(cells.lattice[neighbour[ok]] == spot[ok], axis=1)
                ok &= inside
                found.append(neighbour)
                valid.append(ok)
            has_minus, has_plus = valid
            minus, plus = found
            both = has_plus & has_minus
            plus_only = has_plus & ~has_minus
            minus_only = has_minus & ~has_plus
            missing = ~(has_plus | has_minus)
            if both.any():
                difference[both] = (
                    cells.centers[plus[both]] - cells.centers[minus[both]]
                )
                tang_cells[both, 0] = plus[both]
                tang_weights[both, 0] = 1.0
                tang_cells[both, 1] = minus[both]
                tang_weights[both, 1] = -1.0
            if plus_only.any():
                difference[plus_only] = (
                    cells.centers[plus[plus_only]] - cells.centers[cell[plus_only]]
                )
                tang_cells[plus_only, 0] = plus[plus_only]
                tang_weights[plus_only, 0] = 1.0
                tang_cells[plus_only, 1] = cell[plus_only]
                tang_weights[plus_only, 1] = -1.0
            if minus_only.any():
                difference[minus_only] = (
                    cells.centers[cell[minus_only]] - cells.centers[minus[minus_only]]
                )
                tang_cells[minus_only, 0] = cell[minus_only]
                tang_weights[minus_only, 0] = 1.0
                tang_cells[minus_only, 1] = minus[minus_only]
                tang_weights[minus_only, 1] = -1.0
            need = np.flatnonzero(~(has_plus & has_minus))
            if need.size:
                combined: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
                width = 2
                for position in need:
                    index = int(position)
                    global_index = int(cell[index])
                    plus_terms = None
                    minus_terms = None
                    if has_plus[index]:
                        plus_terms = (
                            np.array([plus[index]], dtype=np.int64),
                            np.ones(1),
                        )
                    else:
                        plus_terms = finer_side(global_index, other, 1)
                    if has_minus[index]:
                        minus_terms = (
                            np.array([minus[index]], dtype=np.int64),
                            np.ones(1),
                        )
                    else:
                        minus_terms = finer_side(global_index, other, -1)
                    if plus_terms is not None and minus_terms is not None:
                        plus_cells, plus_weights = plus_terms
                        minus_cells, minus_weights = minus_terms
                        columns = np.concatenate((plus_cells, minus_cells))
                        weights = np.concatenate((plus_weights, -minus_weights))
                        vector = (
                            plus_weights @ cells.centers[plus_cells]
                            - minus_weights @ cells.centers[minus_cells]
                        )
                    elif plus_terms is not None:
                        plus_cells, plus_weights = plus_terms
                        columns = np.concatenate(
                            (plus_cells, np.array([global_index], dtype=np.int64))
                        )
                        weights = np.concatenate((plus_weights, np.array([-1.0])))
                        vector = (
                            plus_weights @ cells.centers[plus_cells]
                            - cells.centers[global_index]
                        )
                    elif minus_terms is not None:
                        minus_cells, minus_weights = minus_terms
                        columns = np.concatenate(
                            (minus_cells, np.array([global_index], dtype=np.int64))
                        )
                        weights = np.concatenate((-minus_weights, np.array([1.0])))
                        vector = (
                            cells.centers[global_index]
                            - minus_weights @ cells.centers[minus_cells]
                        )
                    else:
                        difference[position] = 0.0
                        tang_cells[position] = 0
                        tang_weights[position] = 0.0
                        missing[position] = True
                        continue
                    missing[position] = False
                    difference[position] = vector
                    width = max(width, columns.size)
                    combined.append((position, columns, weights, vector))
                if combined:
                    cells_width = np.zeros((count, width), dtype=np.int64)
                    weights_width = np.zeros((count, width))
                    cells_width[:, :2] = tang_cells
                    weights_width[:, :2] = tang_weights
                    for position, columns, weights, vector in combined:
                        cells_width[position] = 0
                        weights_width[position] = 0.0
                        cells_width[position, : columns.size] = columns
                        weights_width[position, : columns.size] = weights
                        difference[position] = vector
                    tang_cells = cells_width
                    tang_weights = weights_width
            return difference, tang_cells, tang_weights, missing

        def tangential_face(
            low: np.ndarray, high: np.ndarray, other: int
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """The averaged tangential equation of a face from its two cells."""
            low_vec, low_cells, low_weights, low_missing = tangential_side(low, other)
            high_vec, high_cells, high_weights, high_missing = tangential_side(
                high, other
            )
            width = max(low_cells.shape[1], high_cells.shape[1])
            if low_cells.shape[1] < width:
                pad = width - low_cells.shape[1]
                low_cells = np.pad(low_cells, ((0, 0), (0, pad)))
                low_weights = np.pad(low_weights, ((0, 0), (0, pad)))
            if high_cells.shape[1] < width:
                pad = width - high_cells.shape[1]
                high_cells = np.pad(high_cells, ((0, 0), (0, pad)))
                high_weights = np.pad(high_weights, ((0, 0), (0, pad)))
            both = ~low_missing & ~high_missing
            share_low = np.where(both, 0.5, 1.0) * ~low_missing
            share_high = np.where(both, 0.5, 1.0) * ~high_missing
            vector = share_low[:, None] * low_vec + share_high[:, None] * high_vec
            face_cells = np.concatenate((low_cells, high_cells), axis=1)
            face_weights = np.concatenate(
                (
                    share_low[:, None] * low_weights,
                    share_high[:, None] * high_weights,
                ),
                axis=1,
            )
            return vector, face_cells, face_weights

        def flux_geometry(
            normal: np.ndarray,
            low: np.ndarray,
            high: np.ndarray,
            others: list[int],
            normal_vector: np.ndarray,
        ) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
            """The geometric coefficients of the normal and tangential terms."""
            rows = [normal_vector]
            tangents: list[tuple[np.ndarray, np.ndarray]] = []
            for other in others:
                tangent_vector, tangent_cells, tangent_weights = tangential_face(
                    low, high, other
                )
                rows.append(tangent_vector)
                tangents.append((tangent_cells, tangent_weights))
            return _adjoint_solve(rows, normal), tangents

        for axis in range(ndim):
            others = [other for other in range(ndim) if other != axis]
            faces = cells.faces(axis)
            low_all, high_all = faces["low"], faces["high"]
            if not low_all.size:
                continue
            plane = faces["plane"]
            start, count = faces["start"], faces["count"]
            if ndim == 2:
                start, count = start[:, None], count[:, None]
            position = lower[axis] + plane * spacing[axis]
            middles = []
            for column, other in enumerate(others):
                first = lower[other] + start[:, column] * spacing[other]
                width = count[:, column] * spacing[other]
                middles.append(first + 0.5 * width)
            middle = np.stack(middles, axis=1) if ndim == 3 else middles[0]
            logical = _face_points(ndim, axis, position, middle)
            extent = _extent(count) * np.prod([spacing[other] for other in others])
            cofactor = mapping.cofactor(logical)
            normal = (
                np.stack(
                    [np.asarray(cofactor[d, axis]).reshape(-1) for d in range(ndim)],
                    axis=1,
                )
                * extent[:, None]
            )
            same = cells.level[low_all] == cells.level[high_all]

            if same.any():
                low, high = low_all[same], high_all[same]
                normal_vector = cells.centers[high] - cells.centers[low]
                normal_cells = np.stack((low, high), axis=1)
                normal_weights = np.tile(np.array([-1.0, 1.0]), (low.size, 1))
                coefficients, tangents = flux_geometry(
                    normal[same], low, high, others, normal_vector
                )
                columns = np.concatenate(
                    [normal_cells, *[tang_cells for tang_cells, _ in tangents]],
                    axis=1,
                )
                weights = np.concatenate(
                    [
                        coefficients[:, :1] * normal_weights,
                        *[
                            coefficients[:, row : row + 1] * tang_weights
                            for row, (_, tang_weights) in enumerate(tangents, start=1)
                        ],
                    ],
                    axis=1,
                )
                add_group(low, high, columns, weights)

            mixed = ~same
            if mixed.any():
                low, high = low_all[mixed], high_all[mixed]
                low_fine = cells.level[low] > cells.level[high]
                fine = np.where(low_fine, low, high)
                coarse = np.where(low_fine, high, low)
                mixed_start = start[mixed, 0] if ndim == 2 else start[mixed]
                mixed_count = count[mixed, 0] if ndim == 2 else count[mixed]

                def mixed_interpolation(
                    a: int = axis,
                    c: np.ndarray = coarse,
                    s: np.ndarray = mixed_start,
                    n: np.ndarray = mixed_count,
                ) -> tuple[np.ndarray, np.ndarray]:
                    return self._interpolation(a, c, s, n)

                coarse_cells, coarse_weights = self._memo(
                    ("nonorthogonal_interpolation", axis), mixed_interpolation
                )
                normal_cells = np.concatenate((fine[:, None], coarse_cells), axis=1)
                normal_weights = np.zeros(normal_cells.shape)
                normal_weights[:, 0] = np.where(low_fine, -1.0, 1.0)
                normal_weights[:, 1:] = np.where(
                    low_fine[:, None], coarse_weights, -coarse_weights
                )
                normal_vector = np.zeros((low.size, ndim))
                for k in range(normal_cells.shape[1]):
                    normal_vector += (
                        normal_weights[:, k, None] * cells.centers[normal_cells[:, k]]
                    )
                coefficients, tangents = flux_geometry(
                    normal[mixed], low, high, others, normal_vector
                )
                columns = np.concatenate(
                    [normal_cells, *[tang_cells for tang_cells, _ in tangents]],
                    axis=1,
                )
                weights = np.concatenate(
                    [
                        coefficients[:, :1] * normal_weights,
                        *[
                            coefficients[:, row : row + 1] * tang_weights
                            for row, (_, tang_weights) in enumerate(tangents, start=1)
                        ],
                    ],
                    axis=1,
                )
                add_group(low, high, columns, weights)

            boundary = cells.boundary(axis)
            if not boundary["cell"].size:
                continue
            if not boundary["rectangle"].all():
                raise NotImplementedError(
                    "a non-orthogonal mapped CellOperator takes a rectangular "
                    "domain boundary"
                )
            names = self._face_names(axis, boundary)
            for face_name, condition in self._faces.items():
                mine = names == face_name
                if not mine.any():
                    continue
                bc = boundary["cell"][mine]
                side = np.where(boundary["side"][mine] == 1, 1.0, -1.0)
                plane_b = boundary["plane"][mine]
                start_b, count_b = boundary["start"][mine], boundary["count"][mine]
                if ndim == 2:
                    start_b, count_b = start_b[:, None], count_b[:, None]
                position_b = lower[axis] + plane_b * spacing[axis]
                middles_b = []
                for column, other in enumerate(others):
                    first_b = lower[other] + start_b[:, column] * spacing[other]
                    width = count_b[:, column] * spacing[other]
                    middles_b.append(first_b + 0.5 * width)
                middle_b_axes = (
                    np.stack(middles_b, axis=1) if ndim == 3 else middles_b[0]
                )
                logical_b = _face_points(ndim, axis, position_b, middle_b_axes)
                extent_b = _extent(count_b) * np.prod(
                    [spacing[other] for other in others]
                )
                coordinates = hierarchy.physical_points(logical_b)
                point_arrays = tuple(
                    np.asarray(value, dtype=float) for value in coordinates
                )
                face_points = np.column_stack(point_arrays)
                cofactor = mapping.cofactor(logical_b)
                normal = (
                    np.stack(
                        [
                            np.asarray(cofactor[d, axis]).reshape(-1)
                            for d in range(ndim)
                        ],
                        axis=1,
                    )
                    * extent_b[:, None]
                    * side[:, None]
                )
                normal_difference = face_points - cells.centers[bc]
                tang_data = []
                for other in others:
                    step = span_along(cells.span, other)[bc] * spacing[other]
                    period = owner.shape[other] * spacing[other]
                    upper = lower[other] + period
                    middle_b = logical_b[other]
                    if hierarchy.periodic[other]:
                        if np.any(step >= period * (1.0 - 1.0e-12)):
                            raise NotImplementedError(
                                "a non-orthogonal mapped CellOperator needs at least "
                                "two cells along every periodic axis"
                            )
                        plus_mid = lower[other] + np.mod(
                            middle_b + step - lower[other], period
                        )
                        minus_mid = lower[other] + np.mod(
                            middle_b - step - lower[other], period
                        )
                        has_plus = np.ones(bc.size, dtype=bool)
                        has_minus = np.ones(bc.size, dtype=bool)
                    else:
                        tolerance = 1.0e-12 * max(1.0, abs(upper))
                        raw_plus = middle_b + step
                        raw_minus = middle_b - step
                        has_plus = raw_plus <= upper + tolerance
                        has_minus = raw_minus >= lower[other] - tolerance
                        plus_mid = np.where(has_plus, raw_plus, middle_b)
                        minus_mid = np.where(has_minus, raw_minus, middle_b)
                    plus_logical = list(logical_b)
                    minus_logical = list(logical_b)
                    plus_logical[other] = plus_mid
                    minus_logical[other] = minus_mid
                    plus_coordinates = hierarchy.physical_points(tuple(plus_logical))
                    minus_coordinates = hierarchy.physical_points(tuple(minus_logical))
                    plus_points = np.column_stack(
                        [np.asarray(value, dtype=float) for value in plus_coordinates]
                    )
                    minus_points = np.column_stack(
                        [np.asarray(value, dtype=float) for value in minus_coordinates]
                    )
                    if not np.all(has_plus | has_minus):
                        raise NotImplementedError(
                            "a non-orthogonal mapped CellOperator needs at least two "
                            "cells along every axis"
                        )
                    both = has_plus & has_minus
                    plus_only = has_plus & ~has_minus
                    minus_only = has_minus & ~has_plus
                    tang_difference = np.zeros(face_points.shape)
                    weight_center = np.zeros(bc.size)
                    weight_plus = np.zeros(bc.size)
                    weight_minus = np.zeros(bc.size)
                    if both.any():
                        tang_difference[both] = plus_points[both] - minus_points[both]
                        weight_plus[both] = 1.0
                        weight_minus[both] = -1.0
                    if plus_only.any():
                        tang_difference[plus_only] = (
                            plus_points[plus_only] - face_points[plus_only]
                        )
                        weight_plus[plus_only] = 1.0
                        weight_center[plus_only] = -1.0
                    if minus_only.any():
                        tang_difference[minus_only] = (
                            face_points[minus_only] - minus_points[minus_only]
                        )
                        weight_center[minus_only] = 1.0
                        weight_minus[minus_only] = -1.0
                    tang_data.append(
                        (
                            tang_difference,
                            weight_center,
                            weight_plus,
                            weight_minus,
                            plus_points,
                            minus_points,
                            has_plus,
                            has_minus,
                        )
                    )
                rows = [normal_difference] + [data[0] for data in tang_data]
                coefficients = _adjoint_solve(rows, normal)
                coefficient_center = coefficients[:, 0]
                coefficient_tangents = [coefficients[:, row] for row in range(1, ndim)]
                point_tuple = tuple(point_arrays)
                if isinstance(condition, Dirichlet):
                    add_diagonal(bc, coefficient_center)
                    strength_center = coefficient_center.copy()
                    for coefficient_tangent, data in zip(
                        coefficient_tangents, tang_data, strict=True
                    ):
                        strength_center += coefficient_tangent * data[1]
                    wall_groups.append(
                        (
                            bc,
                            strength_center,
                            np.ones(bc.size),
                            ("face", face_name, point_tuple),
                        )
                    )
                    for coefficient_tangent, data in zip(
                        coefficient_tangents, tang_data, strict=True
                    ):
                        (
                            _,
                            _,
                            weight_plus,
                            weight_minus,
                            plus_points,
                            minus_points,
                            has_plus,
                            has_minus,
                        ) = data
                        if has_plus.any():
                            wall_groups.append(
                                (
                                    bc[has_plus],
                                    (coefficient_tangent * weight_plus)[has_plus],
                                    np.ones(int(has_plus.sum())),
                                    (
                                        "face",
                                        face_name,
                                        tuple(
                                            plus_points[has_plus, d]
                                            for d in range(ndim)
                                        ),
                                    ),
                                )
                            )
                        if has_minus.any():
                            wall_groups.append(
                                (
                                    bc[has_minus],
                                    (coefficient_tangent * weight_minus)[has_minus],
                                    np.ones(int(has_minus.sum())),
                                    (
                                        "face",
                                        face_name,
                                        tuple(
                                            minus_points[has_minus, d]
                                            for d in range(ndim)
                                        ),
                                    ),
                                )
                            )
                else:
                    # the same midpoint area vector the flux above uses, not a
                    # quadrature of the curved face: a linear field then stays exact
                    area = np.linalg.norm(normal, axis=1)
                    flux_groups.append((bc, face_name, point_tuple, area))

        face_low = (
            np.concatenate(face_low_parts)
            if face_low_parts
            else np.zeros(0, dtype=np.int64)
        )
        face_high = (
            np.concatenate(face_high_parts)
            if face_high_parts
            else np.zeros(0, dtype=np.int64)
        )
        if entry_weight:
            entry_faces = np.concatenate(entry_face).astype(np.int64, copy=False)
            entry_rows = np.concatenate(entry_row).astype(np.int64, copy=False)
            entry_cols = np.concatenate(entry_col).astype(np.int64, copy=False)
            entry_weights = np.concatenate(entry_weight)
        else:
            entry_faces = entry_rows = entry_cols = np.zeros(0, dtype=np.int64)
            entry_weights = np.zeros(0)
        n = cells.num_cells
        if entry_rows.size and n:
            keys = entry_rows * n + entry_cols
            unique, inverse = np.unique(keys, return_inverse=True)
            csr_indices = (unique % n).astype(index_type(n))
            counts = np.bincount(unique // n, minlength=n)
            csr_indptr = np.zeros(n + 1, dtype=index_type(n))
            csr_indptr[1:] = np.cumsum(counts)
            csr = inverse.astype(index_type(inverse.size), copy=False)
            csr_size = int(csr_indptr[-1])
            del keys, unique
        else:
            csr = np.zeros(0, dtype=index_type(max(1, n)))
            csr_indices = np.zeros(0, dtype=index_type(max(1, n)))
            csr_indptr = np.zeros(n + 1, dtype=index_type(max(1, n)))
            csr_size = 0
        return {
            "face_low": face_low,
            "face_high": face_high,
            "entry_face": entry_faces,
            "entry_weight": entry_weights,
            "csr": csr,
            "csr_indices": csr_indices,
            "csr_indptr": csr_indptr,
            "csr_size": csr_size,
            "wall": wall_groups,
            "flux": flux_groups,
        }

    def _nonorthogonal_pattern(self) -> dict[str, Any]:
        """The non-orthogonal faces, stencils and CSR pattern, found once."""
        cached = self._geometry.get(("nonorthogonal",))
        if cached is not None:
            return cached
        geometry = None
        if (
            self._part is None
            and getattr(self, "_share_geometry", False)
            and self._nonorthogonal_mapped
        ):
            hierarchy = self.cells.hierarchy
            key = (self._layout, self._condition_signature())
            table = _NONORTHOGONAL_CACHE.get(hierarchy)
            if table is None:
                table = {}
                _NONORTHOGONAL_CACHE[hierarchy] = table
            geometry = table.get(key)
            if geometry is None:
                geometry = self._build_nonorthogonal_geometry()
                table[key] = geometry
        else:
            geometry = self._build_nonorthogonal_geometry()
        self._geometry[("nonorthogonal",)] = geometry
        return geometry

    def _assemble_nonorthogonal(self) -> None:
        """Assemble the non-orthogonal mapped stiffness from its cached geometry."""
        cells = self.cells
        n = cells.num_cells
        diffusion = self.diffusion
        geometry = self._nonorthogonal_pattern()
        self._wall_cells = []
        self._wall_strength = []
        self._wall_weight = []
        self._wall_value = []
        for group_cells, strength, weight, value in geometry["wall"]:
            self._wall_cells.append(group_cells)
            self._wall_strength.append(diffusion[group_cells] * strength)
            self._wall_weight.append(weight)
            self._wall_value.append(value)
        self._flux_cells = []
        self._flux = []
        for group_cells, face_name, points, area in geometry["flux"]:
            self._flux_cells.append(group_cells)
            self._flux.append((face_name, points, diffusion[group_cells], area))
        self._float_cells = []
        self._float_cross = []
        self._float_self = []
        self._float_body = []
        self._unsymmetric = []
        self._one_sided = np.zeros(n, dtype=bool)
        kappa = self._face_mean(
            diffusion[geometry["face_low"]], diffusion[geometry["face_high"]]
        )
        weights = kappa[geometry["entry_face"]] * geometry["entry_weight"]
        data = np.bincount(
            geometry["csr"], weights=weights, minlength=geometry["csr_size"]
        )
        self._stiffness = sparse.csr_matrix(
            (data, geometry["csr_indices"], geometry["csr_indptr"]), shape=(n, n)
        )
        self.assembled_rows = n
        self._reduce()
        self._symmetric = False

    def _assemble(self) -> None:
        """The face energy (real, symmetric) and the boundary couplings."""
        if self._nonorthogonal_mapped:
            self._assemble_nonorthogonal()
            return
        cells = self.cells
        n = cells.num_cells
        stencil_cells, stencil_weights, strengths, diagonal = self._couplings()
        strength = np.concatenate(strengths) if strengths else np.zeros(0)
        unsymmetric = [vals for _, _, vals in self._unsymmetric]
        self._one_sided = np.zeros(n, dtype=bool)
        for rows, _, _ in self._unsymmetric:
            self._one_sided[rows] = True
        if self._pattern is None:
            # the entries and the sparsity pattern depend on the mesh, the bodies and
            # the conditions only: found once; a new assembly (`set_diffusion`) then
            # only multiplies and sums values
            self._pattern = self._entries(
                stencil_cells, stencil_weights, self._unsymmetric, n
            )
        pattern = self._pattern
        vals = np.concatenate(
            [
                strength[pattern["entry_face"]] * pattern["entry_weight"],
                *unsymmetric,
                diagonal,
            ]
        )
        self._stiffness = sparse.csr_matrix(
            (
                np.bincount(pattern["csr"], vals, minlength=pattern["csr_size"]),
                pattern["csr_indices"],
                pattern["csr_indptr"],
            ),
            shape=(n, n),
        )
        del vals
        self.assembled_rows = n
        self._reduce()

    def _entries_of(
        self,
        rows: np.ndarray,
        stencil_cells: list[np.ndarray],
        stencil_weights: list[np.ndarray],
        strengths: list[np.ndarray],
        diagonal: np.ndarray,
    ) -> sparse.csr_matrix:
        """The ``rows`` (a mask) of the stiffness, summed from the faces' stencils."""
        place = np.cumsum(rows) - 1
        chosen = np.flatnonzero(rows)
        row_parts, columns, values = [chosen], [chosen], [diagonal[chosen]]
        for index, weight, strength in zip(
            stencil_cells, stencil_weights, strengths, strict=True
        ):
            for p, q in np.ndindex(index.shape[1], index.shape[1]):
                keep = np.flatnonzero(
                    (weight[:, p] != 0.0) & (weight[:, q] != 0.0) & rows[index[:, p]]
                )
                row_parts.append(index[keep, p])
                columns.append(index[keep, q])
                values.append(strength[keep] * (weight[keep, p] * weight[keep, q]))
        for row, column, value in self._unsymmetric:
            keep = np.flatnonzero(rows[row])
            row_parts.append(row[keep])
            columns.append(column[keep])
            values.append(value[keep])
        return sparse.csr_matrix(
            (
                np.concatenate(values),
                (place[np.concatenate(row_parts)], np.concatenate(columns)),
            ),
            shape=(chosen.size, rows.size),
        )

    def _splice_walls(
        self, old: CellOperator, kept: np.ndarray, rows: np.ndarray
    ) -> None:
        """The boundary couplings after a move: of ``old`` those with a ``kept`` cell.

        ``kept`` is the new number of every old cell whose row stays, -1 for the
        others; of the new couplings those of the cells ``rows`` (a mask) count. The
        couplings of one face of the domain, or of the bodies, become one part.
        """

        def parts(names: tuple[str, ...], key: Callable[[tuple], Any]) -> None:
            """Splice the lists ``names``, the first one that of the cells."""
            merged: dict[Any, list[tuple]] = {}
            for operator in (old, self):
                lists = (getattr(operator, name) for name in names)
                for cell, *entries in zip(*lists, strict=True):
                    if operator is old:
                        cell = kept[cell]
                        chosen = np.flatnonzero(cell >= 0)
                    else:
                        chosen = np.flatnonzero(rows[cell])
                    if chosen.size:
                        part = tuple(_taken(e, chosen) for e in (cell, *entries))
                        merged.setdefault(key(part), []).append(part)
            for number, name in enumerate(names):
                joined = [
                    _joined([part[number] for part in same]) for same in merged.values()
                ]
                setattr(self, name, joined)

        parts(
            ("_wall_cells", "_wall_strength", "_wall_weight", "_wall_value"),
            lambda part: part[-1][:2] if part[-1][0] == "face" else "body",
        )
        parts(("_flux_cells", "_flux"), lambda part: part[-1][0])
        parts(
            ("_float_cells", "_float_cross", "_float_self", "_float_body"),
            lambda part: "floating",
        )

    def _assemble_moved(self, old: CellOperator, change: CellChange) -> bool:
        """The couplings after some patches moved: those of ``old`` away from them.

        The stencil of a face looks no further than the base cells next to those of its
        two cells: only the rows of the cells in and next to the region of the move
        change, with ``coarse_fine="symmetric"``, where a coarse cell's neighbours have
        a share of its faces, also those next to them. A kept cell whose diffusion
        changed counts as moved, and so do those at the surface of a body: its shape is
        the user's function, which may have changed since. ``False`` (nothing is done) if
        that is most of the domain.
        """
        cells, move = self.cells, change.move
        stays = np.flatnonzero(change.source >= 0)
        other = self.diffusion[stays] != old.diffusion[change.source[stays]]
        other |= self._owner[stays] != old._owner[change.source[stays]]
        region = move.region
        if other.any():
            region = region | move.base_cells(cells.lattice[stays[other]])
        if self._embedded:
            solid = move.base_cells(cells.lattice[self.solid])
            open_cells = move.base_cells(cells.lattice[~self.solid])
            region = region | (solid & move.near(open_cells))
        around = near = move.near(region)
        if self.coarse_fine == "symmetric":
            near = move.near(near)
            around = move.near(near)
        if near.mean() > MAX_ASSEMBLED_SHARE:
            return False
        rows = move.cells_in(near, cells.lattice)
        self._part = rows if around is near else move.cells_in(around, cells.lattice)
        try:
            fresh = self._entries_of(rows, *self._couplings())
        finally:
            self._part = None
        source = np.where(rows, -1, change.source)
        self._stiffness = spliced(old.stiffness, fresh, source, change.to_new)
        self._one_sided = change.take(old._one_sided, False)
        self._one_sided[rows] = False
        for one_sided, _, _ in self._unsymmetric:
            self._one_sided[one_sided[rows[one_sided]]] = True
        self._unsymmetric = []
        kept = np.where(change.to_new >= 0, change.to_new, 0)
        kept[(change.to_new < 0) | rows[kept]] = -1
        self._splice_walls(old, kept, rows)
        self.assembled_rows = int(rows.sum())
        self._reduce()
        self._changed_rows = rows
        return True

    def _fast_backend(self) -> Any | None:
        """The multigrid options of the selected backend, or None for LU/AMG."""
        backend = self.backend
        if isinstance(backend, CellMultigridBackend):
            if self.cells.num_cells <= FAST_MULTIGRID_MIN_CELLS:
                return None
            if (
                backend.smoother != "chebyshev"
                or backend.coarsest_unknowns != COARSEST_UNKNOWNS
                or backend.num_threads is not None
            ):
                return None
            return backend
        if isinstance(backend, CellAutoBackend):
            count = self.cells.num_cells
            hierarchy = self.cells.hierarchy
            least = FAST_MULTIGRID_MIN_CELLS
            if _ranks(hierarchy.comm) > 1:
                least = max(least, AUTO_LU_UNKNOWNS_ON_RANKS)
            if count > least:
                return backend.multigrid
        return None

    @staticmethod
    def _fast_reaction_scalar(reaction: CellValue) -> float | None:
        if callable(reaction):
            return None
        values = np.asarray(reaction)
        if values.ndim != 0 or np.iscomplexobj(values):
            return None
        value = float(values)
        if not np.isfinite(value):
            return None
        return value

    def _try_fast_setup(self, reaction: CellValue) -> bool:
        """Use the compiled structured-cell solver when its conditions hold."""
        if not self._factorize or self._embedded:
            return False
        options = self._fast_backend()
        if options is None:
            return False
        reaction_scalar = self._fast_reaction_scalar(reaction)
        if reaction_scalar is None:
            return False
        if not central_nested_eligible(
            self.cells.hierarchy,
            embedded=self._embedded,
            component=self.component,
            reaction=reaction_scalar,
        ):
            return False
        parsed = parse_conditions(self._faces)
        if parsed is None:
            return False
        mask, specs = parsed
        if self.cells.num_cells and not (mask or reaction_scalar != 0.0):
            raise ValueError(
                "the operator is singular: without a Dirichlet face, a body or a "
                "reaction the solution is only known up to a constant"
            )
        comm = self.cells.hierarchy.comm
        self._fast_options = {
            "rtol": float(getattr(options, "rtol", 1.0e-10)),
            "max_iterations": int(getattr(options, "max_iterations", 200)),
            "smoothing_steps": int(getattr(options, "smoothing_steps", 1)),
            "warm_start": int(getattr(options, "warm_start", 0)),
            # the other ranks assemble too, and wait on their cores while rank 0 solves
            "num_threads": threads_per_rank(comm) if _ranks(comm) > 1 else None,
        }
        try:
            solver = CompiledCellSolver(
                self.cells.hierarchy,
                self.cells,
                self.diffusion,
                reaction_scalar,
                self._faces,
                self.coarse_fine,
                self._mean,
                **self._fast_options,
            )
        except ZeroDiagonalError:
            self._fast_options = None
            return False
        n = self.cells.num_cells
        self._fast_mode = True
        self._fast = solver
        self.solver = solver
        self._chosen_backend = options
        self.solver_setups = 1
        self._pattern = None
        self._stiffness = None
        self._geometry = {}
        self._factorization = None
        self._preconditioner = None
        self._system = None
        self._owner = np.zeros(0, dtype=np.int64)
        self._float_column = np.zeros(0, dtype=np.int64)
        self._floating = ()
        self.solid = np.zeros(n, dtype=bool)
        self.free = np.arange(n, dtype=np.int64)
        self._values = np.zeros(0, dtype=complex)
        self._constant = np.zeros(0, dtype=complex)
        self._wall_cells = []
        self._wall_strength = []
        self._wall_weight = []
        self._wall_value = []
        self._flux_cells = []
        self._flux = []
        self._float_cells = []
        self._float_cross = []
        self._float_self = []
        self._float_body = []
        self._unsymmetric = []
        self._reaction_arg = reaction_scalar
        self.reaction = np.asarray(reaction_scalar, dtype=float)
        return True

    @sp.profile("patchwork.cell_operator_setup", tags=PROFILE_TAGS)
    def __init__(
        self,
        hierarchy: AMRHierarchy,
        *,
        diffusion: CellValue = 1.0,
        reaction: CellValue = 0.0,
        component: str = "scalar",
        faces: Mapping[str, Dirichlet | Neumann] | None = None,
        embedded: Sequence[Body] = (),
        mean: str = "harmonic",
        coarse_fine: str | None = None,
        min_fraction: float = 1.0e-3,
        cells: CompositeCells | None = None,
        factorize: bool = True,
        reuse_factorization: bool = False,
        backend: str | Backend | CellMultigridBackend | CellAutoBackend = "auto",
        rtol: float = 1.0e-12,
        cut_cells: Any = None,
        cut_boundary: Any = None,
        redistribution: str = "merge",
        order: int = 6,
        samples: int = 8,
        maxiter: int = 200,
        _moved: tuple[CellOperator, PatchMove] | None = None,
        _general: bool = False,
    ) -> None:
        """Assemble the operator and set up its backend.

        With ``cut_cells`` (a 6.1 `CutCellGeometry` on ``hierarchy``) the
        cut-cell operator is assembled on its fluid leaf cells instead of the
        all-cell operator; ``cut_boundary`` is its embedded boundary condition
        (`Dirichlet`, `Neumann`, `EmbeddedDirichlet`, `EmbeddedFloating` or a
        sequence), ``redistribution="merge"`` the small-cell state
        redistribution, and ``backend`` the solver (``"lu"``, ``"gmres"``,
        ``"iterative"``, ``"petsc"``, ``"amg"``, ``"multigrid"``, ``"auto"``
        or ``"distributed"``).
        """
        self._faces: dict[str, Any] = {}
        self._nonorthogonal_mapped = False
        if cut_cells is not None:
            if embedded:
                raise ValueError("give cut_cells or embedded bodies, not both")
            if component != "scalar":
                raise ValueError("cut cells take only component='scalar'")
            from patchwork.solvers.cut_cell_operator import CutCellOperator

            cut_backend = (
                backend
                if isinstance(backend, str)
                else getattr(backend, "name", "auto")
            )
            cut = CutCellOperator(
                hierarchy,
                geometry=cut_cells,
                boundary=cut_boundary,
                faces=faces,
                diffusion=diffusion,
                reaction=reaction,
                mean=mean,
                coarse_fine="conservative" if coarse_fine is None else coarse_fine,
                min_fraction=min_fraction,
                redistribution=redistribution,
                order=order,
                samples=samples,
                factorize=factorize,
                backend=cut_backend,
                rtol=rtol,
                maxiter=maxiter,
            )
            self._cut_cell = cut
            self.cut_cell = cut
            self.hierarchy = cut.hierarchy
            self.cells = cut.cells
            self.free = cut.free
            self.solid = cut.solid
            self.component = "scalar"
            self.coarse_fine = cut.coarse_fine
            self._factorize = bool(factorize)
            self.reuse_factorization = False
            self.rtol = float(rtol)
            self._embedded = ()
            self._faces = dict(cut._faces)
            self.diffusion = cut.diffusion_cells
            self.reaction = cut.reaction_cells
            self.matrix = cut.matrix
            self._stiffness = cut.stiffness
            self._constant = cut.constant
            self.last_solve = cut.last_solve
            self.backend = cut.backend_requested
            self.backend_used = cut.backend_used
            self.solver_info = cut.solver_info
            self._layout = hierarchy_layout(hierarchy)
            self.solver_setups = 0
            self.solver_updates = 0
            self.condition_updates = 0
            self._diffusion_arg = diffusion
            self._reaction_arg = reaction
            return
        if (
            cut_boundary is not None
            or redistribution != "merge"
            or order != 6
            or samples != 8
            or maxiter != 200
        ):
            raise ValueError("cut-cell options need cut_cells")
        if coarse_fine is None:
            coarse_fine = "symmetric" if hierarchy.mapped else "conservative"
        if coarse_fine not in ("symmetric", "conservative"):
            raise ValueError(
                f"coarse_fine must be 'symmetric' or 'conservative', got {coarse_fine!r}"
            )
        self.coarse_fine = coarse_fine
        if component not in COMPONENTS:
            raise ValueError(
                f"component must be one of {COMPONENTS}, got {component!r}"
            )
        if component == "azimuthal" and not hierarchy.cylindrical:
            raise ValueError(
                "an azimuthal component needs a cylindrical hierarchy; in the "
                "Cartesian plane the curl-curl of a normal component is the scalar"
            )
        if hierarchy.mapped:
            if component == "azimuthal":
                raise ValueError("a mapped hierarchy takes no azimuthal component")
            if embedded:
                raise NotImplementedError(
                    "a mapped hierarchy takes no embedded bodies: the faces are "
                    "not axis-aligned"
                )
            if coarse_fine == "conservative":
                raise NotImplementedError(
                    "a mapped hierarchy takes coarse_fine='symmetric' only"
                )
        if mean not in ("harmonic", "arithmetic"):
            raise ValueError(f"mean must be 'harmonic' or 'arithmetic', got {mean!r}")
        change = None
        if _moved is not None:
            change = CellChange(_moved[1], _moved[0].cells)
            cells = CompositeCells(hierarchy, change=change)
        self._share_geometry = cells is None and _moved is None
        self.cells = CompositeCells(hierarchy) if cells is None else cells
        self._layout = (
            hierarchy_layout(hierarchy) if _moved is None else _moved[1].layouts[1]
        )
        if self.cells.mapped:
            cache = self._mapped_layout_cache()
            orthogonal = None if cache is None else cache.get("orthogonal")
            if orthogonal is None:
                orthogonal = _orthogonal_mapped(self.cells)
                if cache is not None:
                    cache["orthogonal"] = orthogonal
            self._nonorthogonal_mapped = not orthogonal
        else:
            self._nonorthogonal_mapped = False
        if self._nonorthogonal_mapped:
            if hierarchy.ndim not in (2, 3):
                raise NotImplementedError(
                    "a non-orthogonal mapped CellOperator is built in 2D or 3D only"
                )
        self.solver_setups = 0
        self.solver_updates = 0
        self.condition_updates = 0
        self.component = component
        self._azimuthal = component == "azimuthal"
        self._mean = mean
        self._min_fraction = float(min_fraction)
        self._factorize = bool(factorize)
        self.reuse_factorization = bool(reuse_factorization)
        self.rtol = float(rtol)
        self.backend = cell_backend_of(backend, max(self.rtol, 1.0e-11))
        self._pattern: dict[str, Any] | None = None
        self._stiffness: sparse.csr_matrix | None = None
        self._geometry: dict[tuple, Any] = {}
        #: The cells whose faces are assembled (a mask), all if ``None``.
        self._part: np.ndarray | None = None
        #: The rows of the stiffness that the last assembly built: fewer than all
        #: after a `rebuild` on a hierarchy where some patches moved.
        self.assembled_rows = 0
        self._changed_rows: np.ndarray | None = None
        self._moved: tuple[CellOperator, CellChange] | None = None
        self._preconditioner: Any = None
        self._factorization: Any = None
        self.solver: Any = None
        self._solver_matrix: Any = None
        self._solver_backend_name: str | None = None
        self._chosen_backend: Any = None
        self._system: CellSystem | None = None
        #: Whether `CellMultigrid` failed on this operator: ``"auto"`` takes the LU instead.
        self._multigrid_failed = False
        #: Whether a source was a CuPy array: ``"auto"`` takes `CellMultigrid` earlier.
        self._on_device = _moved is not None and _moved[0]._on_device
        self._fast_mode = False
        self._fast: CompiledCellSolver | None = None
        self._fast_options: dict[str, Any] | None = None
        # what ``"auto"`` counts for the present coefficient, in solves of the LU: the time
        # the LU would have saved so far, and what it saves per solve
        self._lu_saving = 0.0
        self._lu_gain = 0.0
        # with the LU taken by that count: the attributes that only it needs, and whether
        # the present coefficient was solved with it
        self._lu_only: tuple[str, ...] | None = None
        self._lu_used = False
        self._first_rank_threads: int | None = None
        # the general operator beside the compiled solver, for CuPy sources, with the
        # diffusion, reaction and conditions it has
        self._beside: tuple[CellOperator, tuple[Any, ...]] | None = None
        # device copies of the vectors of `_solve_on_device`, with the host ones
        self._device_vectors: tuple[tuple[Any, ...], tuple[Any, ...]] | None = None
        #: How the last `solve` went: ``"direct"`` (LU), an integer (the
        #: corrections with a previous LU factorization) or ``"iterative"``.
        self.last_solve: str | int = "direct"
        #: Krylov iterations of the last iterative solve.
        self.iterations = 0
        self._embedded: tuple[Body, ...] = tuple(embedded)
        self._diffusion_arg = diffusion
        self._reaction_arg = reaction
        self._faces = self._face_conditions(hierarchy, faces)
        self.diffusion = self.cells.evaluate(diffusion)
        if np.any(self.diffusion < 0.0):
            raise ValueError("the diffusion coefficient must not be negative")
        # ``_general``: assembled, also where the compiled solver could take it
        if not _general and self._try_fast_setup(reaction):
            return
        self._classify_bodies()
        if (
            not self._nonorthogonal_mapped
            and _moved is not None
            and change is not None
            and self._assemble_moved(_moved[0], change)
        ):
            self._moved = (_moved[0], change)
        else:
            self._assemble()
        try:
            self.set_reaction(reaction)
        finally:
            # nothing of the old operator is kept alive
            self._moved = self._changed_rows = None

    def _assemble_general(self) -> None:
        """Assemble the matrices and set up the backend, without the compiled solver."""
        self._fast_mode = False
        self._fast = None
        self._fast_options = None
        self._beside = None
        self.solver = None
        self._chosen_backend = None
        self._classify_bodies()
        self._assemble()
        self.set_reaction(self._reaction_arg)

    def _ensure_fast_solver(self) -> CompiledCellSolver:
        """The compiled solver, rebuilt after close if it was released."""
        if self._fast is None:
            assert self._fast_options is not None
            mask, specs = parse_conditions(self._faces) or (0, [])
            if self.cells.num_cells and not (mask or float(self.reaction) != 0.0):
                raise ValueError(
                    "the operator is singular: without a Dirichlet face, a body or a "
                    "reaction the solution is only known up to a constant"
                )
            solver = CompiledCellSolver(
                self.cells.hierarchy,
                self.cells,
                self.diffusion,
                float(self.reaction),
                self._faces,
                self.coarse_fine,
                self._mean,
                **self._fast_options,
            )
            self._fast = solver
            self.solver = solver
            self.solver_setups += 1
        return self._fast

    def _update_fast(self, **changes: Any) -> bool:
        """Give the compiled solver new values, or assemble the general operator.

        The latter, with ``False``, where the diagonal is zero: it solves the operator or
        says why not. The new coefficients and conditions are stored already.
        """
        self._lu_saving = 0.0
        try:
            self._ensure_fast_solver().update(diffusion=self.diffusion, **changes)
        except ZeroDiagonalError:
            self._assemble_general()
            return False
        self.solver_updates += 1
        return True

    def _count_solve(self) -> None:
        """Add what the LU would have saved in the last solve of the compiled solver."""
        if not isinstance(self.backend, CellAutoBackend):
            return
        cells = self.cells.num_cells
        threads = self._first_rank_threads or _num_threads()
        threaded = threads > 1 and cells > AUTO_THREADED_CELLS
        solve = AUTO_LU_SOLVE_THREADED if threaded else AUTO_LU_SOLVE
        slow = self.iterations > AUTO_FAST_ITERATIONS
        self._lu_gain = max(self.iterations / solve - 1.0, 0.0) if slow else 0.0
        self._lu_saving += self._lu_gain

    @contextmanager
    def _all_or_nothing(self) -> Iterator[None]:
        """Take the operator back to what it was if a change is refused halfway.

        The arrays of the operator are replaced, never written into, so references to
        them are enough; the cache of the geometry is filled in place and copied. The
        solvers are updated in place and may be large: the old one is not kept, and is
        set up again at the next solve after a refused change.
        """
        solvers = ("_fast", "solver", "_solver_matrix", "_solver_backend_name")
        solvers += ("_factorization", "_preconditioner")
        before = {k: v for k, v in self.__dict__.items() if k not in solvers}
        before["_geometry"] = dict(self._geometry)
        try:
            yield
        except BaseException:
            self.__dict__.clear()
            self.__dict__.update(before, **dict.fromkeys(solvers))
            raise

    @property
    def _num_unknowns(self) -> int:
        return int(self.free.size + len(self._floating))

    def _check_anchored(self, c: np.ndarray) -> None:
        if not self._num_unknowns:
            return
        anchored = (
            bool(self._wall_cells and any(cells.size for cells in self._wall_cells))
            or bool(np.any(c[self.free] != 0.0))
            or (self._azimuthal and self.cells.hierarchy.on_axis)
        )
        if not anchored:
            raise ValueError(
                "the operator is singular: without a Dirichlet face, a body or a "
                "reaction the solution is only known up to a constant"
            )
        if self._num_unknowns:
            # its rows without an entry other than zero
            nonzero = np.zeros(self._num_unknowns, dtype=bool)
            nonzero[self.matrix.indices[self.matrix.data != 0.0]] = True
            empty = ~nonzero
            if empty.any():
                raise ValueError(
                    f"the operator is singular: {int(empty.sum())} unknowns have "
                    "neither diffusion nor reaction"
                )

    def _factorize_matrix(self) -> None:
        self._check_anchored(self.reaction)
        if not self._num_unknowns:
            return
        taken = -np.real(self.reaction[self.free]) * self._volumes_free
        indefinite = bool(np.any(taken > 0.0))
        pivots = indefinite and bool(
            np.any(taken > COLAMD_REACTION * self._stiffness_free.diagonal())
        )
        singular = (
            "the operator is singular: the negative reaction is minus an eigenvalue of the "
            "diffusion, up to rounding"
        )
        try:
            factorization = scipy.sparse.linalg.splu(
                self.matrix, permc_spec="COLAMD" if pivots else "MMD_AT_PLUS_A"
            )
        except RuntimeError as error:
            if indefinite and "singular" in str(error):
                raise ValueError(singular) from error
            raise
        if indefinite:
            condition = _condition(factorization, self.matrix)
            if condition > SINGULAR_CONDITION:
                raise ValueError(f"{singular} (condition number {condition:.0e})")
        self._factorization = factorization
        self.solver_setups += 1

    def _take_lu(self) -> bool:
        """Go on with the LU if the solves so far would have paid for it.

        Asked before a solve, not after one: the last solve with a coefficient then sets
        up nothing. Not beside a multigrid for CuPy sources, and not above the size where
        ``"auto"`` prefers the multigrid of assembled levels.
        """
        if (
            self._lu_saving < AUTO_LU_SETUP
            or self._beside is not None
            or self._on_device
            or self.cells.num_cells > AUTO_LU_UNKNOWNS
        ):
            return False
        before = set(self.__dict__)
        refusals: tuple[type[Exception], ...] = (ValueError, RuntimeError)
        if _ranks(self.cells.hierarchy.comm) == 1:
            refusals += (MemoryError,)  # one rank alone must not decide this
        try:
            with self._all_or_nothing():
                self._assemble_general()
                if self._factorization is None:  # left to the next solve otherwise
                    self._factorize_matrix()
                self._lu_only = tuple(set(self.__dict__) - before)
                self._lu_used = False
        except refusals:
            # (nearly) singular, which the multigrid solves: not asked again
            self._lu_saving = -math.inf
            return False
        return True

    def _lu_did_not_pay(self) -> bool:
        """Before a new coefficient: whether the LU, taken by the count, was not worth it.

        If the last coefficient had enough solves to pay for the LU, the next one is
        expected to have them too. Two changes without a solve between them are one.
        """
        if self._lu_only is None or not self._lu_used:
            return False
        paid = self._lu_saving >= AUTO_LU_SETUP
        self._lu_saving = 0.0
        self._lu_used = False
        return not paid

    def _back_to_compiled(self, reaction: CellValue) -> bool:
        """Set the compiled solver up again in place of the LU taken by the count."""
        added = self._lu_only
        assert added is not None
        setups = self.solver_setups
        if not self._try_fast_setup(reaction):
            return False
        for name in added:
            self.__dict__.pop(name, None)
        self.solver_setups = setups + 1
        self._lu_only = None
        self._lu_saving = 0.0
        return True

    def _check_layout(self) -> None:
        """Raise if the hierarchy changed since the operator was assembled."""
        require_layout(self.cells.hierarchy, self._layout, "CellOperator")

    def _fast_unknowns(
        self, source: CellValue | None, integrated: np.ndarray | None
    ) -> np.ndarray:
        """The compiled solver's solution, on this rank alone."""
        cells = self.cells
        solver = self._ensure_fast_solver()
        load = None
        if integrated is not None:
            load = np.asarray(integrated)
            if load.shape != (cells.num_cells,):
                raise ValueError(
                    f"expected values on the {cells.num_cells} cells, got {load.shape}"
                )
        else:
            values = np.asarray(
                source(*cells.centers.T) if callable(source) else source
            )
            if values.shape == (cells.num_cells,) and not np.iscomplexobj(values):
                solver.prepare_leaf_rhs(values)
            else:
                dtype = complex if np.iscomplexobj(values) else float
                load = solver.scale_leaf(cells.evaluate(values, dtype=dtype))
            del values
        if load is not None:
            solver.prepare_rhs(np.real(load))
        result = solver.solve_prepared()
        if not solver.iterations and not solver.warm and np.any(solver._b):
            raise NotConvergedError("the norm of the right-hand side underflows")
        if load is not None and np.any(np.imag(load)):
            # the prescribed values are real: they are in the real part only
            solver.prepare_rhs(np.imag(load), boundary=False)
            result = result + 1j * solver.solve_prepared()
        return result

    def _unknowns_of_first_rank(
        self, comm: Any, source: CellValue | None, integrated: np.ndarray | None
    ) -> np.ndarray:
        """`_fast_unknowns` of rank 0 on every rank, or its error. Collective."""
        solver = self._ensure_fast_solver()
        result = error = head = None
        if comm.Get_rank() == 0:
            try:
                result = self._fast_unknowns(source, integrated)
            except Exception as failure:  # noqa: BLE001 - raised below, on all ranks
                error = failure
            # the same type everywhere, so that every rank handles it alike
            shared = (NotConvergedError, TypeError, ValueError)
            head = (
                None if error is None else str(error) or type(error).__name__,
                type(error) if type(error) in shared else RuntimeError,
                None if result is None else result.dtype,
                solver.iterations,
                solver.last_residual,
                # the ranks may have different numbers of threads
                solver.num_threads or _num_threads(),
            )
        (
            text,
            kind,
            dtype,
            solver.iterations,
            solver.last_residual,
            self._first_rank_threads,
        ) = comm.bcast(head, root=0)
        solver.residuals = [solver.last_residual]
        if error is not None:
            raise error
        if text is not None:
            raise kind(f"rank 0: {text}")
        if result is None:
            result = np.empty(self.cells.num_cells, dtype=dtype)
        comm.Bcast(result, root=0)
        return result

    def _fast_solve(
        self,
        source: CellValue | str | None,
        potential: str | None,
        integrated: np.ndarray | None,
        charge: np.ndarray | None,
    ) -> np.ndarray:
        if charge is not None:
            raise ValueError("charge needs cut_cells")
        cells = self.cells
        self._check_layout()
        if (source is None) == (integrated is None):
            raise ValueError("give either a source or an integrated source")
        if self._take_lu():
            return self.solve(source, potential, integrated=integrated)
        solver = self._ensure_fast_solver()
        values, load = source, integrated
        if isinstance(source, str):
            values, load = None, solver.scale_leaf(cells.from_patches(source))
        comm = cells.hierarchy.comm
        try:
            if _ranks(comm) > 1:
                result = self._unknowns_of_first_rank(comm, values, load)  # type: ignore[arg-type]
            else:
                result = self._fast_unknowns(values, load)  # type: ignore[arg-type]
        except NotConvergedError:
            if _ranks(comm) == 1 and not np.all(np.isfinite(solver._b)):
                raise  # the source is at fault, not the solver
            # large jumps of the coefficient, or values outside the range of its
            # float32 levels: the LU or the general multigrid takes them, from here on
            with self._all_or_nothing():
                self._assemble_general()
            return self.solve(source, potential, integrated=integrated)
        self.iterations = int(solver.iterations)
        self.last_solve = "iterative"
        self._count_solve()
        if potential is not None:
            hierarchy = cells.hierarchy
            if potential not in hierarchy.field_names:
                hierarchy.allocate_field(potential, dtype=result.dtype)
            cells.to_patches(result, potential)
        return result

    @property
    def stiffness(self) -> sparse.csr_matrix:
        """The face couplings on all leaf cells (CSR), with the walls' and surfaces' diagonal terms."""
        if hasattr(self, "_cut_cell"):
            return self._cut_cell.stiffness
        assert self._stiffness is not None
        return self._stiffness

    def _sync_cut(self) -> None:
        """Copy the cut-cell delegate's current matrices and solver state."""
        cut = self._cut_cell
        self.matrix = cut.matrix
        self._stiffness = cut.stiffness
        self._constant = cut.constant
        self._faces = dict(cut._faces)
        self.diffusion = cut.diffusion_cells
        self.reaction = cut.reaction_cells
        self.last_solve = cut.last_solve
        self.backend_used = cut.backend_used
        self.solver_info = cut.solver_info

    # Values ---------------------------------------------------------------------#
    def _update_values(self) -> None:
        """The share of the right-hand side the prescribed values give."""
        n = self.cells.num_cells
        constant = np.zeros(n, dtype=complex)
        for cell, strength, weight, value in zip(
            self._wall_cells,
            self._wall_strength,
            self._wall_weight,
            self._wall_value,
            strict=True,
        ):
            if value[0] == "face":
                _, face, points = value
                condition = self._faces[face]
                assert isinstance(condition, Dirichlet)
                prescribed = _evaluate_complex(condition.value, *points)
            else:
                _, bodies = value
                prescribed = np.array(
                    [getattr(body, "value", 0.0) for body in self._embedded],
                    dtype=complex,
                )[bodies]
            np.add.at(constant, cell, strength * weight * prescribed)
        for cell, (face, points, conductivity, area) in zip(
            self._flux_cells, self._flux, strict=True
        ):
            condition = self._faces[face]
            assert isinstance(condition, Neumann)
            gradient = _evaluate_complex(condition.gradient, *points)
            np.add.at(constant, cell, conductivity * area * gradient)
        self._constant = constant[self.free]
        values = np.zeros(n, dtype=complex)
        if self._embedded:
            body_values = np.array(
                [getattr(body, "value", 0.0) for body in self._embedded], dtype=complex
            )
            values[self.solid] = body_values[self._owner[self.solid]]
        self._values = values
        self._float_source = np.array(
            [self._embedded[k].source for k in self._floating],  # type: ignore[union-attr]
            dtype=complex,
        )

    def _has_inner_walls(self) -> bool:
        """Whether the domain has faces that are not on the sides of its box."""
        return any(
            not self.cells.boundary(axis)["rectangle"].all()
            for axis in range(self.cells.hierarchy.ndim)
        )

    def _refuse_singular(
        self,
        faces: Mapping[str, Dirichlet | Neumann],
        bodies: Sequence[Body],
        reaction: np.ndarray,
    ) -> None:
        """Raise if nothing would fix the constant of the solution."""
        if not self._factorize or not self._num_unknowns:
            return
        if (
            any(
                isinstance(condition, Dirichlet)
                for face, condition in faces.items()
                if face != INNER
            )
            or any(isinstance(body, EmbeddedDirichlet) for body in bodies)
            or np.any(reaction != 0.0)
            or (self._azimuthal and self.cells.hierarchy.on_axis)
            or (isinstance(faces.get(INNER), Dirichlet) and self._has_inner_walls())
        ):
            return
        raise ValueError(
            "the operator is singular: without a Dirichlet face, a body or a "
            "reaction the solution is only known up to a constant"
        )

    def set_conditions(
        self,
        faces: Mapping[str, Dirichlet | Neumann] | None = None,
        body_values: Sequence[complex] | None = None,
        *,
        embedded: Sequence[Body] | None = None,
        boundary: Any = None,
    ) -> None:
        """Change prescribed values, or the conditions' rows, and update the solver.

        ``faces`` replaces the conditions of the listed faces; a change of kind
        (Dirichlet to Neumann or back) and ``embedded`` (new bodies) change the
        rows and invalidate the cached pattern and solver, which are reassembled
        with a fresh setup. A value change on the same faces and bodies only
        updates the right-hand side without assembling or factorizing again.
        ``body_values`` are the new values of the embedded bodies: the value of
        a fixed one, the ``source`` of a floating one.
        For a cut-cell operator ``boundary`` replaces the embedded boundary condition.
        """
        if hasattr(self, "_cut_cell"):
            if body_values is not None and boundary is not None:
                raise ValueError("give body_values or boundary, not both")
            if body_values is not None:
                conditions = self._cut_cell._body_conditions
                if len(body_values) != len(conditions):
                    raise ValueError("one value per embedded body condition is needed")
                updated = []
                for condition, value in zip(conditions, body_values, strict=True):
                    if isinstance(condition, EmbeddedFloating):
                        updated.append(EmbeddedFloating(condition.inside, value))
                    elif isinstance(condition, EmbeddedDirichlet):
                        updated.append(
                            EmbeddedDirichlet(condition.inside, value)  # type: ignore[arg-type]
                        )
                    elif isinstance(condition, Dirichlet):
                        updated.append(Dirichlet(value))  # type: ignore[arg-type]
                    else:
                        raise ValueError(
                            "body_values needs embedded or Dirichlet body conditions"
                        )
                boundary = updated
            self._cut_cell.set_conditions(faces=faces, boundary=boundary)
            self._sync_cut()
            return
        if boundary is not None:
            raise ValueError("boundary needs cut_cells")
        self._check_layout()
        # everything is checked before anything is stored: a refused call changes nothing
        kind_changed = False
        new_faces = dict(self._faces)
        for face, condition in (faces or {}).items():
            if face not in new_faces:
                raise ValueError(f"{face} takes no condition")
            kind_changed |= type(condition) is not type(new_faces[face])
            new_faces[face] = condition
        embedded_changed = embedded is not None
        bodies = self._embedded if embedded is None else tuple(embedded)
        if body_values is not None:
            if len(body_values) != len(bodies):
                raise ValueError("one value per embedded body is needed")
            bodies = tuple(
                (
                    EmbeddedFloating(body.inside, value, body.fraction)
                    if isinstance(body, EmbeddedFloating)
                    else EmbeddedDirichlet(body.inside, value, body.fraction)  # type: ignore[arg-type]
                )
                for body, value in zip(bodies, body_values, strict=True)
            )
        self._refuse_singular(new_faces, bodies, self.reaction)
        with self._all_or_nothing():
            self._faces, self._embedded = new_faces, bodies
            if self._fast_mode:
                parsed = parse_conditions(new_faces)
                if bodies or parsed is None:
                    # bodies, and complex or varying values
                    self._assemble_general()
                else:
                    mask, specs = parsed
                    if kind_changed:
                        self._update_fast(boundary_mask=mask, condition_specs=specs)
                    else:
                        self._ensure_fast_solver().set_conditions(specs, mask)
                self.condition_updates += 1
                return

            if kind_changed or embedded_changed:
                if self._lu_did_not_pay() and self._back_to_compiled(
                    self._reaction_arg
                ):
                    self.condition_updates += 1
                    return
                self._pattern = None
                self._geometry = {}
                self._factorization = None
                self._preconditioner = None
                self.solver = None
                self._solver_matrix = None
                self._solver_backend_name = None
                self._chosen_backend = None
                self._classify_bodies()
                self._assemble()
                self.set_reaction(self._reaction_arg)
            else:
                self._update_values()
            self.condition_updates += 1

    def _cell_system(self) -> CellSystem:
        """The assembled operator as the iterative backends receive it."""
        return CellSystem(
            matrix=self.matrix,
            cells=self.cells,
            free=self.free,
            num_unknowns=self._num_unknowns,
            floating=len(self._floating),
            embedded=self._embedded,
            symmetric=self._symmetric,
            complex=bool(np.iscomplexobj(self.matrix)),
            comm=self.cells.hierarchy.comm,
        )

    @staticmethod
    def _is_lu(backend: Any | None) -> bool:
        """Whether ``backend`` is the LU path (also ``None`` before selection)."""
        return backend is None or backend.name == "lu"

    def _resolve_backend(self, system: CellSystem) -> Any:
        """The backend for ``system``: ``"auto"`` chooses, complex falls back to LU."""
        backend: Any = self.backend
        if backend.name == "auto":
            if self._multigrid_failed:
                return backend.lu  # type: ignore[attr-defined]
            return backend.choose(system, device=self._on_device)  # type: ignore[attr-defined]
        if self._is_lu(backend):
            return backend
        if system.complex:
            # complex reactions (magnetoquasistatic) take the LU; the iterative
            # backends are real
            return LUBackend()
        hierarchy = system.cells.hierarchy
        if getattr(hierarchy, "mapped", False) and not isinstance(
            backend, CellMultigridBackend
        ):
            raise ValueError(
                "CellOperator on a mapped hierarchy takes backend='lu' or "
                f"'multigrid' only ({backend.name!r} is not built for maps)"
            )
        ranks = _ranks(system.comm)
        if ranks > 1:
            if isinstance(backend, CellMultigridBackend):
                raise ValueError(ONE_RANK)
            raise ValueError(
                f"backend {backend.name!r} of CellOperator runs on one rank only; "
                f"on {ranks} ranks use backend='lu'"
            )
        return backend

    def _device_would_change(self) -> bool:
        """Whether ``"auto"`` leaves its LU for `CellMultigrid` at a CuPy source."""
        backend = self.backend
        return (
            isinstance(backend, CellAutoBackend)
            and not self._fast_mode
            and not self._on_device
            and self._system is not None
            and self._is_lu(self._chosen_backend)
            and backend.choose(self._system, device=True) is backend.multigrid
        )

    def _system_change(
        self, backend: Any
    ) -> tuple[CellMultigrid, CellSystemChange] | None:
        """The old operator's multigrid and how the unknowns and rows follow from its own.

        ``None`` if there is none to start from: no move, another backend, or a solver
        that was released or never took the old operator's last matrix.
        """
        if self._moved is None or not isinstance(backend, CellMultigridBackend):
            return None
        old, change = self._moved
        if (
            backend is not old._chosen_backend
            or type(old.solver) is not CellMultigrid
            or old._solver_matrix is not old.matrix
        ):
            return None
        assert self._changed_rows is not None
        rows = self._changed_rows[self.free]
        numbers = renumbering(old.free, self.free, change.to_new)
        source = inverse(numbers, self.free.size)
        stays = np.flatnonzero(source >= 0)
        rows[stays] |= (
            self.reaction[self.free[stays]] != old.reaction[old.free[source[stays]]]
        )
        # the rows of the floating bodies sum over their whole surface
        bodies = np.arange(len(self._floating))
        return old.solver, CellSystemChange(
            unknowns=np.concatenate((numbers, self.free.size + bodies)),
            source=np.concatenate((source, old.free.size + bodies)),
            rows=np.concatenate((rows, np.ones(bodies.size, dtype=bool))),
            move=change.move,
        )

    def _setup_iterative(self) -> None:
        """Set up the iterative solver of the current matrix."""
        self._check_anchored(self.reaction)
        if not self._num_unknowns:
            self.solver = None
            self._solver_matrix = None
            self._solver_backend_name = None
            return
        system = self._system
        backend = self._chosen_backend
        assert system is not None and backend is not None
        reason = backend.unsupported(system)
        if reason is not None:
            raise ValueError(reason)
        change = self._system_change(backend)
        if change is None:
            self.solver = backend.setup(system)
        else:
            self.solver = backend.setup(system, _moved=change)
        self._solver_matrix = system.matrix
        self._solver_backend_name = backend.name
        self.solver_setups += 1

    def _new_matrix(self) -> None:
        """The matrix changed: select its backend and update or set it up."""
        system = self._cell_system()
        self._system = system
        chosen = self._resolve_backend(system)
        self._chosen_backend = chosen
        old_factors = self._factorization or self._preconditioner
        old_solver = self.solver
        old_solver_backend = self._solver_backend_name
        self._factorization = None
        self._preconditioner = None
        self.solver = None
        self._solver_matrix = None
        self._solver_backend_name = None
        if self._is_lu(chosen):
            del old_solver
            reuse = (
                self.reuse_factorization
                and old_factors is not None
                and not system.complex
            )
            self._preconditioner = old_factors if reuse else None
            # the old factors go before the new ones are computed: never two at once
            del old_factors
            if reuse:
                self.solver_updates += 1
            elif self._factorize and self._device_would_change():
                self._check_anchored(self.reaction)  # factorized by a host solve
            elif self._factorize:
                self._factorize_matrix()
        else:
            # iterative backends keep no LU
            del old_factors
            reusable = (
                old_solver is not None
                and old_solver_backend == chosen.name
                and callable(getattr(old_solver, "update", None))
            )
            if reusable:
                self.solver = old_solver
                self._solver_backend_name = old_solver_backend
                if self._factorize:
                    self._check_anchored(self.reaction)
                    reason = chosen.unsupported(system)
                    if reason is not None:
                        raise ValueError(reason)
                    self.solver.update(system)
                    self._solver_matrix = system.matrix
                    self.solver_updates += 1
            else:
                del old_solver
                if self._factorize:
                    self._setup_iterative()

    def close(self) -> None:
        """Release the cached solver state; a later solve sets it up again.

        The assembled operator and its pattern stay; only the factorization or
        iterative solver is evicted, which is what bounds the memory kept by a
        solver that is no longer needed.
        """
        self._device_vectors = None
        if self._fast_mode:
            self._fast = None
            self._beside = None
            self.solver = None
            return
        self._factorization = None
        self._preconditioner = None
        self.solver = None
        self._solver_matrix = None
        self._solver_backend_name = None

    def _same_kinds(self, faces: Mapping[str, Dirichlet | Neumann]) -> bool:
        """Whether ``faces`` give the same stencils: only the values may differ."""
        return all(
            type(condition) is type(faces.get(face, Dirichlet(0.0)))
            and _is_symmetry(condition) == _is_symmetry(faces.get(face, Dirichlet(0.0)))
            for face, condition in self._faces.items()
        )

    def rebuild(self, hierarchy: AMRHierarchy, **options: Any) -> CellOperator:
        """Build an operator for ``hierarchy``, reusing the setup if the layout is unchanged.

        With the same patch layout the cells, pattern and solver are reused,
        with independent copies of the mutable conditions, values and solver
        containers (only the hierarchy binding is replaced). For a changed layout
        an operator is assembled with the same configuration (diffusion, reaction,
        faces, bodies, ...), overridden by ``options``. If only some patches came or
        went (`PatchMove`), the cells, the rows of the operator and the
        interpolations and coarse operators of its multigrid (not those of the
        compiled solver) are kept away from them and only the rest is built
        (`assembled_rows`); the result is that of a fresh operator. A diffusion or
        reaction array belongs to the old layout: it must be given again.
        A body changed in place takes effect with a changed layout only.
        """
        self._check_layout()
        layout = hierarchy_layout(hierarchy)
        if not options and layout == self._layout:
            from copy import copy  # noqa: PLC0415

            new = copy(self)
            if self._fast_mode:
                cells = copy(self.cells)
                cells.hierarchy = hierarchy
                new.cells = cells
                new._faces = dict(self._faces)
                new._embedded = tuple(self._embedded)
                assert self._fast_options is not None
                new._fast = CompiledCellSolver(
                    hierarchy,
                    cells,
                    self.diffusion,
                    float(self.reaction),
                    new._faces,
                    self.coarse_fine,
                    self._mean,
                    **self._fast_options,
                )
                new.solver = new._fast
                new._beside = None  # its hierarchy is the old one
                new._fast_options = dict(self._fast_options)
                return new
            cells = copy(self.cells)
            cells.hierarchy = hierarchy
            new.cells = cells
            new._faces = dict(self._faces)
            new._embedded = tuple(self._embedded)
            new._geometry = dict(self._geometry)
            new._values = self._values.copy()
            new._constant = self._constant.copy()
            new._float_source = self._float_source.copy()
            if self.solver is not None:
                new.solver = copy_solver(self.solver)
            return new
        defaults: dict[str, Any] = {
            "diffusion": self._diffusion_arg,
            "reaction": self._reaction_arg,
            "faces": dict(self._faces),
            "embedded": self._embedded,
            "mean": self._mean,
            "coarse_fine": self.coarse_fine,
            "component": self.component,
            "min_fraction": self._min_fraction,
            "factorize": self._factorize,
            "reuse_factorization": self.reuse_factorization,
            "backend": self.backend,
            "rtol": self.rtol,
        }
        if layout != self._layout:
            require_scalars(
                {key: defaults[key] for key in ("diffusion", "reaction")}, options
            )
        defaults.update(options)
        same = set(options) <= {"diffusion", "reaction", "faces"}
        if same and not self._fast_mode and self._same_kinds(defaults["faces"]):
            move = PatchMove.between(self._layout, layout)
            if move is not None:
                defaults["_moved"] = (self, move)
        return CellOperator(hierarchy, **defaults)

    @sp.profile("patchwork.cell_operator_factorize", tags=PROFILE_TAGS)
    def set_reaction(self, reaction: CellValue) -> None:
        """Use a new reaction coefficient ``c``: set the backend up again.

        A complex ``c`` makes the operator complex symmetric and takes the LU
        (the iterative backends are real).
        """
        if hasattr(self, "_cut_cell"):
            self._cut_cell.set_reaction(reaction)
            self._sync_cut()
            return
        self._check_layout()
        c = self.cells.evaluate(reaction, dtype=complex)
        if np.all(np.imag(c) == 0.0):
            c = np.real(c)
        self._refuse_singular(self._faces, self._embedded, c)
        with self._all_or_nothing():
            if self._fast_mode:
                value = self._fast_reaction_scalar(reaction)
                if value is None:
                    # complex or varying
                    self._reaction_arg = reaction
                    self._assemble_general()
                    return
                self._ensure_fast_solver()  # with the old reaction if it was released
                self._reaction_arg = value
                if self._update_fast(reaction=value):
                    self.reaction = np.asarray(value, dtype=float)
                return

            self._reaction_arg = reaction
            if self._lu_did_not_pay() and self._back_to_compiled(reaction):
                return
            self.reaction = c
            if self.free.size == self.cells.num_cells:
                # no bodies: every cell has a diagonal entry to add the reaction to
                stiffness = self._stiffness_free
                data = stiffness.data.astype(np.result_type(stiffness.data, c))
                columns = np.repeat(np.arange(c.size), np.diff(stiffness.indptr))
                data[stiffness.indices == columns] += c * self._volumes_free
                free_block = sparse.csc_matrix(
                    (data, stiffness.indices, stiffness.indptr), shape=stiffness.shape
                )
            else:
                free_block = self._stiffness_free + sparse.diags(
                    c[self.free] * self._volumes_free
                )
            if self._floating:
                self.matrix = sparse.bmat(
                    [
                        [free_block, self.floating_coupling],
                        [self.floating_coupling.T, self._floating_self],
                    ]
                ).tocsc()
            else:
                self.matrix = free_block.tocsc()
            self._update_values()
            self._new_matrix()

    @sp.profile("patchwork.cell_operator_set_diffusion", tags=PROFILE_TAGS)
    def set_diffusion(self, diffusion: CellValue) -> None:
        """Use a new diffusion coefficient ``a``: assemble the values again, not the mesh.

        The faces, their stencils and the sparsity pattern are those of the
        first assembly; only the coefficients change. The reaction stays.
        """
        if hasattr(self, "_cut_cell"):
            self._cut_cell.set_diffusion(diffusion)
            self._sync_cut()
            return
        self._check_layout()
        values = self.cells.evaluate(diffusion)
        if np.any(values < 0.0):
            raise ValueError("the diffusion coefficient must not be negative")
        with self._all_or_nothing():
            self._diffusion_arg = diffusion
            self.diffusion = values
            if self._fast_mode:
                self._update_fast()
                return
            if self._lu_did_not_pay() and self._back_to_compiled(self._reaction_arg):
                return
            self._assemble()
            reaction = self._reaction_arg
            self.set_reaction(self.reaction)
            self._reaction_arg = reaction  # a number or a function, not its values here

    # Solving --------------------------------------------------------------------#
    @property
    def constant(self) -> np.ndarray:
        """The share of the right-hand side of the unknowns that prescribed values give."""
        if hasattr(self, "_cut_cell"):
            return self._cut_cell.constant
        if self._fast_mode:
            return self._ensure_fast_solver().constant_leaf()
        return self._constant

    def _preconditioned(self, right_hand_side: np.ndarray) -> np.ndarray | None:
        """Defect correction with the previous factorization; ``None`` if it is slow.

        ``x += LU^{-1} (b - A x)`` until the residual is ``rtol`` of ``b``: one
        product and one pair of triangular solves per iteration, converging at the
        rate of the change of the matrix since the factorization. Once that takes
        more than `MAX_REUSE_ITERATIONS` iterations, or an iteration does not
        reduce the residual tenfold, the caller factorizes the new matrix.
        """
        if np.iscomplexobj(right_hand_side):
            if np.any(np.imag(right_hand_side) != 0.0):
                return None
            right_hand_side = np.real(right_hand_side)
        factorization = self._preconditioner
        matrix = self.matrix
        target = self.rtol * float(np.linalg.norm(right_hand_side))
        unknowns = factorization.solve(right_hand_side)
        previous = np.inf
        for iteration in range(1, MAX_REUSE_ITERATIONS + 1):
            residual = right_hand_side - matrix @ unknowns
            size = float(np.linalg.norm(residual))
            if size <= target:
                self.last_solve = iteration - 1
                return unknowns
            if size > 0.1 * previous:
                break
            previous = size
            unknowns = unknowns + factorization.solve(residual)
        self._preconditioner = None
        return None

    def _solve_iterative(self, right_hand_side: np.ndarray) -> np.ndarray:
        """Solve with the iterative backend, real and imaginary parts separately."""
        solver = self.solver
        if np.iscomplexobj(right_hand_side):
            if not np.any(np.imag(right_hand_side)):
                return solver.solve(np.ascontiguousarray(np.real(right_hand_side)))
            real = solver.solve(np.ascontiguousarray(np.real(right_hand_side)))
            imag = solver.solve(np.ascontiguousarray(np.imag(right_hand_side)))
            return real + 1j * imag
        return solver.solve(np.ascontiguousarray(right_hand_side))

    def _may_leave_multigrid(self, right_hand_side: Any) -> bool:
        """Whether ``"auto"`` goes on with the LU after `CellMultigrid` failed.

        Not for a right-hand side with NaN or infinity, which no solver takes.
        """
        finite = xp.get_array_module(right_hand_side).isfinite(right_hand_side)
        return isinstance(self.backend, CellAutoBackend) and bool(finite.all())

    def _leave_multigrid(self) -> None:
        """Take the LU from here on; the compiled solver stays until it fails itself."""
        with self._all_or_nothing():
            self._multigrid_failed = True
            self._beside = None
            if not self._fast_mode:
                self._new_matrix()

    def _ready_iterative(self) -> None:
        """Set the iterative solver up, or give it the current matrix."""
        if self.solver is None:
            self._setup_iterative()
        elif self._solver_matrix is not self.matrix:
            update = getattr(self.solver, "update", None)
            if callable(update):
                self._check_anchored(self.reaction)
                update(self._system)
                self._solver_matrix = self.matrix
                self.solver_updates += 1
            else:
                self._setup_iterative()

    def _general_operator(self) -> CellOperator:
        """The operator with a multigrid of assembled levels, beside the compiled solver."""
        # these are replaced by a change, never written into
        current = (self.diffusion, self.reaction, self._faces)
        if self._beside is not None:
            general, had = self._beside
            changed = [
                k
                for k, (new, old) in enumerate(zip(current, had, strict=True))
                if new is not old
            ]
            if not changed:
                return general
            self._beside = None  # an error below must not leave it half changed
            if len(changed) == 1:
                if changed[0] == 0:
                    general.set_diffusion(self.diffusion)
                elif changed[0] == 1:
                    general.set_reaction(self.reaction)
                else:
                    general.set_conditions(self._faces)
                self._beside = (general, current)
                return general
        options = self._fast_options
        assert options is not None
        general = CellOperator(
            self.cells.hierarchy,
            diffusion=self.diffusion,
            reaction=float(self.reaction),
            faces=dict(self._faces),
            mean=self._mean,
            coarse_fine=self.coarse_fine,
            cells=self.cells,
            rtol=self.rtol,
            backend=CellMultigridBackend(**options),
            _general=True,
        )
        self._beside = (general, current)
        return general

    def _device_operator(self) -> CellOperator | None:
        """The operator whose multigrid solves CuPy sources; ``None`` if the host does."""
        if hasattr(self, "_cut_cell"):
            return None
        self._check_layout()
        if _ranks(self.cells.hierarchy.comm) > 1:
            return None  # its multigrid runs on one rank
        if self._multigrid_failed:
            return None
        if self._lu_only is not None:
            # the LU taken by the count: host sources go on with the compiled solver
            with self._all_or_nothing():
                self._back_to_compiled(self._reaction_arg)
        if self._fast_mode:
            return self._general_operator()
        prescribed = (self._constant, self._values, self._float_source)
        if any(np.any(np.imag(values)) for values in prescribed):
            return None
        if self._device_would_change():
            with self._all_or_nothing():
                self._on_device = True
                self._new_matrix()
        if not self._num_unknowns or not isinstance(
            self._chosen_backend, CellMultigridBackend
        ):
            return None
        self._ready_iterative()
        return self

    def _vectors_on_device(self) -> tuple[Any, ...]:
        """The volumes, free cells and prescribed values on the device, copied once."""
        # replaced by a change, never written into
        hosts = (
            self.cells,
            self.free,
            self._constant,
            self._values,
            self._float_source,
            self._owner,
        )
        kept = self._device_vectors
        if kept is None or any(
            new is not old for new, old in zip(hosts, kept[0], strict=True)
        ):
            # the cells of the floating bodies and the unknown each takes
            bodies = np.flatnonzero(self._owner >= 0)
            columns = self._float_column[self._owner[bodies]]
            bodies = bodies[columns >= 0]
            columns = self.free.size + columns[columns >= 0]
            whole = not self._embedded
            copies = (
                xp.to_cupy(self.cells.volumes),
                None if whole else xp.to_cupy(self.free),
                xp.to_cupy(
                    np.concatenate(
                        (np.real(self._constant), np.real(self._float_source))
                    )
                ),
                xp.to_cupy(np.ascontiguousarray(np.real(self._values))),
                xp.to_cupy(bodies),
                xp.to_cupy(columns),
            )
            self._device_vectors = kept = (hosts, copies)
        return kept[1]

    def _solve_on_device(
        self, source: Any, potential: str | None, integrated: Any, charge: Any
    ) -> Any:
        """`solve` for a CuPy source: the solution on the device."""
        given = source if integrated is None else integrated
        operator = None
        if (
            charge is None
            and (source is None or integrated is None)  # else the host's error
            and given.dtype.kind != "c"
        ):
            operator = self._device_operator()
        if operator is None:
            # the backend of a cut-cell operator is a name
            if getattr(self.backend, "name", self.backend) == "auto":
                warnings.warn(
                    "backend='auto' of CellOperator solves this source on the host: "
                    "the device arrays are copied to and from the host",
                    RuntimeWarning,
                    stacklevel=4,
                )
            host = [
                xp.to_numpy(value) if xp.is_gpu(value) else value
                for value in (source, integrated, charge)
            ]
            return xp.to_cupy(
                self.solve(host[0], potential, integrated=host[1], charge=host[2])
            )
        module = xp.get_array_module(given)
        count = self.cells.num_cells
        if integrated is not None and integrated.shape != (count,):
            raise ValueError(
                f"expected values on the {count} cells, got {integrated.shape}"
            )
        volumes, free, constant, values, bodies, columns = operator._vectors_on_device()
        load = module.broadcast_to(module.asarray(given, dtype=float), (count,))
        if integrated is None:
            load = load * volumes
        right_hand_side = constant.copy()
        right_hand_side[: operator.free.size] += load if free is None else load[free]
        unknowns = None
        try:
            unknowns = operator.solver.solve(right_hand_side)
        except NotConvergedError:
            if not self._may_leave_multigrid(right_hand_side):
                raise
        finally:
            self.iterations = int(operator.solver.iterations)
            self.last_solve = "iterative"
        if unknowns is None:
            del operator
            self._leave_multigrid()
            return self._solve_on_device(source, potential, integrated, charge)
        if free is None:
            result = unknowns
        else:
            result = values.copy()
            result[free] = unknowns[: operator.free.size]
            result[bodies] = unknowns[columns]
        if potential is not None:
            hierarchy = self.cells.hierarchy
            if potential not in hierarchy.field_names:
                hierarchy.allocate_field(potential, dtype=float)
            self.cells.to_patches(xp.to_numpy(result), potential)
        return result

    @sp.profile("patchwork.cell_operator_solve", tags=PROFILE_TAGS)
    def solve(
        self,
        source: CellValue | str | None = None,
        potential: str | None = None,
        *,
        integrated: np.ndarray | None = None,
        charge: np.ndarray | None = None,
    ) -> np.ndarray:
        """Solve for a source ``f``; the solution on all leaf cells, ``(n,)``.

        ``source`` is a `CellValue` or the name of a cell-centered field;
        ``integrated`` is the source already integrated over each cell,
        ``V f``; on a cut-cell operator ``charge`` is the deposited marker
        charge. Body cells hold their values. With ``potential`` the result is
        also written to the cell-centered field of that name (allocated, complex
        if needed, on first use).

        A CuPy ``source``, ``integrated`` or ``charge`` gives a CuPy solution. The multigrid
        solves it on the device; where the operator uses the compiled solver, a
        general one is assembled beside it at the first such solve. The other
        backends, complex values and cut cells are solved on the host, with copies.
        """
        if any(xp.is_gpu(value) for value in (source, integrated, charge)):
            return self._solve_on_device(source, potential, integrated, charge)
        if hasattr(self, "_cut_cell"):
            result = self._cut_cell.solve(
                source,
                potential,
                integrated=integrated,
                charge=charge,
            )
            self._sync_cut()
            return result
        if charge is not None:
            raise ValueError("charge needs cut_cells")
        if self._fast_mode:
            return self._fast_solve(source, potential, integrated, charge)
        cells = self.cells
        self._check_layout()
        if (source is None) == (integrated is None):
            raise ValueError("give either a source or an integrated source")
        if integrated is not None:
            load = np.asarray(integrated)
            if load.shape != (cells.num_cells,):
                raise ValueError(
                    f"expected values on the {cells.num_cells} cells, got {load.shape}"
                )
        else:
            if isinstance(source, str):
                values = cells.from_patches(source)
            else:
                values = cells.evaluate(source, dtype=complex)  # type: ignore[arg-type]
            load = values * cells.volumes
        right_hand_side = load[self.free] + self._constant
        if self._floating:
            right_hand_side = np.concatenate([right_hand_side, self._float_source])
        result = self._values.copy()
        unknowns = None
        self.last_solve = "direct"
        if self._num_unknowns and not self._is_lu(self._chosen_backend):
            self._ready_iterative()
            try:
                unknowns = self._solve_iterative(right_hand_side)
            except NotConvergedError:
                if not self._may_leave_multigrid(right_hand_side):
                    raise
            finally:
                self.iterations = int(getattr(self.solver, "iterations", 0))
                self.last_solve = "iterative"
            if unknowns is None:
                # outside the handler, whose traceback keeps the multigrid alive
                self._leave_multigrid()
        if self._num_unknowns and unknowns is None:
            self.last_solve = "direct"
            if self._factorization is None and self._preconditioner is not None:
                unknowns = self._preconditioned(right_hand_side)
            if unknowns is None and self._factorization is None:
                self._factorize_matrix()
            if unknowns is None and self._factorization is not None:
                unknowns = _solve(
                    self._factorization, right_hand_side, np.iscomplexobj(self.matrix)
                )
            if self._lu_only is not None:
                self._lu_saving += self._lu_gain
                self._lu_used = True
        if unknowns is not None:
            result[self.free] = unknowns[: self.free.size]
            for k, number in enumerate(self._floating):
                result[self._owner == number] = unknowns[self.free.size + k]
        if np.all(np.imag(result) == 0.0):
            result = np.real(result)
        if potential is not None:
            hierarchy = cells.hierarchy
            if potential not in hierarchy.field_names:
                hierarchy.allocate_field(potential, dtype=result.dtype)
            cells.to_patches(result, potential)
        return result

    def apply(self, u: np.ndarray) -> np.ndarray:
        """``V (-div(a grad u) + c u)`` on the free cells for ``u`` on all cells.

        With the prescribed values in ``u``'s body cells; the residual of a
        solution is ``apply(u) - V f - constant``.
        """
        if hasattr(self, "_cut_cell"):
            return self._cut_cell.apply(u)
        if self._fast_mode:
            self._check_layout()
            solver = self._ensure_fast_solver()
            if np.iscomplexobj(u):
                return solver.apply_leaf(np.real(u)) + 1j * solver.apply_leaf(
                    np.imag(u)
                )
            return solver.apply_leaf(u)

        self._check_layout()
        u = np.asarray(u)
        free = self.free
        coupled = self.stiffness[free] @ u
        if self._floating:
            coupled = coupled + self.floating_coupling @ self.floating_values(u)
        return coupled + self.reaction[free] * self._volumes_free * u[free]

    def floating_values(self, u: np.ndarray) -> np.ndarray:
        """The values of the floating bodies in a solution ``u`` on all cells."""
        if hasattr(self, "_cut_cell"):
            return self._cut_cell.floating_values(u)
        u = np.asarray(u)
        return np.array(
            [u[np.flatnonzero(self._owner == number)[0]] for number in self._floating],
            dtype=u.dtype,
        )

    def _boundary_estimates(self, u, axis, add, radius) -> None:
        """The estimates of the domain's faces: walls, gradients, the axis."""
        cells = self.cells
        hierarchy = cells.hierarchy
        boundary = cells.boundary(axis)
        keep = ~self.solid[boundary["cell"]]
        boundary = {key: value[keep] for key, value in boundary.items()}
        cell = boundary["cell"]
        if not cell.size:
            return
        area, position, middle = cells.face_metric(
            axis, boundary["plane"], boundary["start"], boundary["count"]
        )
        length = _extent(boundary["count"])
        names = self._face_names(axis, boundary)
        # +1: the boundary is above the cell
        sign = np.where(boundary["side"] == 1, 1.0, -1.0)
        half = 0.5 * cells.sizes[cell, axis]
        centre = cells.centers[cell, axis]
        weighted = self._weight(axis, cell) * u[cell]
        on_axis = np.zeros(cell.size, dtype=bool)
        if hierarchy.on_axis and axis == 0:
            on_axis = names == "x_lower"
            if on_axis.any():
                c = centre[on_axis]
                if self._azimuthal:
                    # u = 0 on the axis, linear to the first centre: (1/r) d(r u)/dr
                    add(
                        cell[on_axis],
                        -0.5 * c,
                        2.0 * u[cell[on_axis]] / c,
                        length[on_axis],
                    )
                else:
                    add(cell[on_axis], -c, np.zeros(c.shape), length[on_axis])
        coordinates = _face_points(hierarchy.ndim, axis, position, middle)
        if hierarchy.mapped:
            coordinates = hierarchy.physical_points(coordinates)
        for face, condition in self._faces.items():
            mine = (names == face) & ~on_axis
            if not mine.any():
                continue
            points = tuple(values[mine] for values in coordinates)
            s, h = sign[mine], half[mine]
            if isinstance(condition, Dirichlet):
                wall = position[mine] if (self._azimuthal and axis == 0) else 1.0
                value = (
                    s
                    * (
                        wall * _evaluate_complex(condition.value, *points)
                        - weighted[mine]
                    )
                    / (h * radius(0.5 * (centre[mine] + position[mine])))
                )
                add(cell[mine], 0.5 * s * h, value, length[mine])
            elif self._azimuthal and axis == 0:
                # the natural condition: no axial field on the face
                add(cell[mine], s * h, np.zeros(h.shape), length[mine])
            else:
                gradient = _evaluate_complex(condition.gradient, *points)
                add(cell[mine], s * h, s * gradient, length[mine])

    # Derivatives -----------------------------------------------------------------#
    def face_gradients(self, u: np.ndarray, axis: int) -> dict[str, np.ndarray]:
        """Derivative estimates of ``u`` along ``axis`` from the faces normal to it.

        Every face, wall and body surface gives the difference of its two values
        over their distance: ``du/dx_axis`` for a scalar; for an azimuthal
        component across radial faces ``(1/r) d(r u)/dr`` (the axial field of
        ``u``), across axial faces ``du/dz``. Arrays over the estimates, one per
        cell each touches: ``cell``, that cell; ``offset``, the signed distance
        from its centre along ``axis`` to where the estimate is located (half
        way between the two values, on the face at a coarse–fine face of the
        conservative variant); ``value``; ``length``, the face's extent along
        the other axis (in finest-lattice cells), for averaging. Body cells get
        none. ``u`` is a solution on all leaf cells (with the bodies' values).
        """
        u = np.asarray(u)
        cells = self.cells
        parts: list[tuple[np.ndarray, ...]] = []
        dtype = complex if np.iscomplexobj(u) else float

        def add(cell, offset, value, length):
            parts.append(
                (
                    np.asarray(cell, dtype=np.int64),
                    np.asarray(offset, dtype=float),
                    np.asarray(value, dtype=dtype),
                    np.asarray(length, dtype=float),
                )
            )

        def wu(index: np.ndarray) -> np.ndarray:
            return self._weight(axis, index) * u[index]

        def radius(points: np.ndarray) -> np.ndarray:
            """The radius dividing a radial difference of an azimuthal component."""
            if self._azimuthal and axis == 0:
                return points
            return np.ones(points.shape)

        faces = cells.faces(axis)
        low, high = faces["low"], faces["high"]
        start, count = faces["start"], faces["count"]
        size = _extent(count)
        distance = 0.5 * (cells.sizes[low, axis] + cells.sizes[high, axis])
        regular = ~self.solid[low] & ~self.solid[high]
        level_low, level_high = cells.level[low], cells.level[high]
        same = regular & (level_low == level_high)
        mixed = regular & (level_low != level_high)
        # faces between two cells of one size
        if same.any():
            lo, hi, d = low[same], high[same], distance[same]
            middle = 0.5 * (cells.centers[lo, axis] + cells.centers[hi, axis])
            value = (wu(hi) - wu(lo)) / (d * radius(middle))
            add(lo, 0.5 * d, value, size[same])
            add(hi, -0.5 * d, value, size[same])
        # coarse–fine faces: the operator's interpolation of the coarse values
        if mixed.any():
            lo, hi, d = low[mixed], high[mixed], distance[mixed]
            low_fine = level_low[mixed] > level_high[mixed]
            fine = np.where(low_fine, lo, hi)
            coarse = np.where(low_fine, hi, lo)
            sign = np.where(low_fine, 1.0, -1.0)  # +1: the coarse cell is above
            if self.coarse_fine == "conservative":
                columns, coefficients = self._ghost(
                    axis, fine, coarse, low_fine, start[mixed], count[mixed]
                )
                h_fine = cells.sizes[fine, axis]
                face = cells.centers[fine, axis] + sign * 0.5 * h_fine
                value = (
                    sign
                    * np.sum(coefficients * u[columns], axis=1)
                    / (h_fine * radius(face))
                )
                add(fine, sign * 0.5 * h_fine, value, size[mixed])
                add(coarse, -sign * 0.5 * cells.sizes[coarse, axis], value, size[mixed])
            else:
                coarse_cells, coarse_weights = self._interpolation(
                    axis, coarse, start[mixed], count[mixed]
                )
                w = self._weight(axis, coarse_cells.reshape(-1)).reshape(
                    coarse_cells.shape
                )
                interpolated = np.sum(coarse_weights * w * u[coarse_cells], axis=1)
                middle = 0.5 * (cells.centers[fine, axis] + cells.centers[coarse, axis])
                value = sign * (interpolated - wu(fine)) / (d * radius(middle))
                add(fine, sign * 0.5 * d, value, size[mixed])
                add(coarse, -sign * 0.5 * d, value, size[mixed])
        # body surfaces
        cut = self.solid[low] ^ self.solid[high]
        if cut.any():
            lo, hi, d = low[cut], high[cut], distance[cut]
            free_low = ~self.solid[lo]
            outside = np.where(free_low, lo, hi)
            inside = np.where(free_low, hi, lo)
            normal = self._fractions(outside, inside) * d
            sign = np.where(free_low, 1.0, -1.0)  # +1: the surface is above
            centre = cells.centers[outside, axis]
            surface = centre + sign * normal
            wall = surface if (self._azimuthal and axis == 0) else np.ones(d.shape)
            value = (
                sign
                * (wall * u[inside] - wu(outside))
                / (normal * radius(0.5 * (centre + surface)))
            )
            add(outside, sign * 0.5 * normal, value, size[cut])
        self._boundary_estimates(u, axis, add, radius)
        if not parts:
            empty = np.zeros(0)
            return {
                "cell": empty.astype(np.int64),
                "offset": empty,
                "value": empty.astype(dtype),
                "length": empty,
            }
        return {
            key: np.concatenate([part[k] for part in parts])
            for k, key in enumerate(("cell", "offset", "value", "length"))
        }

    def _derivatives(self, u: np.ndarray) -> np.ndarray:
        """``(n, ndim)``: the estimates of `face_gradients` interpolated to the centres."""
        u = np.asarray(u)
        n = self.cells.num_cells
        ndim = self.cells.hierarchy.ndim
        dtype = complex if np.iscomplexobj(u) else float
        result = np.zeros((n, ndim), dtype=dtype)
        for axis in range(ndim):
            est = self.face_gradients(u, axis)
            sides = []
            for side in (est["offset"] < 0.0, est["offset"] > 0.0):
                cell, w = est["cell"][side], est["length"][side]
                weight = np.bincount(cell, weights=w, minlength=n)
                offset = np.bincount(cell, weights=w * est["offset"][side], minlength=n)
                value = np.bincount(
                    cell, weights=w * np.real(est["value"][side]), minlength=n
                ).astype(dtype)
                if dtype is complex:
                    value = value + 1j * np.bincount(
                        cell, weights=w * np.imag(est["value"][side]), minlength=n
                    )
                with np.errstate(invalid="ignore", divide="ignore"):
                    sides.append((weight > 0, offset / weight, value / weight))
            (has_lo, o_lo, g_lo), (has_hi, o_hi, g_hi) = sides
            both = has_lo & has_hi
            column = np.zeros(n, dtype=dtype)
            column[both] = (g_lo[both] * o_hi[both] - g_hi[both] * o_lo[both]) / (
                o_hi[both] - o_lo[both]
            )
            column[has_lo & ~has_hi] = g_lo[has_lo & ~has_hi]
            column[has_hi & ~has_lo] = g_hi[has_hi & ~has_lo]
            result[:, axis] = column
        result[self.solid] = 0.0
        return result

    @method(
        equations={
            "face_difference": r"g_f = \frac{(wu)_+ - (wu)_-}{d_f} \quad \text{at the middle of the two values}",
            "centre": r"\partial_a u \approx \frac{g_- o_+ - g_+ o_-}{o_+ - o_-}, \qquad o_- < 0 < o_+",
        },
        order=2,
        assumptions=(
            r"$g_\pm$ the face-length weighted means of the estimates on each side of the cell along the axis, at mean offsets $o_\pm$; one side only gives that side's value",
            "the operator's own faces: coarse-fine interpolation (or the ghost), walls and surfaces of bodies; zero in bodies",
            r"exact for linear fields and for $A_\phi = B r / 2$; the order is in the maximum norm",
        ),
        problem=_gradient_problem,
    )
    def gradient(self, u: np.ndarray) -> np.ndarray:
        """The gradient of a scalar ``u`` on the leaf cells, ``(n, ndim)``; zero in bodies."""
        if hasattr(self, "_cut_cell"):
            return self._cut_cell.gradient(u)
        if self._azimuthal:
            raise ValueError("an azimuthal component has a curl, not a gradient")
        return self._derivatives(u)

    @method(
        equations={
            "scalar": r"\nabla\times(u\,\hat z) = (\partial_y u,\ -\partial_x u)",
            "azimuthal": r"\nabla\times(u\,\hat\phi) = \Big(-\partial_z u,\ \frac{1}{r}\partial_r(r u)\Big)",
        },
        assumptions=("2D only; the derivatives of `gradient`",),
        components=("patchwork.solvers.cell_operator.CellOperator.gradient",),
    )
    def curl(self, u: np.ndarray) -> np.ndarray:
        """The in-plane curl of the field ``u`` normal to the plane, ``(n, 2)``.

        ``curl(u z) = (d_y u, -d_x u)`` for a scalar in the Cartesian plane;
        ``curl(u phi) = (-d_z u, (1/r) d_r(r u))`` for an azimuthal component in
        r–z (the magnetic field of a vector potential). Zero in bodies. 2D only.
        """
        if self.cells.hierarchy.ndim != 2:
            raise ValueError("the in-plane curl needs a 2D hierarchy")
        if hasattr(self, "_cut_cell"):
            gradient = self._cut_cell.gradient(u)
            return np.stack([gradient[:, 1], -gradient[:, 0]], axis=1)
        derivatives = self._derivatives(u)
        if self._azimuthal:
            return np.stack([-derivatives[:, 1], derivatives[:, 0]], axis=1)
        if self.cells.hierarchy.cylindrical:
            raise ValueError("the curl of a scalar needs the Cartesian plane")
        return np.stack([derivatives[:, 1], -derivatives[:, 0]], axis=1)
