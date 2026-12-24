r"""Cell-centered composite linear solves on a static patch hierarchy.

`CellOperator` solves $-\nabla\cdot(a\nabla u) + c\,u = f$ for one
value per *leaf cell* (a cell of a patch that no finer patch covers), with a
variable diffusion coefficient ``a`` (real, positive) and reaction ``c`` (real or
complex), in the Cartesian plane or in the axisymmetric r–z plane of the
hierarchy (``AMRHierarchy(geometry=...)``). In r–z it also takes the
curl-curl of an azimuthal vector component, $\nabla\times(a\nabla\times
A_\phi\hat\phi) = -a(\nabla^2 - 1/r^2)A_\phi$ for constant ``a``, the operator of a
magnetoquasistatic field driven by azimuthal currents (``component="azimuthal"``).

Away from coarse–fine faces, and with ``coarse_fine="symmetric"`` everywhere,
the operator is assembled from an energy, so it is symmetric (complex symmetric,
not Hermitian, for a complex ``c``):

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

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg
import scope_profiler as sp
from methodcard import ConvergenceProblem, method

from patchwork._profiling import PROFILE_TAGS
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
from patchwork.spaces.mass import index_type

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import AMRHierarchy

COMPONENTS = ("scalar", "azimuthal")
#: The corrections a solve with a reused factorization may take before the
#: operator is factorized again (`CellOperator`, ``reuse_factorization``).
MAX_REUSE_ITERATIONS = 8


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


def _evaluate_complex(value: Any, *coordinates: np.ndarray) -> np.ndarray:
    """A face value at points (one array per axis), complex allowed."""
    result: Any = value(*coordinates) if callable(value) else value
    dtype = complex if np.iscomplexobj(result) else float
    return np.broadcast_to(np.asarray(result, dtype=dtype), coordinates[0].shape).copy()


def _solve(
    factorization: Any, right_hand_side: np.ndarray, complex_matrix: bool
) -> np.ndarray:
    """Solve with a real or complex LU for a real or complex right-hand side."""
    if not complex_matrix and np.iscomplexobj(right_hand_side):
        real = factorization.solve(np.ascontiguousarray(np.real(right_hand_side)))
        imag = factorization.solve(np.ascontiguousarray(np.imag(right_hand_side)))
        return real + 1j * imag
    return factorization.solve(right_hand_side)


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

    The operator is assembled and factorized once; `solve` then costs two
    triangular solves, and `set_reaction` refactorizes for a new ``c``
    without assembling the faces again. ``diffusion`` (``a``, real and positive)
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
    ``factorize=False`` the LU is computed on the first `solve`, not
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
        if not isinstance(condition, Neumann) or callable(condition.gradient):
            return 0.0
        if condition.gradient != 0.0 or (self._azimuthal and axis == 0):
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
        span = cells.span[coarse]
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
            valid[valid] &= (cells.span[found[valid]] == span[valid]) & np.all(
                cells.lattice[found[valid]] == spot[valid], axis=1
            )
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
        step = cells.span[fine]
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
        has_inner[has_inner] &= (cells.span[inner[has_inner]] == step[has_inner]) & (
            np.all(cells.lattice[inner[has_inner]] == spot[has_inner], axis=1)
        )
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
        """``compute()``, kept: the geometry of the operator, found at its first assembly."""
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
        self._wall_value.append(
            lambda bodies=bodies[fixed]: np.array(
                [getattr(body, "value", 0.0) for body in self._embedded], dtype=complex
            )[bodies]
        )
        floating = ~fixed
        if floating.any():
            self._float_cells.append(outside[floating])
            self._float_cross.append((strength * weight * wall_weight)[floating])
            self._float_self.append((strength * wall_weight**2)[floating])
            self._float_body.append(column[floating])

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
        faces, (area, position, _) = self._memo(
            ("faces", axis),
            lambda: (
                cells.faces(axis),
                cells.face_metric(
                    axis,
                    cells.faces(axis)["plane"],
                    cells.faces(axis)["start"],
                    cells.faces(axis)["count"],
                ),
            ),
        )
        low, high = faces["low"], faces["high"]
        distance = 0.5 * (cells.sizes[low, axis] + cells.sizes[high, axis])
        kappa = self._face_mean(self.diffusion[low], self.diffusion[high])
        middle = 0.5 * (cells.centers[low, axis] + cells.centers[high, axis])
        strength = kappa * self._conductance(axis, area, position, distance, middle)

        solid_low, solid_high = self.solid[low], self.solid[high]
        regular = ~solid_low & ~solid_high
        cut = solid_low ^ solid_high
        if cut.any():
            self._surfaces(axis, faces, cut, area, position, distance, diagonal)

        strength_all = strength
        low, high = low[regular], high[regular]
        strength = strength_all[regular]
        start, count = faces["start"][regular], faces["count"][regular]
        width = (
            6 if cells.hierarchy.ndim == 3 else 4
        )  # the fine cell, the coarse stencil
        index = np.zeros((low.size, width), dtype=np.int64)
        weight = np.zeros((low.size, width))
        span_low, span_high = cells.span[low], cells.span[high]
        index[:, 0] = high
        weight[:, 0] = self._weight(axis, high)
        same = span_low == span_high
        index[same, 1] = low[same]
        weight[same, 1] = -self._weight(axis, low[same])
        fine_coarse = ~same
        if fine_coarse.any() and self.coarse_fine == "conservative":
            low_fine = span_low < span_high
            self._conservative_fluxes(
                axis,
                np.where(low_fine, low, high)[fine_coarse],
                np.where(low_fine, high, low)[fine_coarse],
                low_fine[fine_coarse],
                start[fine_coarse],
                count[fine_coarse],
                (strength * distance[regular])[fine_coarse],
                position[regular][fine_coarse],
            )
            keep = same
            index, weight, strength = index[keep], weight[keep], strength[keep]
        elif fine_coarse.any():
            # the finer cell's value against the coarse one interpolated to the
            # middle of the face, along it
            low_fine = span_low < span_high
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
        boundary = cells.boundary(axis)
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
                self._wall_value.append(
                    lambda face=face, points=points: _evaluate_complex(
                        self._faces[face].value,  # type: ignore[union-attr]
                        *points,
                    )
                )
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
                self._flux.append(
                    lambda face=face, points=points, k=kappa[mine], a=area[mine]: (
                        k
                        * a
                        * _evaluate_complex(
                            self._faces[face].gradient,  # type: ignore[union-attr]
                            *points,
                        )
                    )
                )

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
        ``csr_indices`` and ``csr_indptr``; ``csc_diagonal`` is where the diagonal
        is in its CSC form. The pattern is summed one pair of stencil columns at a
        time and the entries are placed in it by a search, so the entries are never
        sorted all at once.
        """
        integer = index_type(n)
        chunks: list[tuple[np.ndarray, np.ndarray]] = []
        faces, weights = [], []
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
                    chunks.append((index[keep, p], index[keep, q]))
                    faces.append(
                        (first + np.flatnonzero(keep)).astype(index_type(total))
                    )
                    weights.append((weight[:, p] * weight[:, q])[keep])
        every = np.arange(n)
        chunks += [(r, c) for r, c, _ in unsymmetric] + [(every, every)]
        # every (row, column) once, sorted (the sums of ones cannot cancel)
        pattern = sparse.csr_matrix((n, n), dtype=np.float32)
        for rows, cols in chunks:
            pattern = sparse.csr_matrix(
                pattern
                + sparse.csr_matrix(
                    (
                        np.ones(rows.size, dtype=np.float32),
                        (rows.astype(integer), cols.astype(integer)),
                    ),
                    shape=(n, n),
                )
            )
        pattern.sort_indices()
        keys = np.repeat(np.arange(n, dtype=np.int64) * n, np.diff(pattern.indptr))
        keys += pattern.indices
        position = np.concatenate(
            [
                np.searchsorted(keys, rows.astype(np.int64) * n + cols).astype(
                    index_type(keys.size)
                )
                for rows, cols in chunks
            ]
        )
        del keys
        # the diagonal of the CSC form (`tocsc` of the CSR one, rows sorted)
        csc = pattern.tocsc()
        columns = np.repeat(np.arange(n, dtype=csc.indices.dtype), np.diff(csc.indptr))
        diagonal = np.flatnonzero(csc.indices == columns).astype(index_type(csc.nnz))
        del csc, columns
        return {
            "entry_face": np.concatenate(faces) if faces else np.zeros(0, int),
            "entry_weight": np.concatenate(weights) if weights else np.zeros(0),
            "csr": position,
            "csr_size": int(pattern.nnz),
            "csr_indices": pattern.indices,
            "csr_indptr": pattern.indptr,
            "csc_diagonal": diagonal,
            # no bodies: the free block is the whole matrix
            "whole": not self.solid.any(),
        }

    def _assemble(self) -> None:
        """The face energy (real, symmetric) and the boundary couplings."""
        cells = self.cells
        n = cells.num_cells
        stencil_cells: list[np.ndarray] = []
        stencil_weights: list[np.ndarray] = []
        strengths: list[np.ndarray] = []
        diagonal = np.zeros(n)
        # boundary couplings: diagonal terms and the right-hand side they lift,
        # per prescribed value (filled by _update_values)
        self._wall_cells: list[np.ndarray] = []
        self._wall_strength: list[np.ndarray] = []
        self._wall_weight: list[np.ndarray] = []
        self._wall_value: list[Callable[[], np.ndarray]] = []
        self._flux_cells: list[np.ndarray] = []
        self._flux: list[Callable[[], np.ndarray]] = []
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
        self.free = np.nonzero(~self.solid)[0]
        strength = np.concatenate(strengths) if strengths else np.zeros(0)
        unsymmetric = [vals for _, _, vals in self._unsymmetric]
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
        if pattern["whole"]:
            # no bodies: the free block is the whole matrix, kept as CSC for the LU
            self._stiffness_free = self._stiffness.tocsc()
        else:
            self._stiffness_free = self._stiffness[self.free][:, self.free].tocsc()
        self._volumes_free = cells.volumes[self.free]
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
        rtol: float = 1.0e-12,
        cut_cells: Any = None,
        cut_boundary: Any = None,
        redistribution: str = "merge",
        order: int = 6,
        samples: int = 8,
        backend: str = "lu",
        maxiter: int = 200,
    ) -> None:
        """Assemble and factorize the operator.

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
        if cut_cells is not None:
            if embedded:
                raise ValueError("give cut_cells or embedded bodies, not both")
            if component != "scalar":
                raise ValueError("cut cells take only component='scalar'")
            if hierarchy.mapped or hierarchy.cylindrical:
                raise ValueError(
                    "cut-cell operators need a Cartesian hierarchy; mapped and "
                    "cylindrical hierarchies are refused"
                )
            from patchwork.solvers.cut_cell_operator import CutCellOperator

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
                backend=backend,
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
            return
        if (
            cut_boundary is not None
            or redistribution != "merge"
            or order != 6
            or samples != 8
            or backend != "lu"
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
        self.cells = CompositeCells(hierarchy) if cells is None else cells
        self.component = component
        self._azimuthal = component == "azimuthal"
        self._mean = mean
        self._min_fraction = float(min_fraction)
        self._factorize = bool(factorize)
        self.reuse_factorization = bool(reuse_factorization)
        self.rtol = float(rtol)
        self._pattern: dict[str, Any] | None = None
        self._stiffness: sparse.csr_matrix | None = None
        self._geometry: dict[tuple, Any] = {}
        self._preconditioner: Any = None
        #: How the last `solve` went: ``"direct"``, or the corrections it took
        #: with the previous factorization (``reuse_factorization``).
        self.last_solve: str | int = "direct"
        self._embedded: tuple[Body, ...] = tuple(embedded)
        self._faces = self._face_conditions(hierarchy, faces)
        self.diffusion = self.cells.evaluate(diffusion)
        if np.any(self.diffusion < 0.0):
            raise ValueError("the diffusion coefficient must not be negative")
        self._classify_bodies()
        self._assemble()
        self.set_reaction(reaction)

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
            np.add.at(constant, cell, strength * weight * value())
        for cell, flux in zip(self._flux_cells, self._flux, strict=True):
            np.add.at(constant, cell, flux())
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

    def set_conditions(
        self,
        faces: Mapping[str, Dirichlet | Neumann] | None = None,
        body_values: Sequence[complex] | None = None,
        *,
        boundary: Any = None,
    ) -> None:
        """Change prescribed values without assembling or factorizing again.

        ``faces`` replaces the values of the listed faces; each must keep its
        kind. ``body_values`` are the new values of the embedded bodies: the
        value of a fixed one, the ``source`` of a floating one. For a cut-cell
        operator ``boundary`` replaces the embedded boundary condition.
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
        for face, condition in (faces or {}).items():
            if face not in self._faces:
                raise ValueError(f"{face} takes no condition")
            if type(condition) is not type(self._faces[face]):
                raise ValueError(f"{face} cannot change its kind of condition")
            self._faces[face] = condition
        if body_values is not None:
            if len(body_values) != len(self._embedded):
                raise ValueError("one value per embedded body is needed")
            self._embedded = tuple(
                (
                    EmbeddedFloating(body.inside, value, body.fraction)
                    if isinstance(body, EmbeddedFloating)
                    else EmbeddedDirichlet(body.inside, value, body.fraction)  # type: ignore[arg-type]
                )
                for body, value in zip(self._embedded, body_values, strict=True)
            )
        self._update_values()

    @property
    def _num_unknowns(self) -> int:
        return int(self.free.size + len(self._floating))

    def _check_anchored(self, c: np.ndarray) -> None:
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
            empty = np.asarray(abs(self.matrix).sum(axis=1)).ravel() == 0.0
            if empty.any():
                raise ValueError(
                    f"the operator is singular: {int(empty.sum())} unknowns have "
                    "neither diffusion nor reaction"
                )

    def _factorize_matrix(self) -> None:
        self._check_anchored(self.reaction)
        if self._num_unknowns:
            self._factorization = scipy.sparse.linalg.splu(
                self.matrix, permc_spec="MMD_AT_PLUS_A"
            )

    def _new_matrix(self) -> None:
        """The matrix changed: factorize it, or keep the old factorization to precondition."""
        previous = getattr(self, "_factorization", None) or self._preconditioner
        reuse = (
            self.reuse_factorization
            and previous is not None
            and not np.iscomplexobj(self.matrix)
        )
        self._preconditioner = previous if reuse else None
        self._factorization = None
        # the old factors go before the new ones are computed: never two at once
        del previous
        if self._factorize and not reuse:
            self._factorize_matrix()

    @sp.profile("patchwork.cell_operator_factorize", tags=PROFILE_TAGS)
    def set_reaction(self, reaction: CellValue) -> None:
        """Use a new reaction coefficient ``c``: refactorize, without assembling.

        A complex ``c`` makes the operator complex symmetric.
        """
        if hasattr(self, "_cut_cell"):
            self._cut_cell.set_reaction(reaction)
            self._sync_cut()
            return
        c = self.cells.evaluate(reaction, dtype=complex)
        if np.all(np.imag(c) == 0.0):
            c = np.real(c)
        self.reaction = c
        pattern = self._pattern
        if pattern is not None and pattern["whole"]:
            # no bodies: add the reaction on the diagonal of the kept pattern
            stiffness = self._stiffness_free
            data = stiffness.data.astype(np.result_type(stiffness.data, c))
            data[pattern["csc_diagonal"]] += c * self._volumes_free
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
        values = self.cells.evaluate(diffusion)
        if np.any(values < 0.0):
            raise ValueError("the diffusion coefficient must not be negative")
        self.diffusion = values
        self._assemble()
        self.set_reaction(self.reaction)

    # Solving --------------------------------------------------------------------#
    @property
    def constant(self) -> np.ndarray:
        """The share of the right-hand side of the unknowns that prescribed values give."""
        if hasattr(self, "_cut_cell"):
            return self._cut_cell.constant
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
        """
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
        cells = self.cells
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
        if self._factorization is None and self._preconditioner is not None:
            unknowns = self._preconditioned(right_hand_side)
        if unknowns is None and self._factorization is None and self._num_unknowns:
            self._factorize_matrix()
        if unknowns is None and self._factorization is not None:
            unknowns = _solve(
                self._factorization, right_hand_side, np.iscomplexobj(self.matrix)
            )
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
        span_low, span_high = cells.span[low], cells.span[high]
        same = regular & (span_low == span_high)
        mixed = regular & (span_low != span_high)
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
            low_fine = span_low[mixed] < span_high[mixed]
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
