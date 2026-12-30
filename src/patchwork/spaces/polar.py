r"""Polar splines: a de Rham sequence of B-splines on a disc-like domain with an axis.

Tensor-product splines in $(s, \theta)$ are not smooth at $s = 0$, where all angles are one
point. `PolarSplines` keeps those combinations that are: the coefficients of the two
innermost rings follow from three numbers, a value and a gradient, and the others
are free. Potentials are then $C^1$ at the axis with respect to the physical
coordinates, and electric fields continuous there.

The particles use the ordinary spline kernels: a deposit scatters onto the full tensor
grid and sums the two inner rings into the three central coefficients
(`PolarSplines.restrict`), a gather writes the rings from them (`PolarSplines.extend`)
and interpolates.

The construction is the first-order one ($\mathfrak r = 1$) of R. Remmerswaal's
arXiv:2611.09292, written anew from the paper.
"""

from __future__ import annotations

from operator import index
from typing import Any

import cunumpy as xp
import numpy as np
from maybempi import MPI
from methodcard import method
from scipy import sparse

from patchwork.fields._types import BlockGrid
from patchwork.fields.splines import splines
from patchwork.kernels.push_polar_covectors import kernel as push_polar_covectors
from patchwork.kernels.spline_cell import clamped_cell, spline_cell
from patchwork.kernels.spline_edges import along
from patchwork.maps.mapping import Extruded, Torus
from patchwork.maps.polar_map import TURN, PolarSplineMap, polar_disc, real_values

__all__ = ["PolarSplines"]

#: Markers closer to the axis than this many cells are gathered at this distance: the
#: gradient's angular part is of order $s$ and divided by $s$, which 0 does not allow.
NEAREST = 1e-15

#: Physical points this many roundings of their coordinates outside the wall are on it.
WALL = 16.0


@method(
    equations={
        "tensor": r"\phi_h = \sum_{ij} \phi_{ij}\, B_i(s)\, N_j(\theta), \qquad i = 0, \dots, n - 1, \quad n = n_s + p",
        "centre": r"\phi_{0j} = \tfrac13 \sum_{l=0}^{2} c_l, \qquad \phi_{1j} = \sum_{l=0}^{2} \frac{1 + \cos(\theta_j - \alpha_l)}{3}\, c_l, \qquad \alpha_l = \frac{2\pi l}{3}",
        "deposit": r"\rho = E_0^\top \rho^{\otimes}, \qquad \rho^{\otimes}_{ij} = \sum_m q_m B_i(s_m) N_j(\theta_m), \qquad \sum \rho = \sum_m q_m",
        "field": r"\mathbf E(\mathbf x_m) = DF^{-\top} \sum_{a} W^1_a(s_m, \theta_m)\, (E_1 e)_a",
        "dimensions": r"\dim V_0 = 3 + (n-2) m, \quad \dim V_1 = 2 + 2 (n-2) m, \quad \dim V_2 = (n-2) m",
    },
    assumptions=(
        "one block: uniform cells in $s$ (clamped knots) and in the angles (periodic), degree 2 or 3",
        "first-order regularity: 0-forms $C^1$ and 1-forms continuous at the axis; 2-forms bounded there, without a limit",
        "smooth with respect to the coordinates of `PolarSplineMap`, whose circle is a curve of the same splines",
        "a marker within $10^{-15}$ cells of the axis is gathered at that distance",
        "every rank holds all coefficients; a deposit is summed over the ranks",
    ),
    references=(
        "[Remmerswaal, High-order FEEC discretization on 2D and 3D domains with a disk-like coordinate singularity, arXiv:2611.09292 (2026)](https://arxiv.org/abs/2611.09292)",
        "[Toshniwal and Hughes, Comput. Methods Appl. Mech. Eng. 376, 113576 (2021)](https://doi.org/10.1016/j.cma.2020.113576)",
        "[Holderied and Possanner, J. Comput. Phys. 464, 111329 (2022)](https://doi.org/10.1016/j.jcp.2022.111329)",
    ),
)
class PolarSplines:
    r"""Splines on a disc, a shaped cross-section, a straight column or a torus.

    ``num_cells`` is the number of cells $(n_s, m)$ from the axis to the wall and around
    it, and for a column or a torus those of the periodic third axis. The shape is that of
    `PolarSplineMap`: ``minor_radius``, ``elongation``, ``triangularity``,
    ``major_radius``; with ``toroidal`` the third axis is the toroidal angle, otherwise a
    length ``length`` (1 by default).

    The forms are numbered in the plane as the central functions first, then ring by ring;
    a third axis runs fastest. ``shape`` is that of the full tensor coefficients
    $(n, m[, k])$, ``num_dofs[k]`` the number of coefficients of the k-forms.

    Markers are given in physical coordinates, one array per axis, or with
    ``logical=True`` as $(s, \theta[, z])$; as NumPy or CuPy arrays, on which the
    kernels then run. One outside the wall or not finite deposits and gathers nothing; a
    physical point beyond the wall by no more than the rounding of its coordinates is on it.
    What is gathered has the precision of logical markers, and float64 for physical ones.

    With a communicator every rank passes its own markers to `deposit` and gets
    the coefficients of all of them.
    """

    def __init__(
        self,
        num_cells: tuple[int, ...],
        degree: int = 3,
        *,
        minor_radius: float = 1.0,
        elongation: float = 1.0,
        triangularity: float = 0.0,
        major_radius: float = 0.0,
        toroidal: bool = False,
        length: float | None = None,
        comm: Any = None,
    ) -> None:
        """The splines of degree ``degree`` on ``num_cells`` cells of the given shape."""
        cells = tuple(index(n) for n in num_cells)
        if len(cells) not in (2, 3) or min(cells) < 1:
            raise ValueError(
                f"polar splines take (radial, angular[, axial]) cells, got {num_cells}"
            )
        if toroidal and len(cells) != 3:
            raise ValueError("a torus has 3 axes")
        if length is not None and (len(cells) == 2 or toroidal):
            raise ValueError("only a straight column has a length")
        if length is not None and not 0.0 < length < np.inf:
            raise ValueError(f"the length must be positive, got {length}")
        self.ndim = len(cells)
        self.num_cells = cells
        self.degree = int(degree)
        self.comm = MPI.COMM_SELF if comm is None else comm
        cross_section = PolarSplineMap(
            cells[1],
            degree,
            minor_radius=minor_radius,
            elongation=elongation,
            triangularity=triangularity,
            major_radius=major_radius,
        )
        self.map = cross_section
        if self.ndim == 3:
            if not toroidal:
                self.map = Extruded(cross_section)
            else:
                wall = np.linspace(
                    0.0, TURN, 64 * cross_section.num_angle, endpoint=False
                )
                radius = cross_section.physical((np.ones_like(wall), wall))[0]
                if not float(np.min(radius)) > 0.0:
                    raise ValueError("the cross-section must not reach the axis R = 0")
                self.map = Torus(cross_section)
        #: The disc of the spline circle under the shaping and composition of the map.
        self.disc = polar_disc(self.map)
        self.minor_radius = float(minor_radius)
        self.elongation = float(elongation)
        self.triangularity = float(triangularity)
        self.major_radius = float(major_radius)
        self.toroidal = bool(toroidal)
        self.length = TURN if toroidal else float(length or 1.0)
        self.cell_size = (1.0 / cells[0], TURN / cells[1], self.length / cells[-1])
        self.cell_size = self.cell_size[: self.ndim]
        self.shape = (cells[0] + self.degree, *cells[1:])
        self.grid = BlockGrid.from_geometry(
            (0.0,) * self.ndim,
            self.cell_size,
            (cells[0] + 1, *cells[1:]),
            periodic=(False, True, True)[: self.ndim],
            clamped=(True, False, False)[: self.ndim],
        )
        self._splines = splines(self.degree, clamped=True)
        rings, around = self.shape[0], self.shape[1]
        axial = cells[2] if self.ndim == 3 else 1
        plane = (
            3 + (rings - 2) * around,
            2 + 2 * (rings - 2) * around,
            (rings - 2) * around,
        )
        #: The number of k-forms, by k.
        self.num_dofs: tuple[int, ...] = plane
        if self.ndim == 3:
            self.num_dofs = (
                plane[0] * axial,
                (plane[1] + plane[0]) * axial,
                (plane[2] + plane[1]) * axial,
                plane[2] * axial,
            )
        angles = self.cell_size[1] * np.arange(around)
        corners = TURN * np.arange(3) / 3.0
        #: The coefficients of ring 1 for each central function, ``(3, num_angle)``.
        self._ring = (1.0 + np.cos(angles - corners[:, None])) / 3.0
        # the 1-forms grad X and grad Y: their radial edges of ring 0 and angular of ring 1
        self._spokes = np.stack([np.cos(angles), np.sin(angles)])
        self._arcs = np.roll(self._spokes, -1, axis=1) - self._spokes
        # the central potentials' gradient in terms of grad X and grad Y
        self._slopes = np.stack([np.cos(corners), np.sin(corners)]) / 3.0

    # The extraction, as array operations ---------------------------------------#
    def _in_rings(self, values: Any, form: int) -> tuple[Any, Any]:
        """The central coefficients ``(c, axial)`` and the rest of a plane's forms."""
        axial = self.shape[2] if self.ndim == 3 else 1
        values = values.reshape(-1, axial)
        centre = (3, 2)[form]
        return values[:centre], values[centre:]

    def _checked(self, values: Any, form: int) -> Any:
        """``values`` as float coefficients of the k-forms, refusing another number."""
        module = xp.get_array_module(values)
        values = real_values(module, values)
        if values.shape != (self.num_dofs[form],):
            raise ValueError(
                f"the {form}-forms have {self.num_dofs[form]} coefficients, got an array "
                f"of shape {values.shape}"
            )
        return values

    def _tensor(self, values: Any) -> Any:
        """The tensor coefficients ``(n, m, axial)`` of a plane's potentials."""
        module = xp.get_array_module(values)
        centre, free = self._in_rings(values, 0)
        rings, around = self.shape[:2]
        out = module.empty((rings, around, centre.shape[1]))
        out[0] = centre.sum(axis=0) / 3.0
        out[1] = module.asarray(self._ring).T @ centre
        out[2:] = free.reshape(rings - 2, around, -1)
        return out

    def extend(self, potential: Any) -> Any:
        r"""The tensor coefficients $E_0\phi$ of a potential, of shape ``shape``."""
        return self._tensor(self._checked(potential, 0)).reshape(self.shape)

    def restrict(self, tensor: Any) -> Any:
        r"""$E_0^\top$ of an array of shape ``shape``: a tensor deposit on the polar splines."""
        module = xp.get_array_module(tensor)
        tensor = real_values(module, tensor)
        if tensor.shape != self.shape:
            raise ValueError(
                f"the tensor grid has the shape {self.shape}, got {tensor.shape}"
            )
        rows = tensor.reshape(*self.shape[:2], -1)
        centre = module.asarray(self._ring) @ rows[1] + rows[0].sum(axis=0) / 3.0
        return module.concatenate([centre.ravel(), rows[2:].ravel()])

    def extend_edges(self, edges: Any) -> Any:
        r"""The tensor edge values $E_1 e$, ``shape + (ndim,)``, as the edge kernels take them.

        The last ring of the first component is not an edge and stays 0.
        """
        edges = self._checked(edges, 1)
        module = xp.get_array_module(edges)
        rings, around = self.shape[:2]
        axial = self.shape[2] if self.ndim == 3 else 1
        split = (2 + 2 * (rings - 2) * around) * axial
        centre, free = self._in_rings(edges[:split], 1)
        radial, angular = free.reshape(2, rings - 2, around, axial)
        out = module.zeros((rings, around, axial, self.ndim))
        out[0, ..., 0] = module.asarray(self._spokes).T @ centre
        out[1 : rings - 1, ..., 0] = radial
        out[1, ..., 1] = module.asarray(self._arcs).T @ centre
        out[2:, ..., 1] = angular
        if self.ndim == 3:
            out[..., 2] = self._tensor(edges[split:])
        return out.reshape(*self.shape, self.ndim)

    def gradient_values(self, potential: Any) -> Any:
        r"""The 1-form coefficients $G\phi$ of the gradient of a potential."""
        potential = self._checked(potential, 0)
        module = xp.get_array_module(potential)
        centre, free = self._in_rings(potential, 0)
        rings, around = self.shape[:2]
        free = free.reshape(rings - 2, around, -1)
        # the innermost free edges start at ring 1, which the centre gives
        ring = (module.asarray(self._ring).T @ centre)[None]
        radial = module.diff(module.concatenate([ring, free]), axis=0)
        angular = module.roll(free, -1, axis=1) - free
        parts = [module.asarray(self._slopes) @ centre, radial, angular]
        if self.ndim == 3:
            values = potential.reshape(-1, self.shape[2])
            parts.append(module.roll(values, -1, axis=1) - values)
        return module.concatenate([part.ravel() for part in parts])

    # The sequence as matrices ----------------------------------------------------#
    def _along_axis(self, plane: Any, axial: Any = None) -> Any:
        """A plane's operator on every axial function, or times an axial operator."""
        if self.ndim == 2:
            return plane.tocsr()
        axial = sparse.identity(self.shape[2]) if axial is None else axial
        return sparse.kron(plane, axial, format="csr")

    def _plane_extraction(self, form: int) -> Any:
        """The polar forms of the plane as combinations of the tensor ones."""
        rings, around = self.shape[:2]
        free: Any = sparse.identity((rings - 2) * around, format="csr")
        if form == 0:
            inner = np.vstack([np.full((around, 3), 1.0 / 3.0), self._ring.T])
            return sparse.block_diag([inner, free], format="csr")
        if form == 1:
            # radial edges 0 .. n - 2, then angular edges of the rings 0 .. n - 1; bmat
            # needs the size of the ring without a function
            silent = sparse.csr_matrix((around, free.shape[1]))
            return sparse.bmat(
                [
                    [self._spokes.T, None, None],
                    [None, free, None],
                    [None, None, silent],
                    [self._arcs.T, None, None],
                    [None, None, free],
                ],
                format="csr",
            )
        # the cells of ring 0 have no 2-form
        return sparse.vstack(
            [sparse.csr_matrix((around, free.shape[1])), free], format="csr"
        )

    def extraction(self, form: int) -> Any:
        r"""The matrix $E_k$ from the polar k-forms to the tensor-product ones.

        The tensor forms are numbered component by component, each in C order: the edges
        along $s$ (one ring fewer), along $\theta$ and along the third axis; the faces
        normal to $s$, to $\theta$ and to the third axis.
        """
        if form not in range(self.ndim + 1):
            raise ValueError(f"the forms are 0 to {self.ndim}, got {form}")
        if self.ndim == 2:
            return self._plane_extraction(form)
        if form == 0:
            return self._along_axis(self._plane_extraction(0))
        if form == 3:
            return self._along_axis(self._plane_extraction(2))
        if form == 1:
            return sparse.block_diag(
                [self._along_axis(self._plane_extraction(k)) for k in (1, 0)],
                format="csr",
            )
        # a face normal to s is an angular edge times an axial one, a face normal to the
        # angle a radial edge times one with the opposite sign: the plane's edges (e_s,
        # e_a) times dz give (e_a, -e_s). The unknowns are the plane's cells, then its edges.
        rings, around = self.shape[:2]
        edges = self._along_axis(self._plane_extraction(1))
        radial = (rings - 1) * around * self.shape[2]
        cells = self._along_axis(self._plane_extraction(2))
        return sparse.bmat(
            [[None, edges[radial:]], [None, -edges[:radial]], [cells, None]],
            format="csr",
        )

    def _plane_gradient(self) -> Any:
        rings, around = self.shape[:2]
        free = (rings - 2) * around
        shift = sparse.csr_matrix(np.roll(np.eye(around), 1, axis=1))
        turn = sparse.kron(sparse.identity(rings - 2), shift - sparse.identity(around))
        inner = sparse.vstack(
            [
                sparse.csr_matrix(-self._ring.T),
                sparse.csr_matrix((free - around, 3)),
            ]
        )
        radial = sparse.identity(free) - sparse.diags(
            [np.ones(free - around)],
            [-around],  # pyright: ignore[reportArgumentType]
            shape=(free, free),
        )
        return sparse.bmat(
            [[sparse.csr_matrix(self._slopes), None], [inner, radial], [None, turn]],
            format="csr",
        )

    def _plane_curl(self) -> Any:
        rings, around = self.shape[:2]
        free = (rings - 2) * around
        shift = sparse.csr_matrix(np.roll(np.eye(around), 1, axis=1))
        turn = sparse.kron(sparse.identity(rings - 2), shift - sparse.identity(around))
        inner = sparse.vstack(
            [
                sparse.csr_matrix(-self._arcs.T),
                sparse.csr_matrix((free - around, 2)),
            ]
        )
        angular = sparse.identity(free) - sparse.diags(
            [np.ones(free - around)],
            [-around],  # pyright: ignore[reportArgumentType]
            shape=(free, free),
        )
        return sparse.hstack([inner, -turn, angular], format="csr")

    def _axial_difference(self) -> Any:
        shift = np.roll(np.eye(self.shape[2]), 1, axis=1)
        return sparse.csr_matrix(shift - np.eye(self.shape[2]))

    def gradient(self) -> Any:
        """The incidence matrix $G$ from the potentials to the 1-forms, exact."""
        plane = self._along_axis(self._plane_gradient())
        if self.ndim == 2:
            return plane
        size = self.num_dofs[0] // self.shape[2]
        return sparse.vstack(
            [plane, self._along_axis(sparse.identity(size), self._axial_difference())],
            format="csr",
        )

    def curl(self) -> Any:
        """The incidence matrix $C$ from the 1-forms to the 2-forms; $C G = 0$ exactly."""
        plane = self._along_axis(self._plane_curl())
        if self.ndim == 2:
            return plane
        size = self._plane_curl().shape[1]
        axial = self._along_axis(sparse.identity(size), self._axial_difference())
        return sparse.bmat(
            [[plane, None], [-axial, self._along_axis(self._plane_gradient())]],
            format="csr",
        )

    def divergence(self) -> Any:
        """The incidence matrix $D$ from the 2-forms to the 3-forms, in 3D; $D C = 0$."""
        if self.ndim == 2:
            raise ValueError("the divergence of the 2-forms needs a third axis")
        size = self._plane_curl().shape[0]
        axial = self._along_axis(sparse.identity(size), self._axial_difference())
        return sparse.hstack(
            [axial, self._along_axis(self._plane_curl())], format="csr"
        )

    def _check_axes(self, points: tuple[Any, ...]) -> None:
        if len(points) != self.ndim:
            raise ValueError(
                f"points have {self.ndim} coordinates here, got {len(points)}"
            )

    # Points ---------------------------------------------------------------------#
    def logical_points(self, *points: Any) -> tuple[Any, ...]:
        r"""$(s, \theta[, z])$ of physical points; $s > 1$ outside the wall."""
        self._check_axes(points)
        return self.map.inverse(points)

    def physical_points(self, *points: Any) -> tuple[Any, ...]:
        r"""The physical points of the logical ones $(s, \theta[, z])$."""
        self._check_axes(points)
        return self.map.physical(points)

    def _positions(
        self, points: tuple[Any, ...], logical: bool, nearest: float = 0.0
    ) -> tuple[Any, Any]:
        """The logical positions as one ``(ndim, N)`` array, and which are inside.

        Those outside or not finite are moved to a valid place, so that no kernel reads
        past its arrays; ``None`` when all are inside.
        """
        self._check_axes(points)
        module = xp.get_array_module(*points)
        points = tuple(module.atleast_1d(module.asarray(p)) for p in points)
        if len({p.shape for p in points}) != 1 or points[0].ndim != 1:
            raise ValueError(
                "the coordinates of the markers must be 1D and of one length"
            )
        if any(p.dtype.kind == "c" for p in points):
            raise TypeError("the coordinates of the markers must be real")
        if not logical:
            # the coordinates are rounded, by more the farther the domain is from 0: a
            # point of the wall stays on it
            rounding = max(
                float(np.finfo(p.dtype).eps) if p.dtype.kind == "f" else 0.0
                for p in points
            )
            rounding = max(rounding, float(np.finfo(float).eps))
            offset = abs(self.major_radius) / self.minor_radius
            near = 1.0 + WALL * rounding * (1.0 + offset)
            s, *others = self.map.inverse(points)
            points = (module.where((s > 1.0) & (s < near), 1.0, s), *others)
        dtype = np.dtype(module.result_type(*points))
        if dtype not in (np.float32, np.float64):
            dtype = np.dtype(np.float64)
        positions = module.stack([p.astype(dtype) for p in points])
        if positions.shape[1] == 0:
            return positions, None
        s = positions[0]
        inside = (s >= 0.0) & (s <= 1.0)
        for angle in positions[1:]:
            inside &= module.isfinite(angle)
        if bool(inside.all()):
            inside = None
        else:
            positions[:, ~inside] = 0.0
        if nearest:
            positions[0] = module.maximum(positions[0], dtype.type(nearest))
        return positions, inside

    # Markers --------------------------------------------------------------------#
    def deposit(self, *points: Any, charges: Any, logical: bool = False) -> Any:
        """The charge of each potential's function: the right-hand side of Poisson's equation.

        ``charges`` is one number per marker or one for all. The result sums to the
        charge of the markers inside, on all ranks. It is where the markers are.
        """
        positions, inside = self._positions(points, logical)
        module = xp.get_array_module(positions)
        count = positions.shape[1]
        charges = real_values(module, charges).astype(positions.dtype)
        if charges.shape not in ((), (count,)):
            raise ValueError(
                f"{count} markers need one charge or {count}, got {charges.shape}"
            )
        charges = module.broadcast_to(charges, (count,))
        if inside is not None:
            charges = module.where(inside, charges, module.zeros_like(charges))
        tensor = module.zeros((*self.shape, 1))
        self._splines.nodes.scatter_block(
            positions, module.ascontiguousarray(charges), tensor, self.grid
        )
        load = self.restrict(tensor[..., 0])
        if self.comm.Get_size() == 1:
            return load
        total = np.empty(self.num_dofs[0])
        self.comm.Allreduce(np.ascontiguousarray(xp.to_numpy(load)), total, op=MPI.SUM)
        return module.asarray(total)

    def evaluate(self, potential: Any, *points: Any, logical: bool = False) -> Any:
        """The potential at the markers, 0 outside the wall: the transpose of `deposit`."""
        positions, inside = self._positions(points, logical)
        module = xp.get_array_module(positions)
        tensor = self.extend(module.asarray(potential))
        result = module.zeros((1, positions.shape[1]), dtype=positions.dtype)
        self._splines.nodes.gather_block(
            positions, tensor[..., None], result, self.grid
        )
        return result[0] if inside is None else result[0] * inside

    def gather(self, edges: Any, *points: Any, logical: bool = False) -> Any:
        r"""The physical vector field of the 1-form ``edges`` at the markers, ``(ndim, N)``.

        In 2D the components are $(R, Z)$, on the straight column $(R, Z, z)$ and on
        the torus the Cartesian $(x, y, z)$. Outside the wall it is 0.
        """
        positions, inside = self._positions(
            points, logical, nearest=NEAREST * self.cell_size[0]
        )
        module = xp.get_array_module(positions)
        tensor = self.extend_edges(module.asarray(edges))
        result = module.zeros(positions.shape, dtype=positions.dtype)
        if positions.shape[1] == 0:
            return result
        self._splines.require_edges().gather_block(positions, tensor, result, self.grid)
        push_polar_covectors(
            positions,
            result,
            result,
            module.asarray(self.disc.circle),
            self.disc.cell_size,
            self.degree,
            self.minor_radius,
            self.elongation,
            self.triangularity,
            self.major_radius,
            int(self.toroidal),
        )
        return result if inside is None else result * inside

    def gather_gradient(
        self, potential: Any, *points: Any, logical: bool = False
    ) -> Any:
        r"""$\nabla\phi$ at the markers, ``(ndim, N)`` as in `gather`; $\mathbf E$ is minus this."""
        return self.gather(self.gradient_values(potential), *points, logical=logical)

    # Matrices of the functions at points ------------------------------------------#
    def _stencil(self, axis: int, x: np.ndarray, staggered: bool) -> tuple[Any, Any]:
        """The functions along an axis that are not 0 at ``x``: indices and values, ``(N, k)``."""
        rel = np.asarray(x, dtype=float) / self.cell_size[axis]
        if axis == 0:
            nodes, weights = clamped_cell(
                rel, self.num_cells[0] + 1, self.degree, staggered
            )
        elif staggered:
            nodes, weights, _ = along(rel, self.shape[axis], True, self.degree)
        else:
            nodes, weights = spline_cell(rel, self.shape[axis], 1, self.degree)
        values = np.stack(weights, axis=1)
        if staggered:
            values = values / self.cell_size[axis]
        return np.stack(nodes, axis=1), values

    def _component(self, points: Any, staggered: tuple[bool, ...]) -> Any:
        """One component's tensor functions at logical points: a sparse ``(N, size)`` matrix."""
        count = points[0].size
        shape = list(self.shape)
        shape[0] -= int(staggered[0])
        columns, values = np.zeros((count, 1), dtype=np.int64), np.ones((count, 1))
        for axis, flag in enumerate(staggered):
            nodes, weights = self._stencil(axis, points[axis], flag)
            columns = columns[:, :, None] * shape[axis] + nodes[:, None, :]
            values = values[:, :, None] * weights[:, None, :]
            columns, values = columns.reshape(count, -1), values.reshape(count, -1)
        rows = np.repeat(np.arange(count), columns.shape[1])
        return sparse.csr_matrix(
            (values.ravel(), (rows, columns.ravel())),
            shape=(count, int(np.prod(shape))),
        )

    def evaluation(self, *points: Any) -> Any:
        """The matrix from the potentials to their values at logical points, ``(N, num_dofs[0])``."""
        self._check_axes(points)
        points = tuple(np.atleast_1d(real_values(np, p)) for p in points)
        return (
            self._component(points, (False,) * self.ndim) @ self.extraction(0)
        ).tocsr()

    def edge_evaluation(self, *points: Any) -> tuple[Any, ...]:
        r"""The matrices from the 1-forms to their logical components at logical points.

        One ``(N, num_dofs[1])`` matrix per logical axis: the components along $s$, $\theta$
        and the third axis, not yet the physical vector of `gather`.
        """
        self._check_axes(points)
        points = tuple(np.atleast_1d(np.asarray(p, dtype=float)) for p in points)
        extraction = self.extraction(1)
        matrices, start = [], 0
        for axis in range(self.ndim):
            flags = tuple(axis == other for other in range(self.ndim))
            tensor = self._component(points, flags)
            stop = start + tensor.shape[1]
            matrices.append((tensor @ extraction[start:stop]).tocsr())
            start = stop
        return tuple(matrices)

    def __repr__(self) -> str:
        """The cells, the degree and the number of potentials."""
        return (
            f"PolarSplines(num_cells={self.num_cells}, degree={self.degree}, "
            f"num_dofs={self.num_dofs})"
        )
