r"""Integrals over the domain of polar splines: mass matrices and loads.

The maps of `PolarSplines` are symmetric along the third axis, so every integral is one over
the cross-section times one along that axis, and `PolarIntegrals` keeps the two factors:
Gauss–Legendre points in every cell of the plane, none of them at the axis $s = 0$, and exact
1D matrices along the third axis.
"""

from __future__ import annotations

from collections.abc import Callable
from inspect import signature
from typing import Any

import numpy as np
from methodcard import method
from scipy import sparse

from patchwork.mesh.polar_map import real_values
from patchwork.spaces.polar import PolarSplines

__all__ = ["PolarIntegrals"]

Function = float | Callable[..., Any]

#: `PolarIntegrals.net_charge` refines until its error is this share of the absolute charge ...
RESOLVED = 0.02
#: ... or until it would need more points than this.
MOST_POINTS = 4_000_000


def _gauss(count: int, cells: int, size: float) -> tuple[np.ndarray, np.ndarray]:
    """The Gauss–Legendre points and weights of ``count`` points in each of ``cells`` cells."""
    nodes, weights = np.polynomial.legendre.leggauss(count)
    points = size * (np.arange(cells)[:, None] + 0.5 * (nodes + 1.0))
    return points.ravel(), np.tile(0.5 * size * weights, cells)


def _jump_error(
    values: np.ndarray, weights: np.ndarray, axis: int, periodic: bool, count: int
) -> float:
    r"""A bound of the error of ``sum(values * weights)`` from jumps along one axis.

    ``count`` Gauss points lie in each cell of the axis. Two quadrature orders can agree by
    chance at a jump. Its place between the points does not matter here: a jump $J$ within a
    cell is in one of the two highest Legendre coefficients, whose polynomials have no common
    zero, and one between the last point of a cell and the first of the next is in the
    difference of the two polynomials at their face. With $e$ the sum of these squares, the
    error of the cell's mean is at most $0.36\, e / J$ for any place of the jump (4 to 15
    points). The bound is $e / (2 J)$, with the range of the values as $J$. For a smooth
    function the squares decay twice as fast as the coefficients, as the error of Gauss points
    does.
    """
    values = np.moveaxis(values, axis, -1)
    values = values.reshape(*values.shape[:-1], -1, count)
    weights = np.moveaxis(weights, axis, -1).reshape(values.shape).sum(axis=-1)
    nodes, gauss = np.polynomial.legendre.leggauss(count)
    vandermonde = np.polynomial.legendre.legvander(nodes, count - 1)
    transform = vandermonde * gauss[:, None] * (np.arange(count) + 0.5)
    coefficients = values @ transform
    lowest, highest = values.min(axis=-1), values.max(axis=-1)

    def share(squares: np.ndarray, span: np.ndarray) -> np.ndarray:
        return np.divide(squares, span, out=np.zeros_like(squares), where=span > 0.0)

    top = (coefficients[..., -2:] ** 2).sum(axis=-1)
    total = (share(top, highest - lowest) * weights).sum()
    before = coefficients.sum(axis=-1)
    after = coefficients @ (-1.0) ** np.arange(count)
    following = [np.roll(a, -1, axis=-1) for a in (after, lowest, highest, weights)]
    after, low, high, weight = following
    faces = share(
        (before - after) ** 2, np.maximum(highest, high) - np.minimum(lowest, low)
    )
    faces = faces * (weights + weight)
    if not periodic:
        faces = faces[..., :-1]
    return 0.5 * float(total + faces.sum())


@method(
    equations={
        "mass_0": r"(M_0)_{ab} = \int \Lambda^0_a \Lambda^0_b \det DF\, d\xi",
        "mass_1": r"(M_1)_{ab} = \int c\, \Lambda^1_a \cdot G^{-1} \Lambda^1_b \det DF\, d\xi, \qquad G = DF^\top DF",
        "load": r"f_a = \int f\, \Lambda^0_a \det DF\, d\xi",
        "factors": r"M_0 = M_0^{\perp} \otimes M_0^{z}, \qquad M_1 = \mathrm{diag}\left(M_1^{\perp} \otimes M_0^{z},\ M_{0, g^{zz}}^{\perp} \otimes M_1^{z}\right)",
    },
    assumptions=(
        "Gauss–Legendre points per cell of the plane, $p + 2$ along each axis by default; the integrands are smooth but not polynomial in the angle",
        "in 2D the measure is $dR\\,dZ$; a weight $R$ is the caller's, as a coefficient",
        "coefficients are functions of the cross-section only",
    ),
    references=(
        "[Remmerswaal, High-order FEEC discretization on 2D and 3D domains with a disk-like coordinate singularity, arXiv:2611.09292 (2026)](https://arxiv.org/abs/2611.09292)",
    ),
)
class PolarIntegrals:
    """The quadrature of a `PolarSplines` space and the matrices and vectors from it.

    ``order`` is the number of Gauss points per cell and axis (``degree + 2`` by default, at
    least ``degree + 1``: with too few the matrices are singular).
    ``plane`` is the space of the cross-section.
    """

    def __init__(self, splines: PolarSplines, order: int | None = None) -> None:
        """The points, weights and functions at the points."""
        order = splines.degree + 2 if order is None else order
        if int(order) != order or order < splines.degree + 1:
            raise ValueError(
                f"splines of degree {splines.degree} need a whole number of at least "
                f"{splines.degree + 1} quadrature points per cell, got {order}"
            )
        given = splines.map
        self.splines = splines
        self.order = int(order)
        self.plane = splines
        if splines.ndim == 3:
            self.plane = PolarSplines(
                splines.num_cells[:2],
                splines.degree,
                minor_radius=given.minor_radius,
                elongation=given.elongation,
                triangularity=given.triangularity,
                major_radius=given.major_radius,
            )
        s, along_s = _gauss(self.order, splines.num_cells[0], splines.cell_size[0])
        angle, along_angle = _gauss(
            self.order, splines.num_cells[1], splines.cell_size[1]
        )
        self._logical = tuple(a.ravel() for a in np.meshgrid(s, angle, indexing="ij"))
        #: The points $(R, Z)$ of the cross-section, one array each.
        self.points = self.plane.physical_points(*self._logical)
        self._weights = np.outer(along_s, along_angle).ravel() * self.plane.map.det(
            self._logical
        )
        radius = self.points[0] if given.toroidal else np.ones_like(self.points[0])
        #: The measure of the third axis per unit of its coordinate: $R$ on a torus.
        self._stretch = radius
        self._nodes = self.plane.evaluation(*self._logical)
        self._edges = self.plane.edge_evaluation(*self._logical)
        #: $\int \Lambda^0_a$ over the cross-section with the measure of the domain.
        self.plane_volumes = self._nodes.T @ (self._weights * radius)

    def at_points(self, function: Function) -> np.ndarray:
        """A coefficient, a number or ``function(R, Z)``, at the points of the plane."""
        if callable(function):
            try:
                signature(function).bind(*self.points)
            except ValueError:  # some built-in functions have no signature
                pass
            except TypeError as error:
                raise TypeError(
                    "a coefficient is a number or a function of the point (R, Z) of the "
                    "cross-section; it cannot depend on the third axis"
                ) from error
            values = function(*self.points)
        else:
            values = function
        values = real_values(np, values)
        if values.shape not in ((), self.points[0].shape):
            raise ValueError(
                f"the coefficient gave an array of shape {values.shape} at "
                f"{self.points[0].size} points"
            )
        return np.broadcast_to(values, self.points[0].shape)

    # The factors --------------------------------------------------------------------#
    def plane_mass(self, coefficient: Function = 1.0, *, axial: bool = False) -> Any:
        r"""$M_0^\perp$, or with ``axial`` that of the third component, with $g^{zz}$."""
        weights = self._weights * self.at_points(coefficient)
        weights = weights / self._stretch if axial else weights * self._stretch
        return (self._nodes.T @ sparse.diags(weights) @ self._nodes).tocsr()

    def plane_edge_mass(self, coefficient: Function = 1.0) -> Any:
        r"""$M_1^\perp$ of the plane's 1-forms."""
        weights = self._weights * self._stretch * self.at_points(coefficient)
        metric = self.plane.map.inverse_metric(self._logical)
        total: Any = 0.0
        for a in range(2):
            for b in range(2):
                middle = sparse.diags(weights * metric[a, b])
                total = total + self._edges[a].T @ middle @ self._edges[b]
        return total.tocsr()

    def axial_masses(self) -> tuple[np.ndarray, np.ndarray]:
        """The mass matrices of the third axis for its nodes and its edges, dense."""
        if self.splines.ndim == 2:
            raise ValueError("the cross-section alone has no third axis")
        cells, size = self.splines.num_cells[2], self.splines.cell_size[2]
        points, weights = _gauss(self.splines.degree + 1, cells, size)
        found = []
        for staggered in (False, True):
            nodes, values = self.splines._stencil(2, points, staggered)
            dense = np.zeros((points.size, cells))
            # few cells: a function may appear twice in a stencil
            np.add.at(dense, (np.arange(points.size)[:, None], nodes), values)
            found.append(dense.T @ (weights[:, None] * dense))
        return found[0], found[1]

    # The whole domain -----------------------------------------------------------------#
    def mass(self, form: int, coefficient: Function = 1.0) -> Any:
        """The mass matrix of the 0-forms or the 1-forms, sparse, with a coefficient."""
        if form not in (0, 1):
            raise ValueError(f"mass matrices are for the 0- and 1-forms, got {form}")
        if self.splines.ndim == 2:
            if form == 0:
                return self.plane_mass(coefficient)
            return self.plane_edge_mass(coefficient)
        nodes, edges = self.axial_masses()
        if form == 0:
            return sparse.kron(self.plane_mass(coefficient), nodes, format="csr")
        return sparse.block_diag(
            [
                sparse.kron(self.plane_edge_mass(coefficient), nodes),
                sparse.kron(self.plane_mass(coefficient, axial=True), edges),
            ],
            format="csr",
        )

    def volumes(self) -> np.ndarray:
        r"""$\int \Lambda^0_a\, dV$ for every potential's function; the sum is the volume."""
        if self.splines.ndim == 2:
            return self.plane_volumes.copy()
        cells = self.splines.num_cells[2]
        return np.repeat(self.plane_volumes, cells) * self.splines.cell_size[2]

    def load(self, function: Function) -> np.ndarray:
        r"""$\int f \Lambda^0_a\, dV$ of a number or a function of the physical point."""
        if not callable(function):
            return float(function) * self.volumes()
        weights = self._weights * self._stretch
        if self.splines.ndim == 2:
            values = real_values(np, function(*self.points))
            return self._nodes.T @ (weights * values)
        cells, size = self.splines.num_cells[2], self.splines.cell_size[2]
        third, along = _gauss(self.order, cells, size)
        logical = tuple(a[:, None] for a in self._logical)
        physical = self.splines.map.physical((*logical, third[None, :]))
        values = np.broadcast_to(
            real_values(np, function(*physical)), physical[0].shape
        )
        nodes, weight = self.splines._stencil(2, third, False)
        axial = np.zeros((third.size, cells))
        np.add.at(axial, (np.arange(third.size)[:, None], nodes), weight)
        rows = self._nodes.T @ (weights[:, None] * values)
        return (rows @ (along[:, None] * axial)).ravel()

    def net_charge(self, function: Callable[..., Any]) -> tuple[float, float, float]:
        r"""$\int f\, dV$, a bound of its error, and $\int |f|\, dV$, on points of its own.

        The error of `load` at a jump of the function can be as large as the charge of a narrow
        beam. The cells are halved here, along the axes that need it, until the error is below
        2 % of $\int |f|\, dV$, or until 4 million points. A structure that lies between the
        points of the mesh's own cells is not seen.
        """
        splines, count = self.splines, max(self.order, 4)
        periodic = splines.map.periodic
        cells = np.array(splines.num_cells)
        while True:
            rules = [
                _gauss(count, int(n), size * whole / n)
                for n, size, whole in zip(
                    cells, splines.cell_size, splines.num_cells, strict=True
                )
            ]
            # open grids: the map is a product of one function of s and one of the angle
            logical = np.meshgrid(*(r[0] for r in rules), indexing="ij", sparse=True)
            shape = tuple(r[0].size for r in rules)
            weights = np.outer(rules[0][1], rules[1][1])
            plane = np.meshgrid(rules[0][0], rules[1][0], indexing="ij", sparse=True)
            weights = weights * splines.map.det(tuple(plane))
            if splines.ndim == 3:
                weights = weights[..., None] * rules[2][1]
            # the function gets arrays of the shape that `load` gives it
            given = (-1,) if splines.ndim == 2 else (-1, shape[2])
            points = [a.reshape(given) for a in splines.map.physical(tuple(logical))]
            values = real_values(np, function(*points))
            values = np.broadcast_to(values, points[0].shape).reshape(shape)
            net = float((values * weights).sum())
            absolute = float((np.abs(values) * weights).sum())
            errors = np.array(
                [
                    _jump_error(values, weights, axis, periodic[axis], count)
                    for axis in range(splines.ndim)
                ]
            )
            finer = np.where(errors > RESOLVED * absolute / splines.ndim, 2, 1)
            if finer.max() == 1 or values.size * finer.prod() > MOST_POINTS:
                return net, float(errors.sum()), absolute
            cells = cells * finer
