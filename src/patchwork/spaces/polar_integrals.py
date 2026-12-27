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


def _gauss(count: int, cells: int, size: float) -> tuple[np.ndarray, np.ndarray]:
    """The Gauss–Legendre points and weights of ``count`` points in each of ``cells`` cells."""
    nodes, weights = np.polynomial.legendre.leggauss(count)
    points = size * (np.arange(cells)[:, None] + 0.5 * (nodes + 1.0))
    return points.ravel(), np.tile(0.5 * size * weights, cells)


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
