r"""The map of the polar splines: a disc-like cross-section with an axis, straight or a torus.

`PolarSplineMap` takes $(s, \theta[, z])$ to physical space. Its circle is a spline curve of
the space it is used with, so that the coordinates of the disc are functions of that space
and "smooth at the axis" holds exactly (`patchwork.spaces.polar`). Unlike the maps of
`patchwork.maps.mapping` it is singular, at $s = 0$, so a hierarchy does not take it.
"""

from __future__ import annotations

from typing import Any

import cunumpy as xp
import numpy as np
from methodcard import method

from patchwork.maps.mapping import (
    CoordinateMap,
    Extruded,
    Shaped,
    Torus,
)

__all__ = ["PolarDiscMap", "PolarSplineMap", "polar_disc"]

TURN = 2.0 * np.pi


def _in_turn(module: Any, angle: Any) -> Any:
    r"""The angle in $[0, 2\pi)$ (a tiny negative one rounds up to $2\pi$, which is 0)."""
    angle = angle - TURN * module.floor(angle / TURN)
    return module.where(angle >= TURN, 0.0, angle)


def real_values(module: Any, values: Any) -> Any:
    """``values`` as a float64 array; complex ones are refused, not cut to their real part."""
    values = module.asarray(values)
    if values.dtype.kind == "c":
        raise TypeError("the values must be real, got complex ones")
    return values.astype(float, copy=False)


class PolarDiscMap(CoordinateMap):
    r"""The 2D disc $(p, q) = s\,(v_c(\theta), v_s(\theta))$ of the polar splines.

    It is singular at the axis $s = 0$; `PolarSplineMap` shapes it, extrudes it or bends it
    into a torus.
    """

    axisymmetric = True

    def __init__(self, num_angle: int, degree: int = 3) -> None:
        """The disc of ``num_angle`` splines of ``degree`` around the axis."""
        if degree not in (2, 3):
            raise ValueError(
                f"polar splines are smooth at the axis for degrees 2 and 3, got {degree}"
            )
        if num_angle < degree + 1:
            raise ValueError(
                f"degree {degree} needs at least {degree + 1} cells around the axis, "
                f"got {num_angle}"
            )
        self.ndim = 2
        self.num_angle = int(num_angle)
        self.degree = int(degree)
        self.cell_size = TURN / self.num_angle
        self.bounds = ((0.0, 1.0), (0.0, TURN))
        self.periodic = (False, True)
        self.kinks = ((), ())
        angles = self.cell_size * np.arange(self.num_angle)
        # the splines of cos(theta_j) are mu cos(theta) at the nodes, by symmetry
        cosine = np.cos(self.cell_size)
        scale = 3.0 / (2.0 + cosine) if degree == 3 else 4.0 / (3.0 + cosine)
        #: The coefficients of $v_c$ and $v_s$, ``(2, num_angle)``.
        self.circle = scale * np.stack([np.cos(angles), np.sin(angles)])

    def _circle(self, angle: Any) -> tuple[Any, Any, Any, Any]:
        """$v_c$, $v_s$ and their derivatives at the angles.

        `patchwork.kernels.spline_cell` has the weights too, but for NumPy arrays only.
        """
        module = xp.get_array_module(angle)
        circle = module.asarray(self.circle)
        num, degree = self.num_angle, self.degree
        rel = module.asarray(angle, dtype=float) / self.cell_size
        rel = rel - num * module.floor(rel / num)
        middle = module.floor(rel + 0.5) if degree == 2 else module.floor(rel)
        d = rel - middle
        first = middle.astype(int) - 1
        if degree == 2:
            weights = (0.5 * (0.5 - d) ** 2, 0.75 - d * d, 0.5 * (0.5 + d) ** 2)
            slopes = (d - 0.5, -2.0 * d, d + 0.5)
        else:
            e = 1.0 - d
            weights = (
                e**3 / 6.0,
                (3.0 * d**3 - 6.0 * d**2 + 4.0) / 6.0,
                (3.0 * e**3 - 6.0 * e**2 + 4.0) / 6.0,
                d**3 / 6.0,
            )
            slopes = (
                -0.5 * e**2,
                1.5 * d**2 - 2.0 * d,
                2.0 * e - 1.5 * e**2,
                0.5 * d**2,
            )
        nodes = [(first + a) % num for a in range(degree + 1)]
        parts = []
        for values in (weights, slopes):
            for row in (0, 1):
                parts.append(
                    sum(w * circle[row][k] for w, k in zip(values, nodes, strict=True))
                )
        return parts[0], parts[1], parts[2] / self.cell_size, parts[3] / self.cell_size

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        r"""The point $(s\,v_c, s\,v_s)$ of the disc."""
        module = xp.get_array_module(*logical)
        logical = tuple(real_values(module, values) for values in logical)
        s = logical[0]
        vc, vs, _, _ = self._circle(logical[1])
        return s * vc, s * vs

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$DF$ at the logical points: ``(2, 2) + shape``; singular at $s = 0$."""
        logical = tuple(real_values(np, values) for values in logical)
        s = logical[0]
        vc, vs, dc, ds = self._circle(logical[1])
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        jacobian = np.zeros((2, 2) + shape)
        for axis, (dp, dq) in enumerate(((vc, vs), (s * dc, s * ds))):
            jacobian[0, axis] = dp
            jacobian[1, axis] = dq
        return jacobian

    def det(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$\det DF = s\,(v_c v_s' - v_s v_c')$: 0 at the axis, positive elsewhere."""
        logical = tuple(real_values(np, values) for values in logical)
        s = logical[0]
        vc, vs, dc, ds = self._circle(logical[1])
        value = s * (vc * ds - vs * dc)
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        return np.broadcast_to(value, shape)

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        r"""The logical points, with the angle by Newton's method from the polar angle.

        The angles are in $[0, 2\pi)$; the axis itself gets $\theta = 0$.
        """
        module = xp.get_array_module(*physical)
        points = [real_values(module, values) for values in physical]
        p, q = points[0], points[1]
        distance = module.hypot(p, q)
        safe = module.where(distance > 0.0, distance, 1.0)
        p = module.where(distance > 0.0, p / safe, 1.0)
        q = module.where(distance > 0.0, q / safe, 0.0)
        angle = module.arctan2(q, p)
        for _ in range(5):
            vc, vs, dc, ds = self._circle(angle)
            angle = angle - (vs * p - vc * q) / (ds * p - dc * q)
        vc, vs, _, _ = self._circle(angle)
        s = distance / module.hypot(vc, vs)
        angle = _in_turn(module, angle)
        return s, angle


def polar_disc(mapping: Any) -> PolarDiscMap:
    """The 2D disc map under the shaping and composition of a polar-spline map."""
    while hasattr(mapping, "inner"):
        mapping = mapping.inner
    if not isinstance(mapping, PolarDiscMap):
        raise TypeError(f"not a polar-spline map: {type(mapping).__name__}")
    return mapping


@method(
    equations={
        "circle": r"v_c(\theta) = \lambda \sum_j \cos\theta_j\, N_j(\theta), \qquad v_s(\theta) = \lambda \sum_j \sin\theta_j\, N_j(\theta), \qquad v_c(\theta_j) = \cos\theta_j",
        "disc": r"(p, q) = s\,(v_c(\theta), v_s(\theta)), \qquad 0 \le s \le 1",
        "shape": r"R = R_0 + a\,(p - \delta q^2), \qquad Z = \kappa a\, q",
        "torus": r"F(s, \theta, \varphi) = (R\cos\varphi,\ -R\sin\varphi,\ Z)",
        "determinant": r"\det DF = \kappa a^2\, s\,(v_c v_s' - v_s v_c')\ [\times R \text{ on the torus}]",
    },
    assumptions=(
        "periodic uniform B-splines $N_j$ of degree 2 or 3 centred at the angles $\\theta_j = 2\\pi j / m$",
        "the wall $s = 1$ is the spline curve through the points of the circle, not the circle itself: they differ by $O(h_\\theta^{p+1})$",
        "the shaping is polynomial with a constant determinant, for either sign of the triangularity",
    ),
    references=(
        "[Toshniwal, Speleers, Hiemstra and Hughes, Comput. Methods Appl. Mech. Eng. 316, 1005 (2017)](https://doi.org/10.1016/j.cma.2016.11.009)",
        "[Remmerswaal, High-order FEEC discretization on 2D and 3D domains with a disk-like coordinate singularity, arXiv:2611.09292 (2026)](https://arxiv.org/abs/2611.09292)",
    ),
)
class PolarSplineMap(Shaped):
    r"""The disc of the splines, shaped to a D, and extruded or bent to a torus in 3D.

    The logical axes are $s \in [0, 1]$ from the axis to the wall, the angle
    $\theta \in [0, 2\pi)$ and in 3D a periodic third one: a length $z$, or the toroidal
    angle $\varphi$. The physical axes are $(R, Z)$ in 2D, $(R, Z, z)$ for the straight
    column and Cartesian $(x, y, z) = (R\cos\varphi, -R\sin\varphi, Z)$ for the torus, all
    right-handed. The methods take NumPy or CuPy arrays, `jacobian` NumPy ones.

    In 2D the map is a `Shaped` `PolarDiscMap`; in 3D it is the `Extruded` or `Torus` of
    that map, so the shaping is written once and the third axis is a composition.
    """

    def __new__(
        cls,
        ndim: int,
        num_angle: int,
        degree: int = 3,
        minor_radius: float = 1.0,
        elongation: float = 1.0,
        triangularity: float = 0.0,
        major_radius: float = 0.0,
        toroidal: bool = False,
    ) -> Any:
        """The 2D shaped disc, or its extrusion or torus on three axes."""
        if ndim not in (2, 3):
            raise ValueError("a polar spline map has 2 or 3 axes")
        if toroidal and ndim == 2:
            raise ValueError("a torus has 3 axes")
        if ndim == 3:
            inner = cls(
                2,
                num_angle,
                degree,
                minor_radius=minor_radius,
                elongation=elongation,
                triangularity=triangularity,
                major_radius=major_radius,
                toroidal=False,
            )
            if not toroidal:
                return Extruded(inner)
            wall = np.linspace(0.0, TURN, 64 * inner.num_angle, endpoint=False)
            radius = inner.physical((np.ones_like(wall), wall))[0]
            if not float(np.min(radius)) > 0.0:
                raise ValueError("the cross-section must not reach the axis R = 0")
            return Torus(inner)
        return super().__new__(cls)

    def __init__(
        self,
        ndim: int,
        num_angle: int,
        degree: int = 3,
        minor_radius: float = 1.0,
        elongation: float = 1.0,
        triangularity: float = 0.0,
        major_radius: float = 0.0,
        toroidal: bool = False,
    ) -> None:
        """The 2D shaped disc of ``num_angle`` splines of ``degree`` around the axis."""
        disc = PolarDiscMap(num_angle, degree)
        super().__init__(
            disc,
            major_radius=major_radius,
            minor_radius=minor_radius,
            elongation=elongation,
            triangularity=triangularity,
        )
        self.toroidal = bool(toroidal)
        self.num_angle = disc.num_angle
        self.degree = disc.degree
        self.cell_size = disc.cell_size
        self.circle = disc.circle

    @property
    def axisymmetric(self) -> bool:
        """Whether the metric does not depend on the third axis: true for every such map."""
        return True

    def _circle(self, angle: Any) -> tuple[Any, Any, Any, Any]:
        """$v_c$, $v_s$ and their derivatives of the disc circle."""
        disc = self.inner
        if not isinstance(disc, PolarDiscMap):
            raise TypeError("a polar spline map is shaped from a PolarDiscMap")
        return disc._circle(angle)
