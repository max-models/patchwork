r"""The map of the polar splines: a disc-like cross-section with an axis, straight or a torus.

`PolarSplineMap` takes $(s, \theta[, z])$ to physical space. Its circle is a spline curve of
the space it is used with, so that the coordinates of the disc are functions of that space
and "smooth at the axis" holds exactly (`patchwork.spaces.polar`). Unlike the maps of
`patchwork.mesh.mapping` it is singular, at $s = 0$, so a hierarchy does not take it.
"""

from __future__ import annotations

from typing import Any

import cunumpy as xp
import numpy as np
from methodcard import method

from patchwork.mesh.mapping import CoordinateMap

__all__ = ["PolarSplineMap"]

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
class PolarSplineMap(CoordinateMap):
    r"""The disc of the splines, shaped to a D, and extruded or bent to a torus in 3D.

    The logical axes are $s \in [0, 1]$ from the axis to the wall, the angle
    $\theta \in [0, 2\pi)$ and in 3D a periodic third one: a length $z$, or the toroidal
    angle $\varphi$. The physical axes are $(R, Z)$ in 2D, $(R, Z, z)$ for the straight
    column and Cartesian $(x, y, z) = (R\cos\varphi, -R\sin\varphi, Z)$ for the torus, all
    right-handed. The methods take NumPy or CuPy arrays, `jacobian` NumPy ones.
    """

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
        """The map for ``num_angle`` splines of degree ``degree`` around the axis."""
        if ndim not in (2, 3):
            raise ValueError("a polar spline map has 2 or 3 axes")
        if degree not in (2, 3):
            raise ValueError(
                f"polar splines are smooth at the axis for degrees 2 and 3, got {degree}"
            )
        if num_angle < degree + 1:
            raise ValueError(
                f"degree {degree} needs at least {degree + 1} cells around the axis, "
                f"got {num_angle}"
            )
        shape = (minor_radius, elongation, triangularity, major_radius)
        if not np.isfinite(shape).all():
            raise ValueError(
                "the minor radius, elongation, triangularity and major radius must be "
                f"finite, got {shape}"
            )
        if not minor_radius > 0.0 or not elongation > 0.0:
            raise ValueError("the minor radius and the elongation must be positive")
        if not -1.0 < triangularity < 1.0:
            raise ValueError("the triangularity must be in (-1, 1)")
        if toroidal and ndim == 2:
            raise ValueError("a torus has 3 axes")
        self.ndim = int(ndim)
        self.degree = int(degree)
        self.minor_radius = float(minor_radius)
        self.elongation = float(elongation)
        self.triangularity = float(triangularity)
        self.major_radius = float(major_radius)
        self.toroidal = bool(toroidal)
        self.periodic = (False, True, True)[: self.ndim]
        self.num_angle = int(num_angle)
        self.cell_size = TURN / self.num_angle
        angles = self.cell_size * np.arange(self.num_angle)
        # the splines of cos(theta_j) are mu cos(theta) at the nodes, by symmetry
        cosine = np.cos(self.cell_size)
        scale = 3.0 / (2.0 + cosine) if degree == 3 else 4.0 / (3.0 + cosine)
        #: The coefficients of $v_c$ and $v_s$, ``(2, num_angle)``.
        self.circle = scale * np.stack([np.cos(angles), np.sin(angles)])
        if self.toroidal:
            wall = np.linspace(0.0, TURN, 64 * self.num_angle, endpoint=False)
            p, q, *_ = self._circle(wall)
            nearest = float(np.min(p - self.triangularity * q * q))
            if not self.major_radius + self.minor_radius * nearest > 0.0:
                raise ValueError("the cross-section must not reach the axis R = 0")

    @property
    def axisymmetric(self) -> bool:
        """Whether the metric does not depend on the third axis: true for every such map."""
        return True

    def _shape(self, p: Any, q: Any) -> tuple[Any, Any]:
        """The point $(R, Z)$ of a point of the disc."""
        a = self.minor_radius
        return (
            self.major_radius + a * (p - self.triangularity * q * q),
            self.elongation * a * q,
        )

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The physical points of the logical ones, one array per axis."""
        module = xp.get_array_module(*logical)
        logical = tuple(real_values(module, values) for values in logical)
        s = logical[0]
        vc, vs, _, _ = self._circle(logical[1])
        radius, height = self._shape(s * vc, s * vs)
        if self.ndim == 2:
            return radius, height
        third = logical[2]
        if not self.toroidal:
            return tuple(module.broadcast_arrays(radius, height, third))
        x, y = radius * module.cos(third), -radius * module.sin(third)
        return x, y, module.broadcast_to(height, x.shape)

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$DF$ at the logical points: ``(ndim, ndim) + shape``; singular at $s = 0$."""
        logical = tuple(real_values(np, values) for values in logical)
        s = logical[0]
        vc, vs, dc, ds = self._circle(logical[1])
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        a, q = self.minor_radius, s * vs
        poloidal = np.zeros((2, 2) + shape)
        for axis, (dp, dq) in enumerate(((vc, vs), (s * dc, s * ds))):
            poloidal[0, axis] = a * (dp - 2.0 * self.triangularity * q * dq)
            poloidal[1, axis] = self.elongation * a * dq
        if self.ndim == 2:
            return poloidal
        jacobian = np.zeros((3, 3) + shape)
        if not self.toroidal:
            jacobian[:2, :2] = poloidal
            jacobian[2, 2] = 1.0
            return jacobian
        radius, _ = self._shape(s * vc, q)
        cosine, sine = np.cos(logical[2]), np.sin(logical[2])
        jacobian[0, :2] = poloidal[0] * cosine
        jacobian[1, :2] = -poloidal[0] * sine
        jacobian[2, :2] = poloidal[1]
        jacobian[0, 2] = -radius * sine
        jacobian[1, 2] = -radius * cosine
        return jacobian

    def det(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$\det DF$: 0 at the axis, positive everywhere else."""
        logical = tuple(real_values(np, values) for values in logical)
        s = logical[0]
        vc, vs, dc, ds = self._circle(logical[1])
        value = self.elongation * self.minor_radius**2 * s * (vc * ds - vs * dc)
        if self.toroidal:
            value = value * self._shape(s * vc, s * vs)[0]
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        return np.broadcast_to(value, shape)

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        r"""The logical points: $s$ (beyond 1 outside the wall), $\theta$ and the third axis.

        The shaping is inverted analytically and the angle by a fixed number of Newton steps
        from the polar angle, which differs by the $O(h_\theta^{p+1})$ of the circle. The angles are in
        $[0, 2\pi)$; the axis itself gets $\theta = 0$.
        """
        module = xp.get_array_module(*physical)
        points = [real_values(module, values) for values in physical]
        if self.toroidal:
            radius, height = module.hypot(points[0], points[1]), points[2]
        else:
            radius, height = points[0], points[1]
        q = height / (self.elongation * self.minor_radius)
        p = (radius - self.major_radius) / self.minor_radius
        p = p + self.triangularity * q * q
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
        if self.ndim == 2:
            return s, angle
        if not self.toroidal:
            return s, angle, points[2]
        return s, angle, _in_turn(module, module.arctan2(-points[1], points[0]))
