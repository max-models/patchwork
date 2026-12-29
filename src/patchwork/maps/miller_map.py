r"""The Miller D-shaped domain, from one physical formula.

The Miller boundary $R = R_0 + a\cos(\theta + \delta\sin\theta)$,
$Z = \kappa a\sin\theta$ is a smooth D-shaped cross-section; on a ring of
normalised radius $r$ around it the map is one formula, with no axis and no
kinks, and its Jacobian and inverse follow from `CoordinateMap`.
"""

from __future__ import annotations

from typing import Any

import cunumpy as xp
import numpy as np
from methodcard import method

from patchwork.maps.mapping import CoordinateMap, Torus, register_map

__all__ = ["MillerMap"]

TURN = 2.0 * np.pi


@method(
    equations={
        "map": r"R = R_0 + a\,r\cos(\theta + \delta\sin\theta), \qquad Z = \kappa a\,r\sin\theta",
        "determinant": r"\det DF = \kappa a^2 r\,[\cos(\delta\sin\theta) + \delta\cos\theta\,\sin(\theta + \delta\sin\theta)\sin\theta]",
        "torus": r"F(r, \theta, \varphi) = (R\cos\varphi,\ -R\sin\varphi,\ Z)",
    },
    assumptions=(
        "a ring $r \\in [r_0, 1]$ with $0 < r_0 < 1$, so there is no axis and $\\det DF > 0$",
        "$R_0 > a$: the cross-section does not reach the axis $R = 0$",
        "$|\\delta| < 1$ and $\\kappa > 0$; $\\theta \\in [0, 2\\pi)$ is periodic",
    ),
    references=(
        "[Miller et al., Plasma Phys. 13, 235 (1971)](https://doi.org/10.1088/0032-1028/13/3/003)",
    ),
)
@register_map("miller")
class MillerMap(CoordinateMap):
    r"""A Miller D-shaped ring, and its torus on three axes.

    The logical axes are the radius $r \in [r_0, 1]$ and the angle
    $\theta \in [0, 2\pi)$; in 2D the physical point is

    $$
    R = R_0 + a\,r\cos(\theta + \delta\sin\theta), \qquad Z = \kappa a\,r\sin\theta,
    $$

    with the major radius $R_0$, minor radius $a$, elongation $\kappa$ and
    triangularity $\delta$. The outer line $r = 1$ is Miller's D boundary and
    the inner line $r = r_0$ is a parallel ring. The map is smooth, right-handed
    and has no kinks or singular corners; its Jacobian and inverse are derived
    from `physical`. On three axes the third logical axis is the toroidal angle
    $\varphi \in [0, 2\pi)$ and the map is the `Torus` of the 2D one.
    """

    def __new__(
        cls,
        ndim: int = 2,
        major_radius: float = 3.0,
        minor_radius: float = 1.0,
        elongation: float = 1.7,
        triangularity: float = 0.33,
        inner: float = 0.25,
    ) -> Any:
        """The 2D D-shaped ring, or its torus on three axes."""
        if int(ndim) not in (2, 3):
            raise ValueError("the Miller map is the 2D or the 3D one")
        if int(ndim) == 3:
            return Torus(
                cls(
                    2,
                    major_radius,
                    minor_radius,
                    elongation,
                    triangularity,
                    inner,
                )
            )
        return super().__new__(cls)

    def __init__(
        self,
        ndim: int = 2,
        major_radius: float = 3.0,
        minor_radius: float = 1.0,
        elongation: float = 1.7,
        triangularity: float = 0.33,
        inner: float = 0.25,
    ) -> None:
        """The D-shaped ring whose inner line is $r = r_0 =$ ``inner``."""
        shape = (major_radius, minor_radius, elongation, triangularity, inner)
        if not np.isfinite(shape).all():
            raise ValueError(f"the Miller parameters must be finite, got {shape}")
        if not minor_radius > 0.0 or not elongation > 0.0:
            raise ValueError("the minor radius and the elongation must be positive")
        if not -1.0 < triangularity < 1.0:
            raise ValueError("the triangularity must be in (-1, 1)")
        if not 0.0 < inner < 1.0:
            raise ValueError("the inner radius must be in (0, 1)")
        if not major_radius > minor_radius:
            raise ValueError("the cross-section must not reach the axis R = 0")
        self.ndim = 2
        self.major_radius = float(major_radius)
        self.minor_radius = float(minor_radius)
        self.elongation = float(elongation)
        self.triangularity = float(triangularity)
        self.inner = float(inner)
        self.bounds = ((self.inner, 1.0), (0.0, TURN))
        self.periodic = (False, True)
        self.kinks = ((), ())

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        r"""The Miller point $(R, Z)$ of the logical $(r, \theta)$."""
        module = xp.get_array_module(*logical)
        radius, angle = module.broadcast_arrays(
            *(module.asarray(value, dtype=float) for value in logical)
        )
        shifted = angle + self.triangularity * module.sin(angle)
        height = self.elongation * self.minor_radius * radius * module.sin(angle)
        return (
            self.major_radius + self.minor_radius * radius * module.cos(shifted),
            height,
        )
