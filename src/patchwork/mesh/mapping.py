r"""Coordinate maps from the logical to the physical space of a hierarchy.

A mapped hierarchy keeps patches, levels, lattices and kernels in the uniform
*logical* coordinate, as a graded axis does, and one smooth map $F$ takes the
logical point to the physical one. Every leaf cell is then the image of a
logical box, and the geometry enters the measures and the mass matrices as the
Jacobian $DF$, its determinant and the metric tensor $G = DF^\top DF$.

A map is right-handed ($\det DF > 0$) and may not touch an axis or any other
place where $\det DF$ vanishes. The first map is the annulus (polar
coordinates) in 2D and 3D; the identity map is the default of a hierarchy and
keeps the Cartesian code path bit for bit.

The map is evaluated at logical points of any shape: the methods take one array
per logical axis (they broadcast) and return arrays of that shape, or the
Jacobian with two leading axes.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class CoordinateMap:
    """A smooth, right-handed map from logical to physical coordinates.

    Subclasses implement `physical`, `jacobian` and `inverse`; the other
    derivatives follow from the Jacobian. ``ndim`` is the number of logical and
    physical axes (they are the same), and ``periodic`` marks the logical axes
    the map expects to be periodic (the angle of the annulus).
    """

    ndim: int
    periodic: tuple[bool, ...] = ()

    @property
    def is_identity(self) -> bool:
        """Whether the map leaves the coordinates unchanged (`IdentityMap`)."""
        return False

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The physical points of logical ones, one array per axis."""
        raise NotImplementedError

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$DF$ at the logical points: ``(ndim, ndim) + shape``."""
        raise NotImplementedError

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The logical points of physical ones, one array per axis."""
        raise NotImplementedError

    # Derivatives that follow from the Jacobian ---------------------------------#
    def inverse_jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$DF^{-1}$ at the logical points: ``(ndim, ndim) + shape``."""
        jacobian = self.jacobian(logical)
        moved = np.moveaxis(jacobian, (0, 1), (-2, -1))
        return np.moveaxis(np.linalg.inv(moved), (-2, -1), (0, 1))

    def det(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$\det DF$ at the logical points; positive where the map is valid."""
        jacobian = self.jacobian(logical)
        moved = np.moveaxis(jacobian, (0, 1), (-2, -1))
        return np.linalg.det(moved)

    def metric(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""The metric tensor $G = DF^\top DF$: ``(ndim, ndim) + shape``."""
        jacobian = self.jacobian(logical)
        return np.einsum("ai...,aj...->ij...", jacobian, jacobian)

    def inverse_metric(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$G^{-1}$ at the logical points: ``(ndim, ndim) + shape``."""
        metric = self.metric(logical)
        moved = np.moveaxis(metric, (0, 1), (-2, -1))
        return np.moveaxis(np.linalg.inv(moved), (-2, -1), (0, 1))

    def cofactor(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$\mathrm{cof}(DF) = \det(DF)\,DF^{-\top}$: ``(ndim, ndim) + shape``.

        Column ``a`` is the area vector of a face normal to logical axis ``a``:
        its magnitude is the physical area per unit logical area, and its
        direction the physical normal.
        """
        return self.det(logical)[None, None, ...] * np.swapaxes(
            self.inverse_jacobian(logical), 0, 1
        )


class IdentityMap(CoordinateMap):
    """The map that leaves the coordinates unchanged: the Cartesian hierarchy."""

    def __init__(self, ndim: int) -> None:
        """The identity on ``ndim`` axes."""
        if int(ndim) != ndim or not 1 <= int(ndim) <= 3:
            raise ValueError("a map has one, two or three axes")
        self.ndim = int(ndim)
        self.periodic = (False,) * self.ndim

    @property
    def is_identity(self) -> bool:
        """Whether the map leaves the coordinates unchanged."""
        return True

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The logical points themselves."""
        return logical

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The physical points themselves."""
        return physical

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        """The identity matrix at every point."""
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        return np.broadcast_to(
            np.eye(self.ndim).reshape((self.ndim, self.ndim) + (1,) * len(shape)),
            (self.ndim, self.ndim) + shape,
        )

    def det(self, logical: tuple[Any, ...]) -> np.ndarray:
        """One at every point."""
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        return np.ones(shape)

    def metric(self, logical: tuple[Any, ...]) -> np.ndarray:
        """The identity matrix at every point."""
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        return np.broadcast_to(
            np.eye(self.ndim).reshape((self.ndim, self.ndim) + (1,) * len(shape)),
            (self.ndim, self.ndim) + shape,
        )

    def inverse_metric(self, logical: tuple[Any, ...]) -> np.ndarray:
        """The identity matrix at every point."""
        return self.metric(logical)


class AnnulusMap(CoordinateMap):
    r"""Polar coordinates: the annulus (or a sector of it) without the axis.

    The logical axes are $(r, \theta)$ in 2D and $(r, \theta, z)$ in 3D, and

    $$
    F(r, \theta) = (r \cos\theta, r \sin\theta), \qquad
    F(r, \theta, z) = (r \cos\theta, r \sin\theta, z).
    $$

    $\det DF = r$, so the map is right-handed for $r > 0$ and the axis itself
    is not part of the domain (the hierarchy refuses a lower radius of zero).
    The angle is periodic; the map closes at $\theta = 2\pi$.
    """

    def __init__(self, ndim: int = 3) -> None:
        """The polar map on two or three axes."""
        if int(ndim) not in (2, 3):
            raise ValueError("the annulus map is the 2D or the 3D polar one")
        self.ndim = int(ndim)
        self.periodic = (False, True) + ((False,) if self.ndim == 3 else ())

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        r"""The Cartesian point $(r\cos\theta, r\sin\theta[, z])$."""
        radius, angle = logical[0], logical[1]
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)
        if self.ndim == 2:
            return x, y
        return x, y, logical[2]

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""The polar Jacobian: $\cos\theta, -r\sin\theta, \sin\theta, r\cos\theta$."""
        radius, angle = logical[0], logical[1]
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        jacobian = np.zeros((self.ndim, self.ndim) + shape)
        jacobian[0, 0] = np.cos(angle)
        jacobian[0, 1] = -radius * np.sin(angle)
        jacobian[1, 0] = np.sin(angle)
        jacobian[1, 1] = radius * np.cos(angle)
        if self.ndim == 3:
            jacobian[2, 2] = 1.0
        return jacobian

    def det(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""The radius, $\det DF = r$."""
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        return np.broadcast_to(np.asarray(logical[0], dtype=float), shape)

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        r"""The polar point $(\sqrt{x^2+y^2}, \operatorname{atan2}(y, x)[, z])$."""
        x, y = physical[0], physical[1]
        radius = np.hypot(x, y)
        angle = np.mod(np.arctan2(y, x), 2.0 * np.pi)
        if self.ndim == 2:
            return radius, angle
        return radius, angle, physical[2]


class ColellaMap(CoordinateMap):
    r"""The smooth, non-affine Colella map of the unit square onto a rectangle.

    $$
    x = L_x\,(\xi + \alpha \sin 2\pi\xi \sin 2\pi\eta), \qquad
    y = L_y\,(\eta + \alpha \sin 2\pi\xi \sin 2\pi\eta),
    $$

    the logical box $[0, 1]^2$ onto $[0, L_x] \times [0, L_y]$ with its sides on the
    straight sides of the rectangle and curved coordinate lines inside; in 3D the
    third axis is the identity. $\det DF = L_x L_y (1 + 2\pi\alpha \sin 2\pi(\xi + \eta))$
    is positive for $|\alpha| < 1 / (2\pi)$. The map is the model of the smooth
    non-affine tests of Struphy (free streaming and pushes on the Colella domain). It is
    periodic as a map (the Jacobian repeats with the period 1, $F(\xi + 1) = F + L_x e_x$),
    which a periodic box of markers can use; the hierarchy takes it on a bounded box.
    The inverse is found by Newton's method.
    """

    def __init__(
        self,
        ndim: int = 2,
        amplitude: float = 0.05,
        lengths: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        """The Colella map on two or three axes with ``amplitude`` (alpha)."""
        if int(ndim) not in (2, 3):
            raise ValueError("the Colella map is the 2D or the 3D one")
        if not abs(amplitude) < 1.0 / (2.0 * np.pi):
            raise ValueError("the amplitude must satisfy |alpha| < 1 / (2 pi)")
        if not all(length > 0.0 for length in lengths):
            raise ValueError("the lengths must be positive")
        self.ndim = int(ndim)
        self.amplitude = float(amplitude)
        self.lengths = (float(lengths[0]), float(lengths[1]))
        self.periodic = (False,) * self.ndim

    def _bump(self, xi: Any, eta: Any) -> Any:
        return self.amplitude * np.sin(2.0 * np.pi * xi) * np.sin(2.0 * np.pi * eta)

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The Colella point of the logical one."""
        xi, eta = logical[0], logical[1]
        bump = self._bump(xi, eta)
        x = self.lengths[0] * (xi + bump)
        y = self.lengths[1] * (eta + bump)
        if self.ndim == 2:
            return x, y
        return x, y, logical[2]

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        """The Jacobian: the derivatives of the two coordinates along the logical axes."""
        xi, eta = logical[0], logical[1]
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        tau = 2.0 * np.pi
        a = tau * self.amplitude
        s1, c1 = np.sin(tau * xi), np.cos(tau * xi)
        s2, c2 = np.sin(tau * eta), np.cos(tau * eta)
        lx, ly = self.lengths
        jacobian = np.zeros((self.ndim, self.ndim) + shape)
        jacobian[0, 0] = lx * (1.0 + a * c1 * s2)
        jacobian[0, 1] = lx * a * s1 * c2
        jacobian[1, 0] = ly * a * c1 * s2
        jacobian[1, 1] = ly * (1.0 + a * s1 * c2)
        if self.ndim == 3:
            jacobian[2, 2] = 1.0
        return jacobian

    def det(self, logical: tuple[Any, ...]) -> np.ndarray:
        """``L_x L_y (1 + 2 pi alpha sin 2 pi (xi + eta))``."""
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        tau = 2.0 * np.pi
        values = self.lengths[0] * self.lengths[1]
        values = values * (
            1.0 + tau * self.amplitude * np.sin(tau * (logical[0] + logical[1]))
        )
        return np.broadcast_to(np.asarray(values, dtype=float), shape).copy()

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The logical point of a physical one, by Newton's method from the affine guess."""
        x, y = (
            np.asarray(physical[0], dtype=float),
            np.asarray(physical[1], dtype=float),
        )
        xi, eta = x / self.lengths[0], y / self.lengths[1]
        # a converged point stays as it is, so its value does not depend on the others
        active = np.ones(np.broadcast_shapes(x.shape, y.shape), dtype=bool)
        for _ in range(60):
            bump = self._bump(xi, eta)
            fx, fy = self.lengths[0] * (xi + bump), self.lengths[1] * (eta + bump)
            rx, ry = fx - x, fy - y
            jacobian = self.jacobian((xi, eta))
            det = jacobian[0, 0] * jacobian[1, 1] - jacobian[0, 1] * jacobian[1, 0]
            dxi = (jacobian[1, 1] * rx - jacobian[0, 1] * ry) / det
            deta = (-jacobian[1, 0] * rx + jacobian[0, 0] * ry) / det
            xi, eta = np.where(active, xi - dxi, xi), np.where(active, eta - deta, eta)
            active &= np.abs(dxi) + np.abs(deta) >= 1e-15
            if not active.any():
                break
        if self.ndim == 2:
            return xi, eta
        return xi, eta, physical[2]


class CoreDiscMap(CoordinateMap):
    r"""A disc of radius $R$ on one logical square, with a Cartesian core and no axis.

    The logical square $[0, 1]^2$ (axes $\xi, \eta$, and $z$ as the identity in 3D) is
    $u = 2\xi - 1$, $v = 2\eta - 1 \in [-1, 1]$. The core $|u|, |v| \le c$ is the square
    $[-a, a]^2$ by a scaling, so its cells are Cartesian and uniform. The frame around
    it is four blocks in a pinwheel, each a rotation by a quarter turn of the right block
    $u \in [c, 1]$, $v \in [-c, 1]$; the right block is the Coons patch of its four edges:
    the core's side (and the ray from the core's corner out to the circle at $45^\circ$)
    on the left, the ray from the other corner out to the circle at $-45^\circ$ at the
    bottom, and the circle itself on the top and the right (angle linear in the logical
    coordinate). Every kink of the map (the Jacobian jumps there) lies on one of the lines
    $u, v = \pm c$, which must be cell faces of the base lattice: with that, a finite-element
    solve is second order, as on a smooth map (a kink inside a cell makes it first order).

    $\det DF > 0$ inside, but vanishes at the four corners of the logical square: the
    boundary is a smooth circle there and the square's $90^\circ$ corner maps to $180^\circ$
    (as in the elliptic square-to-disc map). The hierarchy accepts that
    (``singular_corners``); the cells at the corners are degenerate.
    """

    singular_corners = True

    #: how far inside the square a corner is evaluated for the Jacobian (a fraction of the half width)
    corner_margin = 1e-3

    def __init__(
        self,
        ndim: int = 2,
        core: float = 1.0 / 3.0,
        half_side: float = 0.45,
        radius: float = 1.0,
    ) -> None:
        """The disc of ``radius`` whose core, ``core`` of the logical half width, is ``[-half_side, half_side]^2``."""
        if int(ndim) not in (2, 3):
            raise ValueError("the core-disc map is the 2D or the 3D one")
        if not 0.0 < core < 1.0:
            raise ValueError("the core's logical half width must be in (0, 1)")
        if not 0.0 < half_side < radius / np.sqrt(2.0):
            raise ValueError(
                "the square must lie inside the circle: 0 < half_side < radius / sqrt(2)"
            )
        self.ndim = int(ndim)
        self.core = float(core)
        self.half_side = float(half_side)
        self.radius = float(radius)
        self.periodic = (False,) * self.ndim
        # the logical positions of the kinks: the lines u, v = +-c of [0, 1]
        lines = ((1.0 - self.core) / 2.0, (1.0 + self.core) / 2.0)
        self.kinks = (lines, lines) + (() if self.ndim == 2 else ((),))

    def _right(self, u: Any, v: Any) -> tuple[Any, ...]:
        """The right block: the point and the derivatives along ``u`` and ``v``."""
        c, a, big = self.core, self.half_side, self.radius
        quarter = 0.25 * np.pi
        theta = quarter * c
        s = (u - c) / (1.0 - c)
        t = (v + c) / (1.0 + c)
        k = big / np.sqrt(2.0)
        # the edges and their derivatives along their own coordinate
        weight = np.clip((v - c) / (1.0 - c), 0.0, None)
        below = v <= c
        left_x = np.where(below, a, a + weight * (k - a))
        left_y = np.where(below, a * v / c, a + weight * (k - a))
        left_dx = np.where(below, 0.0, (k - a) / (1.0 - c))
        left_dy = np.where(below, a / c, (k - a) / (1.0 - c))
        wb = (u - c) / (1.0 - c)
        bottom_x, bottom_y = a + wb * (k - a), -a + wb * (a - k)
        bottom_dx, bottom_dy = (k - a) / (1.0 - c), (a - k) / (1.0 - c)
        phi_r = -quarter + (theta + quarter) * (v + c) / (1.0 + c)
        right_x, right_y = big * np.cos(phi_r), big * np.sin(phi_r)
        rate_r = (theta + quarter) / (1.0 + c)
        right_dx, right_dy = -right_y * rate_r, right_x * rate_r
        phi_t = quarter - quarter * (u - c)
        top_x, top_y = big * np.cos(phi_t), big * np.sin(phi_t)
        top_dx, top_dy = top_y * quarter, -top_x * quarter
        corners = (
            (a, -a),
            (k, -k),
            (k, k),
            (big * np.cos(theta), big * np.sin(theta)),
        )
        (c00x, c00y), (c10x, c10y), (c01x, c01y), (c11x, c11y) = (
            corners[0],
            corners[1],
            corners[2],
            corners[3],
        )
        bilinear_x = (
            (1 - s) * (1 - t) * c00x
            + s * (1 - t) * c10x
            + (1 - s) * t * c01x
            + s * t * c11x
        )
        bilinear_y = (
            (1 - s) * (1 - t) * c00y
            + s * (1 - t) * c10y
            + (1 - s) * t * c01y
            + s * t * c11y
        )
        sx = -(1 - t) * c00x + (1 - t) * c10x - t * c01x + t * c11x
        sy = -(1 - t) * c00y + (1 - t) * c10y - t * c01y + t * c11y
        tx = -(1 - s) * c00x - s * c10x + (1 - s) * c01x + s * c11x
        ty = -(1 - s) * c00y - s * c10y + (1 - s) * c01y + s * c11y
        x = (1 - s) * left_x + s * right_x + (1 - t) * bottom_x + t * top_x - bilinear_x
        y = (1 - s) * left_y + s * right_y + (1 - t) * bottom_y + t * top_y - bilinear_y
        fu_x = (right_x - left_x - sx) / (1 - c) + (1 - t) * bottom_dx + t * top_dx
        fu_y = (right_y - left_y - sy) / (1 - c) + (1 - t) * bottom_dy + t * top_dy
        fv_x = (1 - s) * left_dx + s * right_dx + (top_x - bottom_x - tx) / (1 + c)
        fv_y = (1 - s) * left_dy + s * right_dy + (top_y - bottom_y - ty) / (1 + c)
        return x, y, fu_x, fu_y, fv_x, fv_y

    def _in_plane(self, logical: tuple[Any, ...]) -> tuple[np.ndarray, ...]:
        """The in-plane point and Jacobian: ``x``, ``y`` and ``DF`` with respect to the logical axes."""
        xi = np.asarray(logical[0], dtype=float)
        eta = np.asarray(logical[1], dtype=float)
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        u = np.broadcast_to(2.0 * xi - 1.0, shape)
        v = np.broadcast_to(2.0 * eta - 1.0, shape)
        c = self.core
        x, y = np.zeros(shape), np.zeros(shape)
        jac = np.zeros((2, 2) + shape)
        inside = (np.abs(u) <= c) & (np.abs(v) <= c)
        scale = self.half_side / c
        x[inside], y[inside] = scale * u[inside], scale * v[inside]
        jac[0, 0][inside] = jac[1, 1][inside] = 2.0 * scale
        done = inside.copy()
        tolerance = 1e-12
        for quarter in range(4):
            cq, sq = np.cos(-quarter * 0.5 * np.pi), np.sin(-quarter * 0.5 * np.pi)
            ur, vr = cq * u - sq * v, sq * u + cq * v
            block = (
                ~done
                & (ur >= c - tolerance)
                & (ur <= 1.0 + tolerance)
                & (vr >= -c - tolerance)
                & (vr <= 1.0 + tolerance)
            )
            if not block.any():
                continue
            px, py, fux, fuy, fvx, fvy = self._right(ur[block], vr[block])
            back_c, back_s = cq, -sq
            x[block] = back_c * px - back_s * py
            y[block] = back_s * px + back_c * py
            right = np.array([[fux, fvx], [fuy, fvy]])
            rotate = np.array([[back_c, -back_s], [back_s, back_c]])
            forward = np.array([[cq, -sq], [sq, cq]])
            jac[:, :, block] = 2.0 * np.einsum(
                "ij,jk...,kl->il...", rotate, right, forward
            )
            done |= block
        return x, y, jac

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The point of the disc."""
        x, y, _ = self._in_plane(logical)
        return (x, y) if self.ndim == 2 else (x, y, logical[2])

    def _off_corners(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The points, the ones in a corner of the square moved ``corner_margin`` inside.

        ``DF`` is singular at the four corners, so its inverse (the metric of a lumped
        edge mass) is not defined there; a corner node is evaluated just inside, and
        every other point exactly.
        """
        x = np.asarray(logical[0], dtype=float)
        y = np.asarray(logical[1], dtype=float)
        edge = 0.5 * (1.0 - self.corner_margin)
        corner = (np.abs(x - 0.5) > edge) & (np.abs(y - 0.5) > edge)
        x = np.where(corner, 0.5 + np.clip(x - 0.5, -edge, edge), x)
        y = np.where(corner, 0.5 + np.clip(y - 0.5, -edge, edge), y)
        return (x, y, *logical[2:])

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        """``DF`` by the closed form of the Coons patch, rotated for each block."""
        _, _, in_plane = self._in_plane(self._off_corners(logical))
        if self.ndim == 2:
            return in_plane
        jacobian = np.zeros((3, 3) + in_plane.shape[2:])
        jacobian[:2, :2] = in_plane
        jacobian[2, 2] = 1.0
        return jacobian

    def det(self, logical: tuple[Any, ...]) -> np.ndarray:
        """The in-plane determinant (at the corner nodes: just inside, see ``jacobian``)."""
        _, _, jac = self._in_plane(self._off_corners(logical))
        return jac[0, 0] * jac[1, 1] - jac[0, 1] * jac[1, 0]

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The logical point of a physical one: Newton from the sector's guess.

        A point beyond the circle goes beyond the square, on the ray through the
        logical centre, so that it is found outside the domain. Every point is
        iterated by itself: its result does not depend on the others in the arrays.
        """
        x = np.asarray(physical[0], dtype=float)
        y = np.asarray(physical[1], dtype=float)
        a, big, c = self.half_side, self.radius, self.core
        theta = np.arctan2(y, x)
        sector = np.floor((theta + 0.25 * np.pi) / (0.5 * np.pi))
        angle = theta - sector * 0.5 * np.pi  # the angle in the right sector
        inner = a / np.cos(angle)
        radius = np.hypot(x, y)
        u = c + (1.0 - c) * np.clip((radius - inner) / (big - inner), 0.0, 1.0)
        v = np.clip(angle / (0.25 * np.pi), -1.0, 1.0)
        # Newton in the right block of the point's sector, restarted from a few other
        # guesses where it has not converged (near a corner det DF is small)
        ang = sector * 0.5 * np.pi
        cq, sq = np.cos(ang), np.sin(ang)
        target_x = np.cos(-ang) * x - np.sin(-ang) * y
        target_y = np.sin(-ang) * x + np.cos(-ang) * y
        # beyond the circle (more than round-off) the point of the circle is found first
        beyond = np.where(radius > big * (1.0 + 1e-12), radius / big, 1.0)
        target_x, target_y = target_x / beyond, target_y / beyond
        ur, vr = np.clip(u, c, 1.0), np.clip(v, -c, 1.0)
        best = None
        active = np.ones(np.shape(ur), dtype=bool)
        for scale in (1.0, 0.7, 0.4, 0.15):
            if best is not None:
                bad = best[2] > 1e-12
                if not bad.any():
                    break
                start_u = c + (1.0 - c) * scale * (0.5 + 0.5 * np.sign(ur))
                ur = np.where(bad, np.clip(start_u, c, 1.0), best[0])
                vr = np.where(bad, np.clip(vr * scale, -c, 1.0), best[1])
                active = np.array(bad)
            for _ in range(80):
                bx, by, fux, fuy, fvx, fvy = self._right(ur, vr)
                rx, ry = bx - target_x, by - target_y
                det = fux * fvy - fvx * fuy
                det = np.where(np.abs(det) < 1e-300, 1e-300, det)
                dur = (fvy * rx - fvx * ry) / det
                dvr = (-fuy * rx + fux * ry) / det
                ur = np.where(active, np.clip(ur - dur, c, 1.0), ur)
                vr = np.where(active, np.clip(vr - dvr, -c, 1.0), vr)
                active = active & (np.abs(dur) + np.abs(dvr) >= 1e-15)
                if not active.any():
                    break
            bx, by = self._right(ur, vr)[:2]
            error = np.hypot(bx - target_x, by - target_y)
            if best is None:
                best = (ur, vr, error)
            else:
                better = error < best[2]
                best = (
                    np.where(better, ur, best[0]),
                    np.where(better, vr, best[1]),
                    np.minimum(error, best[2]),
                )
        ur, vr = best[0], best[1]
        # the core: the point is in it when both coordinates are within the square
        in_core = (np.abs(x) <= a) & (np.abs(y) <= a)
        u_full = cq * ur - sq * vr
        v_full = sq * ur + cq * vr
        u_core, v_core = x * c / a, y * c / a
        u_full = np.where(in_core, u_core, u_full)
        v_full = np.where(in_core, v_core, v_full)
        # and then moved beyond the square by the same factor
        u_full, v_full = u_full * beyond, v_full * beyond
        # the turn back from the sector rounds: a point of the wall stays on it
        inside = beyond == 1.0
        u_full = np.where(inside, np.clip(u_full, -1.0, 1.0), u_full)
        v_full = np.where(inside, np.clip(v_full, -1.0, 1.0), v_full)
        xi, eta = 0.5 * (u_full + 1.0), 0.5 * (v_full + 1.0)
        return (xi, eta) if self.ndim == 2 else (xi, eta, physical[2])


def torus_jacobian(poloidal: np.ndarray, radius: Any, angle: Any) -> np.ndarray:
    r"""$DF$ of the torus $(R\cos\varphi, -R\sin\varphi, Z)$ over a map of the poloidal plane.

    ``poloidal`` is the 2D Jacobian of $(R, Z)$, ``(2, 2) + shape``, ``radius`` is $R$ and
    ``angle`` the toroidal angle $\varphi$, the third logical axis.
    """
    cosine, sine = np.cos(angle), np.sin(angle)
    shape = np.broadcast_shapes(poloidal.shape[2:], np.shape(radius), np.shape(angle))
    jacobian = np.zeros((3, 3) + shape)
    for axis in range(2):
        jacobian[0, axis] = poloidal[0, axis] * cosine
        jacobian[1, axis] = -poloidal[0, axis] * sine
        jacobian[2, axis] = poloidal[1, axis]
    jacobian[0, 2] = -radius * sine
    jacobian[1, 2] = -radius * cosine
    return jacobian


class TokamakMap(CoordinateMap):
    r"""A D-shaped tokamak cross-section on one logical square, without an axis singularity.

    A point $(p, q)$ of the unit disc of a `CoreDiscMap` goes to the poloidal plane by

    $$
    R = R_0 + a\,(p - \delta q^2), \qquad Z = \kappa a\, q,
    $$

    with the major radius $R_0$, the minor radius $a$, the elongation $\kappa$ and the
    triangularity $\delta$. The circle $(\cos\theta, \sin\theta)$ becomes the usual D: its
    top and bottom lie at $R = R_0 - \delta a$, $Z = \pm\kappa a$. It is Miller's boundary
    $R = R_0 + a\cos(\theta + \delta\sin\theta)$ to first order in $\delta$. The shaping has the
    constant determinant $\kappa a^2$ and an analytic inverse, for either sign of $\delta$.

    In 2D the physical axes are $(R, Z)$ and the measure is $dR\,dZ$: the weight $R$ of
    the torus is the caller's, as a coefficient of the solver. In 3D the third logical
    axis is the toroidal angle $\varphi$, periodic on $[0, 2\pi]$, and the map is the full torus

    $$
    F(\xi, \eta, \varphi) = (R\cos\varphi, -R\sin\varphi, Z),
    $$

    right-handed because $\varphi$ runs clockwise seen from above.

    The boundary of the domain is the D, but the logical lines inside do not follow
    flux surfaces, and the magnetic axis is an ordinary point of the core. The kinks and the four
    degenerate cells at the boundary are those of the `CoreDiscMap`: the lines of its core
    must be cell faces of the base lattice.
    """

    singular_corners = True

    def __init__(
        self,
        ndim: int = 2,
        major_radius: float = 3.0,
        minor_radius: float = 1.0,
        elongation: float = 1.7,
        triangularity: float = 0.33,
        core: float = 1.0 / 3.0,
        half_side: float = 0.45,
    ) -> None:
        """The D of the given shape; ``core`` and ``half_side`` are those of the unit disc."""
        if int(ndim) not in (2, 3):
            raise ValueError("the tokamak map is the 2D or the 3D one")
        if not minor_radius > 0.0 or not elongation > 0.0:
            raise ValueError("the minor radius and the elongation must be positive")
        if not -1.0 < triangularity < 1.0:
            raise ValueError("the triangularity must be in (-1, 1)")
        # the innermost point of the boundary: cos(theta) - delta sin(theta)^2 is
        # smallest at theta = pi, or off the midplane for delta > 1/2
        reach = 1.0
        if triangularity > 0.5:
            reach = triangularity + 0.25 / triangularity
        if not major_radius > reach * minor_radius:
            raise ValueError("the cross-section must not reach the axis R = 0")
        self.ndim = int(ndim)
        self.major_radius = float(major_radius)
        self.minor_radius = float(minor_radius)
        self.elongation = float(elongation)
        self.triangularity = float(triangularity)
        self._disc = CoreDiscMap(2, core=core, half_side=half_side)
        self.core = self._disc.core
        self.half_side = self._disc.half_side
        self.periodic = (False, False) + ((True,) if self.ndim == 3 else ())
        self.kinks = self._disc.kinks + (((),) if self.ndim == 3 else ())

    def _shape(self, p: Any, q: Any) -> tuple[Any, Any]:
        """The point $(R, Z)$ of a point of the unit disc."""
        a = self.minor_radius
        return (
            self.major_radius + a * (p - self.triangularity * q * q),
            self.elongation * a * q,
        )

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        r"""$(R, Z)$ in 2D, $(R\cos\varphi, -R\sin\varphi, Z)$ in 3D."""
        radius, height = self._shape(*self._disc.physical(tuple(logical[:2])))
        if self.ndim == 2:
            return radius, height
        angle = logical[2]
        x = radius * np.cos(angle)
        return x, -radius * np.sin(angle), np.broadcast_to(height, np.shape(x))

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        """The disc's Jacobian times that of the shaping (and of the rotation in 3D)."""
        in_plane = tuple(logical[:2])
        p, q = self._disc.physical(in_plane)
        disc = self._disc.jacobian(in_plane)
        a = self.minor_radius
        poloidal = np.stack(
            [
                a * (disc[0] - 2.0 * self.triangularity * q * disc[1]),
                self.elongation * a * disc[1],
            ]
        )
        if self.ndim == 2:
            return poloidal
        radius, _ = self._shape(p, q)
        return torus_jacobian(poloidal, radius, logical[2])

    def det(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$\kappa a^2$ times the disc's determinant, and times $R$ in 3D."""
        in_plane = tuple(logical[:2])
        determinant = self.elongation * self.minor_radius**2 * self._disc.det(in_plane)
        if self.ndim == 2:
            return determinant
        radius, _ = self._shape(*self._disc.physical(in_plane))
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        return np.broadcast_to(determinant * radius, shape)

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The logical point: the shaping inverted analytically, then the disc's inverse."""
        if self.ndim == 2:
            radius, height = physical[0], physical[1]
        else:
            radius, height = np.hypot(physical[0], physical[1]), physical[2]
        q = np.asarray(height, dtype=float) / (self.elongation * self.minor_radius)
        p = (radius - self.major_radius) / self.minor_radius
        p = p + self.triangularity * q * q
        logical = self._disc.inverse((p, q))
        if self.ndim == 2:
            return logical
        angle = np.mod(np.arctan2(-np.asarray(physical[1]), physical[0]), 2.0 * np.pi)
        return (*logical, angle)


class SquareRingMap(CoordinateMap):
    r"""A ring between two squares whose middle line is a circle, to join Cartesian meshes.

    The logical coordinates are $s \in [0, 2]$ outwards and $t \in [0, 4]$ around, one unit
    of $t$ per side of the squares, from the corner at $-45^\circ$ counterclockwise. The line
    $s = 0$ is the square of half side $a$, $s = 1$ the circle of radius $r$ and $s = 2$ the
    square of half side $b$, with straight lines between them. On the right side, with
    $u = 2t - 1$:

    $$
    F = (1 - w)\,r\,\Big(\cos\frac{\pi u}{4}, \sin\frac{\pi u}{4}\Big) + w\,L\,(1, u), \qquad
    (w, L) = \begin{cases} (1 - s, a) & s \le 1 \\ (s - 1, b) & s \ge 1, \end{cases}
    $$

    and the other three sides follow by quarter turns. Cells uniform in $t$ put equally
    spaced nodes on both squares, where they coincide with those of Cartesian meshes
    inside and outside (`JoinedPoisson`). The ring needs no axis. The Jacobian jumps at $s = 1$
    and on the diagonals (integer $t$), which must be cell faces of the base lattice (``kinks``).
    """

    def __init__(
        self,
        ndim: int = 2,
        inner: float = 0.5,
        radius: float = 0.8,
        outer: float = 1.0,
        center: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        """The ring between the squares of half sides ``inner`` and ``outer`` around ``center``."""
        if int(ndim) != 2:
            raise ValueError("the square-ring map is a 2D one")
        if not np.isfinite([outer, *center]).all():
            raise ValueError("the outer half side and the center must be finite")
        if not 0.0 < np.sqrt(2.0) * inner < radius < outer:
            raise ValueError(
                "the circle must lie between the squares: "
                "0 < sqrt(2) inner < radius < outer"
            )
        self.ndim = 2
        self.inner = float(inner)
        self.radius = float(radius)
        self.outer = float(outer)
        self.center = (float(center[0]), float(center[1]))
        self.periodic = (False, True)
        self.kinks = ((1.0,), (1.0, 2.0, 3.0))

    @staticmethod
    def _turn(side: np.ndarray, x: Any, y: Any) -> tuple[Any, Any]:
        """The vector turned by ``side`` quarter turns (exactly: no sine of a multiple of pi)."""
        cosine = np.array([1.0, 0.0, -1.0, 0.0])[side]
        sine = np.array([0.0, 1.0, 0.0, -1.0])[side]
        return cosine * x - sine * y, sine * x + cosine * y

    def _parts(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The side, the weight and half side of the square, its slope, and ``u``."""
        s, t = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in logical))
        around = np.mod(t, 4.0)
        side = np.minimum(np.floor(around).astype(int), 3)
        inside = s <= 1.0
        weight = np.where(inside, 1.0 - s, s - 1.0)
        half = np.where(inside, self.inner, self.outer)
        return (
            side,
            weight,
            half,
            np.where(inside, -1.0, 1.0),
            2.0 * (around - side) - 1.0,
        )

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The blend of the circle and the square."""
        side, weight, half, _, u = self._parts(logical)
        arc = (1.0 - weight) * self.radius
        x = arc * np.cos(np.pi / 4.0 * u) + weight * half
        y = arc * np.sin(np.pi / 4.0 * u) + weight * half * u
        x, y = self._turn(side, x, y)
        return self.center[0] + x, self.center[1] + y

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        """Outwards from the circle to the square (or back), and along both."""
        side, weight, half, slope, u = self._parts(logical)
        cosine, sine = np.cos(np.pi / 4.0 * u), np.sin(np.pi / 4.0 * u)
        out = self._turn(
            side,
            slope * (half - self.radius * cosine),
            slope * (half * u - self.radius * sine),
        )
        arc = (1.0 - weight) * self.radius * np.pi / 2.0
        along = self._turn(side, -arc * sine, arc * cosine + 2.0 * weight * half)
        return np.stack([np.stack([out[0], along[0]]), np.stack([out[1], along[1]])])

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The logical point, from one scalar equation for ``u`` on the point's side.

        For a given ``u`` the abscissa fixes the weight, and the error of the
        ordinate changes sign between the two diagonals: bisection cannot fail.
        A point inside the inner square gets ``s < 0``, one outside the outer ``s > 2``.
        """
        x, y = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in physical))
        x, y = x - self.center[0], y - self.center[1]
        side = np.where(
            np.abs(x) >= np.abs(y), np.where(x >= 0.0, 0, 2), np.where(y >= 0.0, 1, 3)
        )
        inside = np.hypot(x, y) <= self.radius
        half = np.where(inside, self.inner, self.outer)
        x, y = self._turn((4 - side) % 4, x, y)
        low, high = np.full(x.shape, -1.0), np.ones(x.shape)
        for _ in range(54):  # down to the spacing of the doubles
            u = 0.5 * (low + high)
            cosine, sine = np.cos(np.pi / 4.0 * u), np.sin(np.pi / 4.0 * u)
            weight = (x - self.radius * cosine) / (half - self.radius * cosine)
            above = (1.0 - weight) * self.radius * sine + weight * half * u > y
            low, high = np.where(above, low, u), np.where(above, u, high)
        u = 0.5 * (low + high)
        cosine = np.cos(np.pi / 4.0 * u)
        weight = (x - self.radius * cosine) / (half - self.radius * cosine)
        return (
            np.where(inside, 1.0 - weight, 1.0 + weight),
            np.mod(side + 0.5 * (u + 1.0), 4.0),
        )


#: The maps a hierarchy accepts by name.
MAPS = {
    "identity": IdentityMap,
    "annulus": AnnulusMap,
    "colella": ColellaMap,
    "core_disc": CoreDiscMap,
    "tokamak": TokamakMap,
    "square_ring": SquareRingMap,
}


def quadrature(order: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Gauss–Legendre points on ``[0, 1]`` and their weights.

    ``order`` points integrate polynomials of degree ``2 order - 1`` exactly;
    three points per axis are enough for the annulus, whose Jacobian is linear
    in the radius.
    """
    if int(order) != order or order < 1:
        raise ValueError("the quadrature order must be a positive integer")
    points, weights = np.polynomial.legendre.leggauss(int(order))
    return 0.5 * (points + 1.0), 0.5 * weights


def cell_measures(
    mapping: CoordinateMap,
    lower: tuple[Any, ...],
    span: tuple[Any, ...],
    order: int = 3,
) -> np.ndarray:
    r"""$\int \det DF\, d\xi$ over logical cells: ``lower`` and ``span`` per axis.

    ``lower`` and ``span`` hold one array per logical axis, broadcastable against
    each other; the result has their common shape. The integral is the physical
    volume of the mapped cell.
    """
    xi, weights = quadrature(order)
    lower = tuple(np.asarray(value, dtype=float) for value in lower)
    span = tuple(np.asarray(value, dtype=float) for value in span)
    shape = np.broadcast_shapes(
        *(np.shape(value) for value in lower),
        *(np.shape(value) for value in span),
    )
    logical = np.ones(shape)
    for axis in range(mapping.ndim):
        logical = logical * span[axis]
    volume = np.zeros(shape)
    for index in np.ndindex(*(xi.size,) * mapping.ndim):
        points = tuple(
            lower[axis] + span[axis] * xi[index[axis]] for axis in range(mapping.ndim)
        )
        weight = float(np.prod([weights[i] for i in index]))
        volume += weight * mapping.det(points) * logical
    return volume


def face_measures(
    mapping: CoordinateMap,
    axis: int,
    position: tuple[Any, ...],
    span: tuple[Any, ...],
    order: int = 3,
) -> np.ndarray:
    r"""$\int \sqrt{\det G\, G^{-1}_{aa}}\, d\xi_\perp$ over logical faces.

    ``position`` is the logical position of the face along ``axis`` (an array per
    axis, broadcastable), ``span`` the logical extents of the face along the
    other axes. The result is the physical area of the mapped face.
    """
    xi, weights = quadrature(order)
    position = tuple(np.asarray(value, dtype=float) for value in position)
    span = tuple(np.asarray(value, dtype=float) for value in span)
    others = [other for other in range(mapping.ndim) if other != axis]
    shape = np.broadcast_shapes(
        *(np.shape(value) for value in position),
        *(np.shape(span[other]) for other in others),
    )
    logical = np.ones(shape)
    for other in others:
        logical = logical * span[other]
    area = np.zeros(shape)
    for index in np.ndindex(*(xi.size,) * len(others)):
        points = list(position)
        for k, other in enumerate(others):
            points[other] = position[other] + span[other] * xi[index[k]]
        points = tuple(points)
        determinant = mapping.det(points)
        inverse = mapping.inverse_metric(points)
        jacobian = determinant * np.sqrt(inverse[axis, axis])
        weight = float(np.prod([weights[i] for i in index]))
        area += weight * jacobian * logical
    return area


def map_of(value: Any, ndim: int) -> CoordinateMap | None:
    """The map given by ``value``: ``None``, a `CoordinateMap`, or its name."""
    if value is None:
        return None
    if isinstance(value, str):
        if value not in MAPS:
            raise ValueError(f"map must be one of {sorted(MAPS)}, got {value!r}")
        value = MAPS[value](ndim)
    if not isinstance(value, CoordinateMap):
        raise ValueError(f"map must be a CoordinateMap, got {type(value).__name__}")
    for name in ("physical", "jacobian", "inverse"):
        if not callable(getattr(value, name, None)):
            raise ValueError(f"the map must provide {name}()")
    if value.ndim != ndim:
        raise ValueError(
            f"a {ndim}D hierarchy needs a {ndim}D map, got a {value.ndim}D one"
        )
    return value
