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
        for _ in range(60):
            bump = self._bump(xi, eta)
            fx, fy = self.lengths[0] * (xi + bump), self.lengths[1] * (eta + bump)
            rx, ry = fx - x, fy - y
            jacobian = self.jacobian((xi, eta))
            det = jacobian[0, 0] * jacobian[1, 1] - jacobian[0, 1] * jacobian[1, 0]
            dxi = (jacobian[1, 1] * rx - jacobian[0, 1] * ry) / det
            deta = (-jacobian[1, 0] * rx + jacobian[0, 0] * ry) / det
            xi, eta = xi - dxi, eta - deta
            if np.all(np.abs(dxi) + np.abs(deta) < 1e-15):
                break
        if self.ndim == 2:
            return xi, eta
        return xi, eta, physical[2]


class SquareRingMap(CoordinateMap):
    r"""The ring between a square and a circle: the axis-free part around a Cartesian core.

    A Cartesian core $[-a, a]^2$ takes the place of the axis, and this map covers
    the rest of the disc of radius $R$. The logical axes are $(\xi, \eta)$ in 2D
    and $(\xi, \eta, z)$ in 3D: $\xi \in [0, 1]$ runs from the square to the
    circle and $\eta \in [0, 1)$ once around, counterclockwise from the corner
    $(a, -a)$, periodic. With $P(\eta)$ the point of the square's perimeter at
    the fraction $\eta$ of its length ($8a$) and $C(\eta) = R(\cos\theta,
    \sin\theta)$, $\theta = 2\pi\eta - \pi/4$, the circle point in the direction
    of the square's point at the corners,

    $$
    F(\xi, \eta) = (1 - \xi)\, P(\eta) + \xi\, C(\eta).
    $$

    The map is smooth on each quarter $\eta \in [k/4, (k+1)/4]$ and has a kink at the
    corners of the square, so the angular cell count must be a multiple of four
    (the Jacobian is then smooth inside every cell). With $4n$ angular cells the nodes
    at $\xi = 0$ are the $4n$ boundary nodes of an $n \times n$ core, so the two blocks
    meet conformingly. $\det DF > 0$ needs $a < R/\sqrt 2$ (the circle outside
    the square). The inverse is Newton's method on the quarter the point lies in.
    """

    def __init__(
        self, ndim: int = 2, half_side: float = 0.45, radius: float = 1.0
    ) -> None:
        """The ring around the square of half side ``half_side`` inside ``radius``."""
        if int(ndim) not in (2, 3):
            raise ValueError("the square-ring map is the 2D or the 3D one")
        if not 0.0 < half_side < radius / np.sqrt(2.0):
            raise ValueError(
                "the square must lie inside the circle: 0 < half_side < radius / sqrt(2)"
            )
        self.ndim = int(ndim)
        self.half_side = float(half_side)
        self.radius = float(radius)
        self.periodic = (False, True) + ((False,) if self.ndim == 3 else ())

    def _square(self, quarter: Any, eta: Any) -> tuple[Any, Any, Any, Any]:
        """The square's point and its derivative along eta, on the given quarter.

        The quarter's line is extended beyond its ends, which the Newton inverse
        uses to stay on one smooth piece.
        """
        a = self.half_side
        u = 4.0 * eta - quarter
        zero = np.zeros_like(u)
        conditions = [quarter == 0, quarter == 1, quarter == 2]
        # right side (up), top (left), left (down), bottom (right)
        px = np.select(
            conditions, [a + zero, a - 2.0 * a * u, -a + zero], -a + 2.0 * a * u
        )
        py = np.select(
            conditions, [-a + 2.0 * a * u, a + zero, a - 2.0 * a * u], -a + zero
        )
        dpx = np.select(conditions, [zero, -8.0 * a + zero, zero], 8.0 * a + zero)
        dpy = np.select(conditions, [8.0 * a + zero, zero, -8.0 * a + zero], zero)
        return px, py, dpx, dpy

    def _terms(self, xi: Any, eta: Any, quarter: Any = None) -> tuple[Any, ...]:
        eta = np.asarray(eta, dtype=float)
        xi = np.asarray(xi, dtype=float)
        if quarter is None:
            eta = eta - np.floor(eta)
            quarter = np.minimum(np.floor(4.0 * eta), 3.0)
        px, py, dpx, dpy = self._square(quarter, eta)
        theta = 2.0 * np.pi * eta - 0.25 * np.pi
        cx, cy = self.radius * np.cos(theta), self.radius * np.sin(theta)
        return xi, px, py, dpx, dpy, cx, cy, -2.0 * np.pi * cy, 2.0 * np.pi * cx

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The point ``(1 - xi) P(eta) + xi C(eta)``."""
        xi, px, py, _, _, cx, cy, _, _ = self._terms(logical[0], logical[1])
        x = (1.0 - xi) * px + xi * cx
        y = (1.0 - xi) * py + xi * cy
        if self.ndim == 2:
            return x, y
        return x, y, logical[2]

    def _jacobian_of(
        self, terms: tuple[Any, ...], logical: tuple[Any, ...]
    ) -> np.ndarray:
        xi, px, py, dpx, dpy, cx, cy, dcx, dcy = terms
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        jacobian = np.zeros((self.ndim, self.ndim) + shape)
        jacobian[0, 0] = cx - px
        jacobian[1, 0] = cy - py
        jacobian[0, 1] = (1.0 - xi) * dpx + xi * dcx
        jacobian[1, 1] = (1.0 - xi) * dpy + xi * dcy
        if self.ndim == 3:
            jacobian[2, 2] = 1.0
        return jacobian

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        """The columns ``C - P`` and ``(1 - xi) P' + xi C'`` (and 1 along z)."""
        return self._jacobian_of(self._terms(logical[0], logical[1]), logical)

    def det(self, logical: tuple[Any, ...]) -> np.ndarray:
        """The determinant of the in-plane Jacobian."""
        jacobian = self.jacobian(logical)
        return jacobian[0, 0] * jacobian[1, 1] - jacobian[0, 1] * jacobian[1, 0]

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The logical point of a physical one: Newton on the quarter of its angle."""
        x = np.asarray(physical[0], dtype=float)
        y = np.asarray(physical[1], dtype=float)
        theta = np.arctan2(y, x)
        eta = np.mod(theta + 0.25 * np.pi, 2.0 * np.pi) / (2.0 * np.pi)
        quarter = np.minimum(np.floor(4.0 * eta), 3.0)
        inner = self.half_side / np.maximum(
            np.abs(np.cos(theta)), np.abs(np.sin(theta))
        )
        xi = (np.hypot(x, y) - inner) / (self.radius - inner)
        for _ in range(60):
            terms = self._terms(xi, eta, quarter)
            px, py, cx, cy = terms[1], terms[2], terms[5], terms[6]
            rx = (1.0 - xi) * px + xi * cx - x
            ry = (1.0 - xi) * py + xi * cy - y
            jac = self._jacobian_of(terms, (xi, eta))
            det = jac[0, 0] * jac[1, 1] - jac[0, 1] * jac[1, 0]
            dxi = (jac[1, 1] * rx - jac[0, 1] * ry) / det
            deta = (-jac[1, 0] * rx + jac[0, 0] * ry) / det
            xi, eta = xi - dxi, eta - deta
            if np.all(np.abs(dxi) + np.abs(deta) < 1e-15):
                break
        eta = eta - np.floor(eta)
        if self.ndim == 2:
            return xi, eta
        return xi, eta, physical[2]

    def quality(self, radial_cells: int, core_cells: int) -> dict[str, float]:
        """Cell quality of a ring of ``radial_cells`` by ``4 core_cells`` cells.

        ``min_det_ratio`` is the smallest cell area over the mean cell area, and
        ``max_angle`` the largest interior angle of a cell, in degrees. The cells
        at the corners of the square are the most skewed.
        """
        xi = np.linspace(0.0, 1.0, int(radial_cells) + 1)
        eta = np.arange(4 * int(core_cells) + 1) / (4.0 * int(core_cells))
        grid = np.meshgrid(xi, eta, indexing="ij")
        x, y = self.physical((grid[0], grid[1]))[:2]
        px = np.stack([x[:-1, :-1], x[1:, :-1], x[1:, 1:], x[:-1, 1:]])
        py = np.stack([y[:-1, :-1], y[1:, :-1], y[1:, 1:], y[:-1, 1:]])
        area = 0.5 * np.abs(
            sum(px[k] * py[(k + 1) % 4] - px[(k + 1) % 4] * py[k] for k in range(4))
        )
        widest = 0.0
        for k in range(4):
            ux, uy = px[k - 1] - px[k], py[k - 1] - py[k]
            vx, vy = px[(k + 1) % 4] - px[k], py[(k + 1) % 4] - py[k]
            cosine = (ux * vx + uy * vy) / np.hypot(ux, uy) / np.hypot(vx, vy)
            widest = max(widest, float(np.degrees(np.arccos(np.min(cosine)))))
        return {
            "min_det_ratio": float(np.min(area) / np.mean(area)),
            "max_angle": widest,
        }


#: The maps a hierarchy accepts by name.
MAPS = {
    "identity": IdentityMap,
    "annulus": AnnulusMap,
    "colella": ColellaMap,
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
