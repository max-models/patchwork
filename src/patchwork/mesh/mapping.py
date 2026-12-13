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


#: The maps a hierarchy accepts by name.
MAPS = {"identity": IdentityMap, "annulus": AnnulusMap}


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
