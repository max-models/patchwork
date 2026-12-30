"""The contract every coordinate map keeps: declared geometry, F, DF and inverse.

The same checks run on the analytic maps, the flux-surface and polar-spline
maps, the generic table map and a user map that gives only ``physical``.
"""

from __future__ import annotations

import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    AnnulusMap,
    ColellaMap,
    CoordinateMap,
    CoreDiscMap,
    Extruded,
    FluxSurfaceMap,
    FluxSurfaceTorus,
    IdentityMap,
    MillerMap,
    PolarSplineMap,
    Shaped,
    SquareRingMap,
    TableMap,
    TokamakMap,
    Torus,
)

TURN = 2.0 * np.pi


class DShapedRing(CoordinateMap):
    """A user map that gives only its physical formula: a ring with a D-shaped outer wall."""

    ndim = 2
    bounds = ((0.3, 1.0), (0.0, TURN))
    periodic = (False, True)

    def physical(self, logical):
        r, theta = logical
        return (
            3.0 + r * np.cos(theta + 0.4 * r * np.sin(theta)),
            1.6 * r * np.sin(theta),
        )


class Kinked(CoordinateMap):
    """A map whose Jacobian jumps across the kink ``y = 0.5``."""

    ndim = 2
    bounds = ((0.0, 1.0), (0.0, 1.0))
    periodic = (False, False)
    kinks = ((), (0.5,))

    def physical(self, logical):
        x, y = logical
        return x + 0.2 * y, np.where(y <= 0.5, y, 0.5 + 2.0 * (y - 0.5))


def flux_map(ndim: int = 2) -> CoordinateMap:
    """Circular flux surfaces around R = 3 with a small hole at s = 0.2."""
    labels = np.linspace(0.2, 1.0, 8)
    angles = TURN * np.arange(16) / 16
    radius = 3.0 + labels[:, None] * np.cos(angles)
    height = 0.8 * labels[:, None] * np.sin(angles)
    plane = FluxSurfaceMap(labels, radius, height)
    return plane if ndim == 2 else FluxSurfaceTorus(plane)


def every_map():
    """One of every map, for the contract test."""
    return [
        pytest.param(IdentityMap(2), id="identity-2d"),
        pytest.param(IdentityMap(3), id="identity-3d"),
        pytest.param(AnnulusMap(2), id="annulus-2d"),
        pytest.param(AnnulusMap(3), id="annulus-3d"),
        pytest.param(ColellaMap(2), id="colella-2d"),
        pytest.param(ColellaMap(3), id="colella-3d"),
        pytest.param(CoreDiscMap(2), id="core-disc-2d"),
        pytest.param(CoreDiscMap(3), id="core-disc-3d"),
        pytest.param(TokamakMap(2), id="tokamak-2d"),
        pytest.param(TokamakMap(3), id="tokamak-3d"),
        pytest.param(MillerMap(2), id="miller-2d"),
        pytest.param(MillerMap(3), id="miller-3d"),
        pytest.param(
            MillerMap(2, major_radius=1.7, minor_radius=0.5, inner=0.3),
            id="miller-ring-2d",
        ),
        pytest.param(Extruded(CoreDiscMap(2)), id="extruded-core-disc"),
        pytest.param(
            Shaped(CoreDiscMap(2), major_radius=1.7, minor_radius=0.5),
            id="shaped-core-disc",
        ),
        pytest.param(
            Torus(
                Shaped(
                    CoreDiscMap(2),
                    major_radius=1.7,
                    minor_radius=0.5,
                    elongation=1.6,
                    triangularity=0.4,
                )
            ),
            id="torus-shaped-core-disc",
        ),
        pytest.param(Torus(ColellaMap(2)), id="torus-colella"),
        pytest.param(SquareRingMap(), id="square-ring"),
        pytest.param(PolarSplineMap(8), id="polar-spline-2d"),
        pytest.param(
            Torus(PolarSplineMap(8, major_radius=3.0)),
            id="polar-spline-torus",
        ),
        pytest.param(
            Extruded(PolarSplineMap(8, minor_radius=0.7, major_radius=3.0)),
            id="polar-spline-column",
        ),
        pytest.param(flux_map(2), id="flux-surface-2d"),
        pytest.param(flux_map(3), id="flux-surface-3d"),
        pytest.param(DShapedRing(), id="user-derived"),
        pytest.param(TableMap(AnnulusMap(2), cells=(32, 64)), id="table-annulus"),
        pytest.param(TableMap(DShapedRing(), cells=(32, 64)), id="table-derived"),
    ]


def interior_points(mapping, count=100):
    """Random points in the logical box, away from bounds, kinks and the singular axis."""
    rng = np.random.default_rng(7)
    bounds = mapping.bounds
    kinks = mapping.kinks
    fractions = rng.uniform(0.08, 0.92, (mapping.ndim, count))
    fractions[0] = rng.uniform(0.15, 0.85, count)
    points = [
        bounds[axis][0] + (bounds[axis][1] - bounds[axis][0]) * fractions[axis]
        for axis in range(mapping.ndim)
    ]
    for axis, _lines in enumerate(kinks):
        span = bounds[axis][1] - bounds[axis][0]
        if _lines:
            distance = np.min(
                np.abs(points[axis][:, None] - np.asarray(_lines)[None, :]),
                axis=1,
            )
            keep = distance > 2.0e-3 * span
            points = [values[keep] for values in points]
    return tuple(points)


def round_trip_difference(mapping, logical, back):
    """The difference between logical and inverted points, modulo the period."""
    difference = []
    for axis in range(mapping.ndim):
        delta = np.asarray(back[axis], dtype=float) - np.asarray(
            logical[axis], dtype=float
        )
        if mapping.periodic[axis]:
            lower, upper = mapping.bounds[axis]
            period = upper - lower
            delta = (delta + 0.5 * period) % period - 0.5 * period
        difference.append(delta)
    return np.stack(difference)


@pytest.mark.parametrize("mapping", every_map())
def test_the_contract_of_every_map(mapping) -> None:
    """Declared geometry, F, DF, det, metric and inverse, scalar and vectorized."""
    ndim = mapping.ndim
    bounds = mapping.bounds
    assert len(bounds) == ndim
    assert all(
        len(pair) == 2 and np.isfinite(pair).all() and pair[1] > pair[0]
        for pair in bounds
    )
    assert len(mapping.periodic) == ndim and all(
        isinstance(flag, (bool, np.bool_)) for flag in mapping.periodic
    )
    kinks = mapping.kinks or ((),) * ndim
    assert len(kinks) == ndim
    for axis, lines in enumerate(kinks):
        lower, upper = bounds[axis]
        assert all(lower <= line <= upper for line in lines)
    assert isinstance(mapping.singular_corners, (bool, np.bool_))

    # A scalar point works for every map, and all shapes agree with it.
    scalar = tuple(
        bounds[axis][0] + 0.37 * (bounds[axis][1] - bounds[axis][0])
        for axis in range(ndim)
    )
    # keep the point away from a kink
    for axis, lines in enumerate(kinks):
        if lines:
            span = bounds[axis][1] - bounds[axis][0]
            candidate = scalar[axis]
            if np.min(np.abs(np.asarray(lines) - candidate)) < 0.02 * span:
                candidate = bounds[axis][0] + 0.61 * span
            assert np.min(np.abs(np.asarray(lines) - candidate)) >= 0.0
            scalar = (*scalar[:axis], candidate, *scalar[axis + 1 :])
    point_scalar = mapping.physical(scalar)
    for values in point_scalar:
        assert np.shape(values) == ()
    jacobian_scalar = mapping.jacobian(scalar)
    assert jacobian_scalar.shape == (ndim, ndim)
    assert np.linalg.det(jacobian_scalar) > 0.0
    assert np.shape(mapping.det(scalar)) == ()
    assert np.shape(mapping.inverse_jacobian(scalar)) == (ndim, ndim)
    assert np.shape(mapping.metric(scalar)) == (ndim, ndim)
    assert np.shape(mapping.inverse_metric(scalar)) == (ndim, ndim)
    assert np.shape(mapping.cofactor(scalar)) == (ndim, ndim)
    back_scalar = mapping.inverse(point_scalar)
    difference = round_trip_difference(
        mapping,
        tuple(np.asarray(value)[()] for value in scalar),
        tuple(np.asarray(value) for value in back_scalar),
    )
    np.testing.assert_allclose(difference, 0.0, atol=1e-7)

    points = interior_points(mapping)
    count = points[0].size
    assert count >= 20
    physical = mapping.physical(points)
    assert len(physical) == ndim
    for values in physical:
        assert np.shape(values) == (count,)
        assert np.isfinite(values).all()
    jacobian = mapping.jacobian(points)
    assert jacobian.shape == (ndim, ndim, count)
    determinant = mapping.det(points)
    assert determinant.shape == (count,)
    assert np.all(determinant > 0.0)
    moved = np.moveaxis(jacobian, (0, 1), (-2, -1))
    np.testing.assert_allclose(determinant, np.linalg.det(moved), rtol=1e-9, atol=1e-11)
    inverse = mapping.inverse_jacobian(points)
    assert inverse.shape == (ndim, ndim, count)
    product_jacobian = np.einsum("ij...,jk...->ik...", jacobian, inverse)
    identity = np.broadcast_to(np.eye(ndim)[:, :, None], (ndim, ndim, count))
    np.testing.assert_allclose(product_jacobian, identity, atol=1e-9)
    metric = mapping.metric(points)
    assert metric.shape == (ndim, ndim, count)
    inverse_metric = mapping.inverse_metric(points)
    product_metric = np.einsum("ij...,jk...->ik...", metric, inverse_metric)
    np.testing.assert_allclose(product_metric, identity, atol=1e-8)
    cofactor = mapping.cofactor(points)
    np.testing.assert_allclose(
        cofactor,
        determinant[None, None, :] * np.swapaxes(inverse, 0, 1),
        atol=1e-9,
    )
    back = mapping.inverse(physical)
    assert len(back) == ndim
    np.testing.assert_allclose(
        round_trip_difference(mapping, points, back), 0.0, atol=1e-7
    )


@pytest.mark.parametrize(
    ("mapping", "shape"),
    [
        (pytest.param(IdentityMap(2), (4, 4), id="identity")),
        (pytest.param(AnnulusMap(2), (4, 8), id="annulus")),
        (pytest.param(ColellaMap(2), (4, 4), id="colella")),
        (pytest.param(CoreDiscMap(2), (12, 12), id="core-disc")),
        (pytest.param(TokamakMap(2), (12, 12), id="tokamak")),
        (pytest.param(MillerMap(2), (8, 16), id="miller")),
        (pytest.param(SquareRingMap(), (8, 64), id="square-ring")),
        (pytest.param(flux_map(2), (8, 16), id="flux-surface")),
        (pytest.param(DShapedRing(), (4, 8), id="user-derived")),
        (
            pytest.param(
                TableMap(AnnulusMap(2), cells=(32, 64)),
                (4, 8),
                id="table-annulus",
            )
        ),
    ],
)
def test_the_hierarchy_takes_the_bounds_and_periodic_axes_of_the_map(
    mapping, shape
) -> None:
    mesh = AMRHierarchy(shape, map=mapping)
    assert mesh.bounds == tuple(tuple(pair) for pair in mapping.bounds)
    assert mesh.periodic == tuple(bool(flag) for flag in mapping.periodic)


def test_the_derived_jacobian_respects_a_kink_and_the_inverse_works() -> None:
    mapping = Kinked()
    below = mapping.jacobian((np.array([0.3]), np.array([0.49])))
    above = mapping.jacobian((np.array([0.3]), np.array([0.51])))
    np.testing.assert_allclose(below[:, 1, 0], [0.2, 1.0], atol=1e-10)
    np.testing.assert_allclose(above[:, 1, 0], [0.2, 2.0], atol=1e-10)
    # exactly on the kink the stencil takes the interval above it
    on = mapping.jacobian((np.array([0.3]), np.array([0.5])))
    np.testing.assert_allclose(on[:, 1, 0], [0.2, 2.0], atol=1e-8)
    points = (np.array([0.2, 0.7]), np.array([0.25, 0.8]))
    back = mapping.inverse(mapping.physical(points))
    np.testing.assert_allclose(np.stack(back), np.stack(points), atol=1e-12)


def test_the_derived_inverse_reports_a_failure_and_freezes_points() -> None:
    mapping = DShapedRing()
    points = interior_points(mapping, 30)
    physical = mapping.physical(points)
    together = mapping.inverse(physical)
    alone = [mapping.inverse(tuple(value[i] for value in physical)) for i in range(30)]
    for axis in range(2):
        expected = np.array([value[axis] for value in alone])
        np.testing.assert_array_equal(together[axis], expected)
    mapping.max_newton_steps = 1
    with pytest.raises(RuntimeError, match="did not converge"):
        mapping.inverse(physical)


def test_a_map_that_forgets_physical_is_refused() -> None:
    class NoPhysical(CoordinateMap):
        ndim = 2
        periodic = (False, False)

    with pytest.raises(ValueError, match="must provide"):
        AMRHierarchy((4, 4), map=NoPhysical())
