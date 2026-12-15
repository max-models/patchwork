"""Coordinate maps: the Jacobian, the measures, the point conversion, the checks.

The annulus is the first map; the identity map must reproduce the Cartesian
hierarchy, the spaces and the solvers bit for bit.
"""

from __future__ import annotations

import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    CellOperator,
    CompositeEdges,
    CompositeNodes,
    Dirichlet,
    NodalPoisson,
)
from patchwork.mesh.mapping import AnnulusMap, CoordinateMap, IdentityMap

GROUNDED = {
    face: Dirichlet(0.0) for face in ("x_lower", "x_upper", "y_lower", "y_upper")
}


class Reflected(CoordinateMap):
    """A left-handed map: x and y swapped."""

    ndim = 2
    periodic = (False, False)

    def physical(self, logical):
        return logical[1], logical[0]

    def jacobian(self, logical):
        shape = np.broadcast_shapes(*(np.shape(value) for value in logical))
        return np.broadcast_to(
            np.array([[0.0, 1.0], [1.0, 0.0]]).reshape(2, 2, 1, 1),
            (2, 2) + shape,
        )

    def inverse(self, physical):
        return physical[1], physical[0]


class OpenAngle(CoordinateMap):
    """The annulus with a z that drifts with the angle: it does not close."""

    ndim = 3
    periodic = (False, True, False)

    def physical(self, logical):
        radius, angle, z = logical
        return (
            radius * np.cos(angle),
            radius * np.sin(angle),
            z + angle / (2.0 * np.pi),
        )

    def jacobian(self, logical):
        radius, angle, _ = logical
        shape = np.broadcast_shapes(*(np.shape(value) for value in logical))
        jacobian = np.zeros((3, 3) + shape)
        jacobian[0, 0] = np.cos(angle)
        jacobian[0, 1] = -radius * np.sin(angle)
        jacobian[1, 0] = np.sin(angle)
        jacobian[1, 1] = radius * np.cos(angle)
        jacobian[2, 1] = 1.0 / (2.0 * np.pi)
        jacobian[2, 2] = 1.0
        return jacobian

    def inverse(self, physical):
        x, y, z = physical
        radius = np.hypot(x, y)
        angle = np.mod(np.arctan2(y, x), 2.0 * np.pi)
        return radius, angle, z - angle / (2.0 * np.pi)


class NoDerivative(CoordinateMap):
    """A map that forgets its Jacobian."""

    ndim = 2
    periodic = (False, False)

    def physical(self, logical):
        return logical

    def inverse(self, physical):
        return physical


class MidpointClose(CoordinateMap):
    """The annulus whose z drifts with the angle, closing at r = 1.5 only."""

    ndim = 3
    periodic = (False, True, False)

    def physical(self, logical):
        radius, angle, z = logical
        return (
            radius * np.cos(angle),
            radius * np.sin(angle),
            z + (radius - 1.5) * angle / (2.0 * np.pi),
        )

    def jacobian(self, logical):
        radius, angle, _ = logical
        shape = np.broadcast_shapes(*(np.shape(value) for value in logical))
        jacobian = np.zeros((3, 3) + shape)
        jacobian[0, 0] = np.cos(angle)
        jacobian[0, 1] = -radius * np.sin(angle)
        jacobian[1, 0] = np.sin(angle)
        jacobian[1, 1] = radius * np.cos(angle)
        jacobian[2, 1] = (radius - 1.5) / (2.0 * np.pi)
        jacobian[2, 2] = 1.0
        return jacobian

    def inverse(self, physical):
        x, y, z = physical
        radius = np.hypot(x, y)
        angle = np.mod(np.arctan2(y, x), 2.0 * np.pi)
        return radius, angle, z - (radius - 1.5) * angle / (2.0 * np.pi)


def annulus(ndim: int = 3, **kwargs):
    """A hierarchy on a ring, r in [1, 2], the full angle, z in [0, 1]."""
    bounds = ((1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0))[:ndim]
    periodic = (False, True, False)[:ndim]
    shape = (4, 8, 3)[:ndim]
    return AMRHierarchy(shape, bounds, periodic=periodic, map="annulus", **kwargs)


# The map ------------------------------------------------------------------------#
@pytest.mark.parametrize("ndim", [2, 3])
def test_the_jacobian_is_the_derivative_of_the_map(ndim: int) -> None:
    mapping = AnnulusMap(ndim)
    rng = np.random.default_rng(0)
    points = tuple(
        rng.uniform(lo, hi, 40) for lo, hi in ((1.0, 2.0), (0.1, 6.0), (0.0, 1.0))
    )[:ndim]
    jacobian = mapping.jacobian(points)
    step = 1e-6
    for axis in range(ndim):
        ahead = list(points)
        behind = list(points)
        ahead[axis] = ahead[axis] + step
        behind[axis] = behind[axis] - step
        difference = np.array(mapping.physical(tuple(ahead))) - np.array(
            mapping.physical(tuple(behind))
        )
        np.testing.assert_allclose(
            difference / (2.0 * step), jacobian[:, axis], rtol=0.0, atol=1e-8
        )
    identity = np.einsum(
        "ia...,aj...->ij...", jacobian, mapping.inverse_jacobian(points)
    )
    np.testing.assert_allclose(
        identity,
        np.broadcast_to(np.eye(ndim)[:, :, None], identity.shape),
        rtol=0.0,
        atol=1e-8,
    )
    assert np.all(mapping.det(points) > 0.0)
    np.testing.assert_allclose(mapping.det(points), points[0])
    inverse = mapping.inverse_jacobian(points)
    np.testing.assert_allclose(
        mapping.cofactor(points),
        mapping.det(points)[None, None] * np.swapaxes(inverse, 0, 1),
    )
    product = np.einsum(
        "ia...,aj...->ij...", mapping.metric(points), mapping.inverse_metric(points)
    )
    np.testing.assert_allclose(
        product, np.broadcast_to(np.eye(ndim)[:, :, None], product.shape), atol=1e-12
    )


def test_the_identity_path_deposit_is_cartesian_bit_for_bit() -> None:
    def edges(mapping: object):
        mesh = AMRHierarchy((4, 4), map=mapping)
        mesh.add_patch(level=1, box=((2, 4), (2, 4)))
        return CompositeEdges(CompositeNodes(mesh))

    start = np.array([[0.1, 0.6], [0.2, 0.7]])
    end = np.array([[0.55, 0.9], [0.65, 0.95]])
    charges = np.array([1.0, -0.5])
    first = edges(None).deposit_paths(start, end, charges)
    second = edges("identity").deposit_paths(start, end, charges)
    np.testing.assert_array_equal(first, second)


def test_the_identity_map_is_the_identity() -> None:
    mapping = IdentityMap(3)
    points = (np.array([0.2]), np.array([-1.0]), np.array([3.0]))
    np.testing.assert_array_equal(mapping.physical(points)[0], points[0])
    np.testing.assert_allclose(mapping.det(points), 1.0)
    np.testing.assert_allclose(mapping.metric(points)[..., 0], np.eye(3))
    assert mapping.is_identity


# The hierarchy's checks ----------------------------------------------------------#
def test_the_annulus_is_accepted_and_its_measures_are_exact() -> None:
    mesh = annulus()
    assert mesh.mapped and mesh.map is not None
    index = np.ix_(np.arange(4), np.arange(8), np.arange(3))
    volumes = mesh.cell_volumes(0, *index)
    assert volumes.sum() == pytest.approx(np.pi * (2.0**2 - 1.0**2) * 1.0, rel=1e-12)
    # the faces close every cell: the volume is the sum over a cell's faces of
    # the face's share, and a ring's radial faces have the area r dtheta dz
    radial = mesh.face_areas(0, 0, np.arange(5)[:, None, None], 0, 0)
    theta = 2.0 * np.pi / 8.0
    dz = 1.0 / 3.0
    np.testing.assert_allclose(radial.ravel(), (1.0 + np.arange(5) / 4.0) * theta * dz)
    axial = mesh.face_areas(0, 1, 0, np.arange(9), 0)
    np.testing.assert_allclose(axial, (1.0 / 4.0) * dz)


def test_the_axis_and_a_left_handed_map_are_refused() -> None:
    with pytest.raises(ValueError, match="det DF > 0"):
        AMRHierarchy(
            (4, 8, 3),
            ((0.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
            periodic=(False, True, False),
            map="annulus",
        )
    with pytest.raises(ValueError, match="det DF > 0"):
        AMRHierarchy(
            (4, 8, 3),
            ((-1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
            periodic=(False, True, False),
            map="annulus",
        )
    with pytest.raises(ValueError, match="det DF > 0"):
        AMRHierarchy((4, 4), map=Reflected())


def test_a_periodic_axis_must_close() -> None:
    with pytest.raises(ValueError, match="does not close"):
        AMRHierarchy(
            (4, 8, 3),
            ((1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
            periodic=(False, True, False),
            map=OpenAngle(),
        )
    # a map that closes at the middle radius only is not enough: the check
    # samples the other axes too
    with pytest.raises(ValueError, match="does not close"):
        AMRHierarchy(
            (4, 8, 3),
            ((1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
            periodic=(False, True, False),
            map=MidpointClose(),
        )
    # a sector is allowed: the angle is not periodic, so nothing has to close
    sector = AMRHierarchy(
        (4, 8, 3),
        ((1.0, 2.0), (0.25, 1.25), (0.0, 1.0)),
        periodic=(False, False, False),
        map="annulus",
    )
    assert sector.mapped
    # a large radius is judged relatively: the round-off of r sin(2 pi) is not
    # a gap
    large = AMRHierarchy(
        (4, 8, 3),
        ((1.0e4, 2.0e4), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        periodic=(False, True, False),
        map="annulus",
    )
    assert large.mapped


def test_a_map_and_graded_axes_do_not_combine() -> None:
    with pytest.raises(ValueError, match="graded"):
        AMRHierarchy(
            (4, 8, 3),
            ((1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
            periodic=(False, True, False),
            axis_nodes=(np.linspace(1.0, 2.0, 5), None, None),
            map="annulus",
        )
    with pytest.raises(ValueError, match="cylindrical"):
        AMRHierarchy(
            (4, 8),
            ((1.0, 2.0), (0.0, 2.0 * np.pi)),
            periodic=(False, True),
            geometry="cylindrical",
            map="annulus",
        )


def test_a_map_without_its_derivatives_is_refused() -> None:
    with pytest.raises(ValueError, match="must provide"):
        AMRHierarchy((4, 4), map=NoDerivative())
    with pytest.raises(ValueError, match="CoordinateMap"):
        AMRHierarchy((4, 4), map=object())


def test_a_bad_map_is_refused() -> None:
    with pytest.raises(ValueError, match="map must be one of"):
        AMRHierarchy((4, 4), map="spherical")
    with pytest.raises(ValueError, match="needs a 2D map"):
        AMRHierarchy((4, 4), map=AnnulusMap(3))


# Points and volumes -------------------------------------------------------------#
@pytest.mark.parametrize("ndim", [2, 3])
def test_points_round_trip(ndim: int) -> None:
    mesh = annulus(ndim)
    radius = np.array([1.3, 1.8, 2.0])
    angle = np.array([0.2, 3.0, 6.1])
    height = np.array([0.1, 0.5, 0.9])
    logical = (radius, angle, height)[:ndim]
    physical = mesh.physical_points(logical)
    back = mesh.logical_points(physical)
    for axis in range(ndim):
        np.testing.assert_allclose(back[axis], logical[axis], rtol=0.0, atol=1e-12)
    again = mesh.physical_points(back)
    for axis in range(ndim):
        np.testing.assert_allclose(again[axis], physical[axis], rtol=0.0, atol=1e-12)


def test_a_periodic_angle_is_wrapped_into_the_domain() -> None:
    mesh = AMRHierarchy(
        (4, 8),
        ((1.0, 2.0), (0.25, 0.25 + 2.0 * np.pi)),
        periodic=(False, True),
        map="annulus",
    )
    # the physical point at angle 0.2 is below the logical lower bound: its
    # image is one period above it, inside the domain
    angle = 0.2
    physical = (np.array([1.5 * np.cos(angle)]), np.array([1.5 * np.sin(angle)]))
    logical = mesh.logical_points(physical)
    assert 0.25 <= logical[1][0] < 0.25 + 2.0 * np.pi
    np.testing.assert_allclose(logical[1], angle + 2.0 * np.pi, rtol=0.0, atol=1e-12)


def test_a_mapped_hierarchy_does_not_convert_axes_one_at_a_time() -> None:
    mesh = annulus()
    with pytest.raises(ValueError, match="physical_points"):
        mesh.to_physical(0, np.array([1.5]))
    with pytest.raises(ValueError, match="physical_points"):
        mesh.to_logical(1, np.array([0.5]))


# The identity map keeps the Cartesian path bit for bit ---------------------------#
def _cartesian(map: object) -> AMRHierarchy:
    mesh = AMRHierarchy((6, 6), map=map)
    mesh.add_patch(level=1, box=((2, 4), (2, 4)))
    return mesh


@pytest.mark.parametrize("map", [None, "identity", IdentityMap(2)])
def test_the_identity_map_is_cartesian_bit_for_bit(map: object) -> None:
    mesh = _cartesian(map)
    reference = _cartesian(None)
    index = (np.arange(6)[:, None], np.arange(6))
    np.testing.assert_array_equal(
        mesh.cell_volumes(0, *index), reference.cell_volumes(0, *index)
    )
    np.testing.assert_array_equal(
        mesh.face_areas(1, 1, np.arange(6)[:, None], np.arange(7)),
        reference.face_areas(1, 1, np.arange(6)[:, None], np.arange(7)),
    )
    nodes = CompositeNodes(mesh)
    reference_nodes = CompositeNodes(reference)
    np.testing.assert_array_equal(nodes.coordinates, reference_nodes.coordinates)
    np.testing.assert_array_equal(nodes.volumes, reference_nodes.volumes)
    np.testing.assert_array_equal(
        nodes.mass().toarray(), reference_nodes.mass().toarray()
    )
    points = np.array([[0.1, 0.55, 0.9], [0.2, 0.4, 0.8]])
    charge = np.array([1.0, -2.0, 0.5])
    np.testing.assert_array_equal(
        nodes.deposit(points, charge), reference_nodes.deposit(points, charge)
    )
    first = NodalPoisson(mesh, faces=GROUNDED, mass="lumped")
    second = NodalPoisson(reference, faces=GROUNDED, mass="lumped")
    np.testing.assert_array_equal(first.matrix.toarray(), second.matrix.toarray())
    np.testing.assert_array_equal(
        first.solve(charge=nodes.deposit(points, charge)),
        second.solve(charge=reference_nodes.deposit(points, charge)),
    )
    operator = CellOperator(mesh)
    reference_operator = CellOperator(reference)
    np.testing.assert_array_equal(
        operator.matrix.toarray(), reference_operator.matrix.toarray()
    )
    np.testing.assert_array_equal(mesh.bounds, reference.bounds)


# The Colella map ------------------------------------------------------------------#
@pytest.mark.parametrize("ndim", [2, 3])
def test_the_colella_jacobian_det_and_inverse(ndim: int) -> None:
    from patchwork.mesh.mapping import ColellaMap

    mapping = ColellaMap(ndim, amplitude=0.08, lengths=(2.0, 0.5))
    rng = np.random.default_rng(1)
    points = tuple(rng.uniform(0.0, 1.0, 50) for _ in range(ndim))
    jacobian = mapping.jacobian(points)
    step = 1e-6
    for axis in range(ndim):
        ahead, behind = list(points), list(points)
        ahead[axis] = ahead[axis] + step
        behind[axis] = behind[axis] - step
        difference = np.array(mapping.physical(tuple(ahead))) - np.array(
            mapping.physical(tuple(behind))
        )
        np.testing.assert_allclose(
            jacobian[:, axis], difference / (2 * step), atol=1e-8
        )
    np.testing.assert_allclose(
        mapping.det(points),
        np.linalg.det(np.moveaxis(jacobian, (0, 1), (-2, -1))),
        rtol=1e-12,
    )
    assert np.all(mapping.det(points) > 0.0)
    back = mapping.inverse(mapping.physical(points))
    np.testing.assert_allclose(np.array(back), np.array(points), atol=1e-12)


def test_the_colella_map_keeps_the_sides_of_the_rectangle() -> None:
    from patchwork.mesh.mapping import ColellaMap

    mapping = ColellaMap(2, amplitude=0.05, lengths=(3.0, 2.0))
    t = np.linspace(0.0, 1.0, 11)
    x, _ = mapping.physical((np.zeros(11), t))
    np.testing.assert_allclose(x, 0.0, atol=1e-15)
    x, _ = mapping.physical((np.ones(11), t))
    np.testing.assert_allclose(x, 3.0, atol=1e-14)
    _, y = mapping.physical((t, np.zeros(11)))
    np.testing.assert_allclose(y, 0.0, atol=1e-15)
    _, y = mapping.physical((t, np.ones(11)))
    np.testing.assert_allclose(y, 2.0, atol=1e-14)


def test_the_colella_map_in_a_hierarchy_and_its_refusals() -> None:
    from patchwork.mesh.mapping import ColellaMap

    hierarchy = AMRHierarchy(
        (8, 8), ((0.0, 1.0), (0.0, 1.0)), periodic=(False, False), map="colella"
    )
    # the cells tile the unit square of the rectangle
    volumes = hierarchy.cell_volumes(0, *np.ix_(np.arange(8), np.arange(8)))
    assert abs(volumes.sum() - 1.0) < 1e-12
    with pytest.raises(ValueError, match="amplitude"):
        ColellaMap(2, amplitude=0.2)
    with pytest.raises(ValueError, match="lengths"):
        ColellaMap(2, lengths=(1.0, -1.0))
    with pytest.raises(ValueError, match="2D or the 3D"):
        ColellaMap(1)


# The square ring (a Cartesian core's outer block) ----------------------------------#
@pytest.mark.parametrize("ndim", [2, 3])
def test_the_square_ring_jacobian_det_and_inverse(ndim: int) -> None:
    from patchwork.mesh.mapping import SquareRingMap

    mapping = SquareRingMap(ndim, half_side=0.4, radius=1.3)
    rng = np.random.default_rng(2)
    points = tuple(rng.uniform(0.0, 1.0, 400) for _ in range(ndim))
    jacobian = mapping.jacobian(points)
    step = 1e-7
    for axis in range(ndim):
        ahead, behind = list(points), list(points)
        ahead[axis] = ahead[axis] + step
        behind[axis] = behind[axis] - step
        difference = np.array(mapping.physical(tuple(ahead))) - np.array(
            mapping.physical(tuple(behind))
        )
        # a point within the step of a kink of the square (eta = k/4) is skipped
        near = np.abs(4.0 * points[1] - np.round(4.0 * points[1])) < 1e-5
        np.testing.assert_allclose(
            jacobian[:, axis][:, ~near], (difference / (2 * step))[:, ~near], atol=1e-6
        )
    determinant = mapping.det(points)
    np.testing.assert_allclose(
        determinant,
        np.linalg.det(np.moveaxis(jacobian, (0, 1), (-2, -1))),
        rtol=1e-12,
    )
    assert np.all(determinant > 0.0)
    back = mapping.inverse(mapping.physical(points))
    np.testing.assert_allclose(back[0], points[0], atol=1e-12)
    wrapped = (back[1] - points[1] + 0.5) % 1.0 - 0.5
    np.testing.assert_allclose(wrapped, 0.0, atol=1e-12)


def test_the_square_ring_meets_the_core_and_the_circle() -> None:
    from patchwork.mesh.mapping import SquareRingMap

    a, radius, n = 0.45, 1.0, 6
    mapping = SquareRingMap(2, half_side=a, radius=radius)
    eta = np.arange(4 * n) / (4.0 * n)
    x, y = mapping.physical((np.zeros_like(eta), eta))
    # the ring's inner nodes are the core's boundary nodes, uniformly spaced
    boundary = {
        (round(float(px), 12), round(float(py), 12))
        for px in -a + 2 * a * np.arange(n + 1) / n
        for py in (-a, a)
    } | {
        (round(float(px), 12), round(float(py), 12))
        for py in -a + 2 * a * np.arange(n + 1) / n
        for px in (-a, a)
    }
    assert {
        (round(float(u), 12), round(float(v), 12)) for u, v in zip(x, y, strict=True)
    } <= boundary
    assert np.allclose(np.maximum(np.abs(x), np.abs(y)), a, atol=1e-14)
    spacing = np.hypot(np.diff(np.append(x, x[0])), np.diff(np.append(y, y[0])))
    np.testing.assert_allclose(spacing, 2 * a / n, atol=1e-13)
    # the outer edge is the circle, the corners of the square lead to the diagonals
    x, y = mapping.physical((np.ones_like(eta), eta))
    np.testing.assert_allclose(np.hypot(x, y), radius, atol=1e-14)
    corner = mapping.physical((np.array([0.0, 1.0]), np.array([0.25, 0.25])))
    np.testing.assert_allclose(np.array(corner)[:, 0], [a, a], atol=1e-14)
    np.testing.assert_allclose(
        np.array(corner)[:, 1], [radius / np.sqrt(2)] * 2, atol=1e-14
    )


def test_the_square_ring_in_a_hierarchy_fills_the_disc() -> None:
    from patchwork.mesh.mapping import SquareRingMap

    a, radius = 0.45, 1.0
    hierarchy = AMRHierarchy(
        (6, 32), ((0.0, 1.0), (0.0, 1.0)), periodic=(False, True), map="square_ring"
    )
    volumes = hierarchy.cell_volumes(0, *np.ix_(np.arange(6), np.arange(32)))
    area = np.pi * radius**2 - (2 * a) ** 2
    # det DF is trigonometric in eta, so three Gauss points are exact only to ~1e-10
    assert abs(volumes.sum() - area) < 1e-9
    assert abs(SquareRingMap().half_side - 0.45) < 1e-15


@pytest.mark.parametrize("ratio", [0.3, 0.45, 0.6])
def test_the_square_ring_quality_report(ratio: float) -> None:
    from patchwork.mesh.mapping import SquareRingMap

    mapping = SquareRingMap(2, half_side=ratio, radius=1.0)
    core = 8
    radial = max(2, round((1.0 - ratio) / (2.0 * ratio / core)))
    report = mapping.quality(radial, core)
    # the corner cells of the square are the skewed ones: 135 degrees, never worse
    assert report["max_angle"] == pytest.approx(135.0, abs=1e-9)
    assert report["min_det_ratio"] > 0.4


def test_the_square_ring_refusals() -> None:
    from patchwork.mesh.mapping import SquareRingMap

    with pytest.raises(ValueError, match="inside the circle"):
        SquareRingMap(2, half_side=0.75, radius=1.0)
    with pytest.raises(ValueError, match="inside the circle"):
        SquareRingMap(2, half_side=0.0)
    with pytest.raises(ValueError, match="2D or the 3D"):
        SquareRingMap(1)


def test_restriction_and_regridding_conserve_on_a_map() -> None:
    mesh = AMRHierarchy(
        (8, 16), ((1.0, 2.0), (0.0, 2.0 * np.pi)), periodic=(False, True), map="annulus"
    )
    mesh.add_patch(level=1, box=((4, 10), (6, 14)))
    mesh.allocate_field("density", conservative=True)
    for patch in mesh.local_patches:
        r, theta = patch.local_cell_centers(mesh, "density")
        patch.field("density").local[...] = 1.0 + 0.5 * r + np.sin(theta)
    before = mesh.integral("density")
    mesh.restrict("density")
    coarse = AMRHierarchy(
        (8, 16), ((1.0, 2.0), (0.0, 2.0 * np.pi)), periodic=(False, True), map="annulus"
    )
    coarse.allocate_field("density")
    coarse.patches[0].field("density").local[...] = (
        mesh.patches[0].field("density").local
    )
    assert coarse.integral("density") == pytest.approx(before, rel=1e-12)
    tags = {0: np.zeros((8, 16), dtype=bool)}
    tags[0][1:5, 2:7] = True
    assert mesh.regrid(tags).integral("density") == pytest.approx(before, rel=1e-12)
