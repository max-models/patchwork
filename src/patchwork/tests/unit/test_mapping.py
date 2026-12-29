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
    CompositeFaces,
    CompositeNodes,
    Dirichlet,
    NodalPoisson,
)
from patchwork.maps.mapping import AnnulusMap, CoordinateMap, IdentityMap, TokamakMap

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
    """A map that gives only its physical point, so its Jacobian is derived."""

    ndim = 2
    periodic = (False, False)

    def physical(self, logical):
        return logical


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


def test_a_map_with_only_its_physical_formula_is_accepted() -> None:
    mesh = AMRHierarchy((4, 4), map=NoDerivative())
    assert mesh.mapped
    point = (np.array([0.3]), np.array([0.4]))
    np.testing.assert_allclose(
        mesh.map.jacobian(point), np.eye(2)[:, :, None], atol=1e-12
    )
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
    from patchwork.maps.mapping import ColellaMap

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
    from patchwork.maps.mapping import ColellaMap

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
    from patchwork.maps.mapping import ColellaMap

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


# The disc with a Cartesian core ----------------------------------------------------#
@pytest.mark.parametrize("ndim", [2, 3])
def test_the_core_disc_jacobian_det_and_inverse(ndim: int) -> None:
    from patchwork.maps.mapping import CoreDiscMap

    mapping = CoreDiscMap(ndim, core=0.4, half_side=0.4, radius=1.3)
    rng = np.random.default_rng(2)
    points = tuple(rng.uniform(0.0, 1.0, 2000) for _ in range(ndim))
    jacobian = mapping.jacobian(points)
    step = 1e-7
    for axis in range(ndim):
        ahead, behind = list(points), list(points)
        ahead[axis] = ahead[axis] + step
        behind[axis] = behind[axis] - step
        difference = np.array(mapping.physical(tuple(ahead))) - np.array(
            mapping.physical(tuple(behind))
        )
        # a point within the step of a kink line is not a derivative of one piece
        kinks = np.array(mapping.kinks[axis]) if mapping.kinks[axis] else np.zeros(0)
        near = np.zeros(points[axis].shape, dtype=bool)
        for line in kinks:
            near |= np.abs(points[axis] - line) < 1e-5
        np.testing.assert_allclose(
            jacobian[:, axis][:, ~near], (difference / (2 * step))[:, ~near], atol=1e-6
        )
    determinant = mapping.det(points)
    assert np.all(determinant > 0.0)
    if ndim == 3:
        # the third axis is the identity
        np.testing.assert_allclose(jacobian[2, 2], 1.0)
    back = mapping.inverse(mapping.physical(points))
    np.testing.assert_allclose(np.array(back[:2]), np.array(points[:2]), atol=1e-12)


def test_the_core_disc_is_cartesian_in_the_core_and_circular_at_the_wall() -> None:
    from patchwork.maps.mapping import CoreDiscMap

    a, radius, core = 0.45, 1.0, 1.0 / 3.0
    mapping = CoreDiscMap(2, core=core, half_side=a, radius=radius)
    # in the core the map is a scaling: uniform square cells
    xi = 0.5 + core * np.linspace(-0.5, 0.5, 5)
    x, y = mapping.physical((xi[:, None], xi[None, :]))
    np.testing.assert_allclose(x[:, 0], a / core * (2 * xi - 1), atol=1e-14)
    np.testing.assert_allclose(y[0], a / core * (2 * xi - 1), atol=1e-14)
    # every edge of the logical square lies on the circle
    t = np.linspace(0.0, 1.0, 40)
    for edge in ((t, 0 * t), (t, 0 * t + 1), (0 * t, t), (0 * t + 1, t)):
        np.testing.assert_allclose(
            np.hypot(*mapping.physical(edge)), radius, atol=1e-13
        )
    # the map is continuous across the lines of its kinks
    for line in mapping.kinks[0]:
        low = np.array(mapping.physical((line - 1e-13 + 0 * t, t)))
        high = np.array(mapping.physical((line + 1e-13 + 0 * t, t)))
        np.testing.assert_allclose(low, high, atol=1e-11)


def test_the_core_disc_fills_the_disc_and_refuses_what_is_not_aligned() -> None:
    from patchwork.maps.mapping import CoreDiscMap

    hierarchy = AMRHierarchy(
        (24, 24), ((0.0, 1.0), (0.0, 1.0)), periodic=(False, False), map="core_disc"
    )
    volumes = hierarchy.cell_volumes(0, *np.ix_(np.arange(24), np.arange(24)))
    assert abs(volumes.sum() - np.pi) < 1e-3  # the quadrature near the corners
    with pytest.raises(ValueError, match="not a cell face"):
        AMRHierarchy(
            (20, 20), ((0.0, 1.0), (0.0, 1.0)), periodic=(False, False), map="core_disc"
        )
    with pytest.raises(ValueError, match="inside the circle"):
        CoreDiscMap(2, half_side=0.75, radius=1.0)
    with pytest.raises(ValueError, match="half width"):
        CoreDiscMap(2, core=1.5)
    with pytest.raises(ValueError, match="2D or the 3D"):
        CoreDiscMap(1)


def test_the_core_disc_poisson_solve_is_second_order() -> None:
    """Kinks on cell faces: the solve of a disc converges at second order (consistent load)."""
    from patchwork import CompositeNodes, NodalPoisson
    from patchwork.spaces.boundaries import Dirichlet

    errors = []
    faces = {
        name: Dirichlet(0.0) for name in ("x_lower", "x_upper", "y_lower", "y_upper")
    }
    for n in (12, 24, 48):
        mesh = AMRHierarchy(
            (n, n), ((0.0, 1.0), (0.0, 1.0)), periodic=(False, False), map="core_disc"
        )
        nodes = CompositeNodes(mesh)
        solver = NodalPoisson(mesh, faces=faces, backend="lu", mass="consistent")
        r2 = nodes.coordinates[:, 0] ** 2 + nodes.coordinates[:, 1] ** 2
        potential = solver.solve(source=4.0 * np.ones(nodes.num_nodes))
        errors.append(np.sqrt(np.mean((potential - (1.0 - r2)) ** 2)))
    assert errors[0] / errors[1] > 3.6 and errors[1] / errors[2] > 3.6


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


def test_the_core_disc_metric_is_finite_at_the_corner_nodes() -> None:
    """A lumped edge mass evaluates at the corners of the square, where ``DF`` is singular."""
    from patchwork.maps.mapping import CoreDiscMap

    mapping = CoreDiscMap(2)
    corners = (np.array([0.0, 1.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0, 1.0]))
    assert np.all(mapping.det(corners) > 0.0)
    assert np.all(np.isfinite(mapping.inverse_metric(corners)))
    # away from the corners the Jacobian is exact, also on the walls
    wall = (np.array([1.0, 1.0, 0.5]), np.array([0.5, 0.9, 1.0]))
    inside = (np.array([1.0 - 1e-9, 1.0 - 1e-9, 0.5]), np.array([0.5, 0.9, 1.0 - 1e-9]))
    np.testing.assert_allclose(
        mapping.jacobian(wall), mapping.jacobian(inside), atol=1e-7
    )


# The D-shaped tokamak section -------------------------------------------------------#
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("triangularity", [0.0, 0.4, -0.3, 0.7])
def test_the_tokamak_jacobian_det_and_inverse(ndim: int, triangularity: float) -> None:
    mapping = TokamakMap(
        ndim,
        major_radius=1.7,
        minor_radius=0.5,
        elongation=1.8,
        triangularity=triangularity,
        core=0.4,
        half_side=0.4,
    )
    rng = np.random.default_rng(3)
    points = tuple(rng.uniform(0.01, 0.99, 2000) for _ in range(2))
    away = np.ones(2000, dtype=bool)  # from the kinks, where DF jumps
    for axis in range(2):
        for line in mapping.kinks[axis]:
            away &= np.abs(points[axis] - line) > 1e-5
    points = tuple(values[away] for values in points)
    if ndim == 3:
        points += (rng.uniform(0.0, 2.0 * np.pi, points[0].size),)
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
            jacobian[:, axis], difference / (2.0 * step), atol=1e-7
        )
    determinant = mapping.det(points)
    assert np.all(determinant > 0.0)
    np.testing.assert_allclose(
        determinant, np.linalg.det(np.moveaxis(jacobian, (0, 1), (-2, -1))), rtol=1e-10
    )
    back = mapping.inverse(mapping.physical(points))
    np.testing.assert_allclose(np.array(back), np.array(points), atol=1e-10)


def test_the_tokamak_boundary_has_the_given_shape() -> None:
    major, minor, kappa, delta = 1.7, 0.5, 1.8, 0.4
    mapping = TokamakMap(2, major, minor, kappa, delta)
    t = np.linspace(0.0, 1.0, 4001)
    edges = ((t, 0 * t), (t, 0 * t + 1), (0 * t, t), (0 * t + 1, t))
    radius, height = np.concatenate(
        [np.array(mapping.physical(edge)) for edge in edges], axis=1
    )
    assert radius.max() == pytest.approx(major + minor, abs=1e-6)
    assert radius.min() == pytest.approx(major - minor, abs=1e-6)
    assert height.max() == pytest.approx(kappa * minor, abs=1e-6)
    assert height.min() == pytest.approx(-kappa * minor, abs=1e-6)
    top = radius[np.argmax(height)]
    assert top == pytest.approx(major - delta * minor, abs=1e-3)


def test_the_tokamak_volumes_are_those_of_the_section_and_the_torus() -> None:
    n, major, minor, kappa, delta = 24, 1.7, 0.5, 1.8, 0.4
    unit = (0.0, 1.0)
    plane = AMRHierarchy(
        (n, n), (unit, unit), map=TokamakMap(2, major, minor, kappa, delta)
    )
    area = kappa * np.pi * minor**2
    cells = np.arange(n)
    volumes = plane.cell_volumes(0, *np.ix_(cells, cells))
    assert volumes.sum() == pytest.approx(area, rel=1e-3)
    torus = AMRHierarchy(
        (n, n, 4),
        (unit, unit, (0.0, 2.0 * np.pi)),
        periodic=(False, False, True),
        map=TokamakMap(3, major, minor, kappa, delta),
    )
    volumes = torus.cell_volumes(0, *np.ix_(cells, cells, np.arange(4)))
    # Pappus: the centroid of the D lies at R0 - delta a / 4
    centroid = major - 0.25 * delta * minor
    assert volumes.sum() == pytest.approx(2.0 * np.pi * centroid * area, rel=1e-3)


def test_the_tokamak_map_refuses_what_is_no_tokamak() -> None:
    with pytest.raises(ValueError, match="2D or the 3D"):
        TokamakMap(1)
    with pytest.raises(ValueError, match="positive"):
        TokamakMap(minor_radius=0.0)
    with pytest.raises(ValueError, match="positive"):
        TokamakMap(elongation=-1.0)
    with pytest.raises(ValueError, match="triangularity"):
        TokamakMap(triangularity=1.0)
    with pytest.raises(ValueError, match="R = 0"):
        TokamakMap(major_radius=1.0, minor_radius=1.0)
    # delta > 1/2: the innermost point is off the midplane, further in than R0 - a
    with pytest.raises(ValueError, match="R = 0"):
        TokamakMap(major_radius=1.1, minor_radius=1.0, triangularity=0.9)
    with pytest.raises(ValueError, match="not a cell face"):
        AMRHierarchy((20, 20), ((0.0, 1.0), (0.0, 1.0)), map="tokamak")


@pytest.mark.parametrize("refined", [False, True])
def test_the_grad_shafranov_solve_with_an_x_point_is_second_order(
    refined: bool,
) -> None:
    r"""$-\nabla\cdot(R^{-1}\nabla\psi)$ with a flux that has an X-point inside the D."""

    z_x = 0.6  # O-point at (1, 0), X-point at (1, -z_x)

    def flux(radius, height):
        return (radius**2 - 1.0) ** 2 / 8.0 + height**2 / 2.0 + height**3 / (3.0 * z_x)

    mapping = TokamakMap(2, 1.0, 0.5, 1.8, 0.4)
    faces = {
        name: Dirichlet(flux) for name in ("x_lower", "x_upper", "y_lower", "y_upper")
    }
    errors = []
    for n in (12, 24, 48):
        mesh = AMRHierarchy((n, n), ((0.0, 1.0), (0.0, 1.0)), map=mapping)
        if refined:  # the X-point is at (0.67, 0.20) of the logical square
            mesh.add_patch(1, ((n, 5 * n // 3), (n // 6, 2 * n // 3)))
            xi, eta = mapping.inverse((np.array([1.0]), np.array([-z_x])))
            assert 0.5 < xi[0] < 5.0 / 6.0 and 1.0 / 12.0 < eta[0] < 1.0 / 3.0
        nodes = CompositeNodes(mesh)
        radius, height = nodes.coordinates.T
        solver = NodalPoisson(
            mesh,
            faces=faces,
            backend="lu",
            mass="consistent",
            coefficient=1.0 / radius[nodes.cell_corners].mean(axis=1),
        )
        source = -(radius**2 + 1.0 + 2.0 * height / z_x) / radius
        psi = solver.solve(source=source)
        errors.append(np.sqrt(np.mean((psi - flux(radius, height)) ** 2)))
    assert errors[0] / errors[1] > 3.5 and errors[1] / errors[2] > 3.5


def test_the_torus_keeps_the_de_rham_complex_and_solves_at_second_order() -> None:

    def exact(x, y, z):
        return x * x + y * z - 0.5 * z * z  # its Laplacian is one

    faces = {
        name: Dirichlet(exact) for name in ("x_lower", "x_upper", "y_lower", "y_upper")
    }
    errors = []
    for n in (6, 12):
        mesh = AMRHierarchy(
            (n, n, 2 * n),
            ((0.0, 1.0), (0.0, 1.0), (0.0, 2.0 * np.pi)),
            periodic=(False, False, True),
            map=TokamakMap(3),
        )
        nodes = CompositeNodes(mesh)
        if n == 6:
            edges = CompositeEdges(nodes)
            fluxes = CompositeFaces(edges)
            rng = np.random.default_rng(0)
            gradient = edges.gradient @ rng.random(nodes.num_nodes)
            curl = fluxes.curl @ rng.random(edges.gradient.shape[0])
            assert np.abs(gradient).max() > 0.1 and np.abs(curl).max() > 0.1
            np.testing.assert_allclose(fluxes.curl @ gradient, 0.0, atol=1e-13)
            np.testing.assert_allclose(fluxes.divergence @ curl, 0.0, atol=1e-13)
        solver = NodalPoisson(mesh, faces=faces, backend="lu", mass="consistent")
        potential = solver.solve(source=-np.ones(nodes.num_nodes))
        difference = potential - exact(*nodes.coordinates.T)
        errors.append(np.sqrt(np.mean(difference**2)))
    assert errors[0] / errors[1] > 3.4


# The ring between two squares ------------------------------------------------------#
def _ring_points(count: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Logical points of the ring, away from the kinks."""
    rng = np.random.default_rng(3)
    s, t = rng.uniform(0.0, 2.0, count), rng.uniform(0.0, 4.0, count)
    away = (np.abs(s - 1.0) > 1e-3) & (np.abs(t - np.round(t)) > 1e-3)
    return s[away], t[away]


def test_the_square_ring_jacobian_and_inverse() -> None:
    """DF is the derivative of F, right-handed, and the inverse finds the logical point."""
    from patchwork import SquareRingMap

    mapping = SquareRingMap(inner=0.3, radius=0.5, outer=0.65, center=(1.7, -0.2))
    s, t = _ring_points()
    step = 1e-6
    jacobian = mapping.jacobian((s, t))
    for axis, (ds, dt) in enumerate(((step, 0.0), (0.0, step))):
        above = np.array(mapping.physical((s + ds, t + dt)))
        below = np.array(mapping.physical((s - ds, t - dt)))
        np.testing.assert_allclose(
            jacobian[:, axis], (above - below) / (2.0 * step), atol=1e-8
        )
    assert mapping.det((s, t)).min() > 0.0
    found = mapping.inverse(mapping.physical((s, t)))
    np.testing.assert_allclose(found, (s, t), atol=1e-12)


def test_the_square_ring_has_squares_and_a_circle() -> None:
    """Its three lines, equal spacing on the squares, and what lies outside."""
    from patchwork import SquareRingMap

    mapping = SquareRingMap(inner=0.3, radius=0.5, outer=0.65)
    t = np.arange(32) / 8.0
    for s, half in ((0.0, 0.3), (2.0, 0.65)):
        x, y = mapping.physical((s, t))
        np.testing.assert_allclose(np.maximum(np.abs(x), np.abs(y)), half, atol=1e-15)
        steps = np.hypot(np.diff(x), np.diff(y))
        np.testing.assert_allclose(steps, half / 4.0, atol=1e-15)
    np.testing.assert_allclose(np.hypot(*mapping.physical((1.0, t))), 0.5)
    # a point in the hole, one outside, and all points of the circle and the diagonals
    s, _ = mapping.inverse((np.array([0.0, 0.1, 2.0]), np.array([0.0, -0.2, 1.0])))
    assert (s[:2] < 0.0).all()
    assert s[2] > 2.0
    corners = (np.array([0.0, 0.5, 1.0, 1.5, 2.0]), np.array([0.0, 1.0, 2.0, 3.0, 0.5]))
    np.testing.assert_allclose(
        mapping.physical(mapping.inverse(mapping.physical(corners))),
        mapping.physical(corners),
        atol=1e-14,
    )


def test_the_square_ring_refuses_a_circle_outside_its_squares() -> None:
    """The circle must fit between the squares, and the base lattice hold the kinks."""
    from patchwork import SquareRingMap

    for inner, radius, outer in ((0.4, 0.5, 0.65), (0.3, 0.7, 0.65), (0.0, 0.5, 0.65)):
        with pytest.raises(ValueError, match="between the squares"):
            SquareRingMap(inner=inner, radius=radius, outer=outer)
    for wrong in ({"outer": np.inf}, {"center": (np.nan, 0.0)}):
        with pytest.raises(ValueError, match="finite"):
            SquareRingMap(**wrong)
    with pytest.raises(ValueError, match="2D"):
        SquareRingMap(3)
    bounds = ((0.0, 2.0), (0.0, 4.0))
    with pytest.raises(ValueError, match="kink"):
        AMRHierarchy((3, 8), bounds, periodic=(False, True), map="square_ring")
    mesh = AMRHierarchy((8, 64), bounds, periodic=(False, True), map="square_ring")
    volume = CompositeNodes(mesh).volumes.sum()
    assert volume == pytest.approx(4.0 - 1.0, rel=1e-6)
