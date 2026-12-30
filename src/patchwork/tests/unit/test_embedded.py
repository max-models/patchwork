"""Tests of embedded bodies and cut-cell geometry on patch hierarchies."""

from __future__ import annotations

import numpy as np
import pytest
from simgeometry import (
    Circle,
    Cuboid,
    Cylinder,
    GeometryCollection,
    Polygon,
    Rectangle,
    Sphere,
)
from simgeometry import (
    Line as Segment1D,
)

import patchwork.mesh.embedded as embedded
from patchwork.maps import AnnulusMap, ColellaMap
from patchwork.mesh.embedded import (
    EmbeddedBody,
    box_surface_measures,
    box_surface_quadrature,
    embedded_body,
    from_simgeometry,
    implicit_body,
    measure_boxes,
    membership_body,
)
from patchwork.mesh.hierarchy import AMRHierarchy
from patchwork.spaces.cut_cells import CutCellGeometry


def _block_mean(values: np.ndarray, n: int, ndim: int) -> np.ndarray:
    """Average a ``(2n, ... 2n)`` array of 2^ndim children onto an ``(n, ... n)`` grid."""
    shape = []
    for _ in range(ndim):
        shape.extend((n, 2))
    axes = tuple(range(1, 2 * ndim, 2))
    return values.reshape(shape).mean(axis=axes)


def _l1_convergence(
    shape_factory, ndim: int, sizes: tuple[int, ...], **kwargs
) -> tuple[list[float], list[float]]:
    """Block L1 differences between successive grids and their observed orders."""
    arrays = {}
    for n in sizes:
        mesh = AMRHierarchy(base_shape=(n,) * ndim)
        geometry = CutCellGeometry(mesh, shape_factory(), **kwargs)
        arrays[n] = geometry.body_fraction.reshape((n,) * ndim)
    errors = []
    for n, m in zip(sizes[:-1], sizes[1:], strict=True):
        diff = arrays[n] - _block_mean(arrays[m], n, ndim)
        errors.append(float(np.abs(diff).sum() / n**ndim))
    orders = [float(np.log2(errors[i] / errors[i + 1])) for i in range(len(errors) - 1)]
    return errors, orders


def test_aligned_box_rectangle_and_polygon_are_exact() -> None:
    mesh = AMRHierarchy(base_shape=(8, 8))
    box = Rectangle((0.5, 0.4375), (0.5, 0.375))
    polygon = Polygon([(0.25, 0.25), (0.75, 0.25), (0.75, 0.625), (0.25, 0.625)])
    expected_volume = 0.5 * 0.375
    for shape in (box, polygon):
        geometry = CutCellGeometry(mesh, shape)
        assert geometry.total_body_volume == pytest.approx(expected_volume, abs=1e-15)
        assert np.all(np.isin(geometry.body_fraction, (0.0, 1.0)))
        assert np.all(np.isin(geometry.volume_fraction, (0.0, 1.0)))
        for axis in (0, 1):
            faces = geometry.faces(axis)
            assert np.all(np.isin(faces["aperture"], (0.0, 1.0)))
            assert faces["open_area"] == pytest.approx(
                faces["aperture"] * faces["area"], abs=1e-15
            )
            boundary = geometry.boundary(axis)
            assert np.all(np.isin(boundary["aperture"], (0.0, 1.0)))
        # centroids of full and empty cells are the cell centres
        assert np.all(np.isfinite(geometry.centroids))

    box3 = Cuboid((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    geometry3 = CutCellGeometry(AMRHierarchy(base_shape=(4, 4, 4)), box3)
    assert geometry3.total_body_volume == pytest.approx(0.5 * 0.5 * 0.5, abs=1e-15)
    assert np.all(np.isin(geometry3.body_fraction, (0.0, 1.0)))
    for axis in range(3):
        assert np.all(np.isin(geometry3.faces(axis)["aperture"], (0.0, 1.0)))


def test_disc_converges_second_order_and_matches_area() -> None:
    area = np.pi * 0.3**2
    for n in (8, 16, 32):
        geometry = CutCellGeometry(
            AMRHierarchy(base_shape=(n, n)), Circle((0.5, 0.5), 0.3)
        )
        assert geometry.total_body_volume == pytest.approx(area, rel=1e-4)
        assert geometry.total_fluid_volume + geometry.total_body_volume == (
            pytest.approx(geometry.cells.volumes.sum(), rel=1e-14)
        )
        assert geometry.total_fluid_volume == pytest.approx(
            geometry.cells.volumes.sum() - area, abs=1e-5
        )
    errors, orders = _l1_convergence(lambda: Circle((0.5, 0.5), 0.3), 2, (8, 16, 32))
    assert errors[-1] < errors[0] / 4.0
    assert min(orders) > 2.0


@pytest.mark.slow
def test_sphere_and_cylinder_converge_second_order_3d() -> None:
    sphere_volume = 4.0 / 3.0 * np.pi * 0.3**3
    for n in (8, 16, 32):
        geometry = CutCellGeometry(
            AMRHierarchy(base_shape=(n, n, n)), Sphere((0.5, 0.5, 0.5), 0.3)
        )
        assert geometry.total_body_volume == pytest.approx(sphere_volume, rel=2e-4)
        assert np.all(np.isfinite(geometry.volume_fraction))
        assert np.all(np.isfinite(geometry.centroids))
    errors, orders = _l1_convergence(
        lambda: Sphere((0.5, 0.5, 0.5), 0.3), 3, (8, 16, 32)
    )
    assert errors[-1] < errors[0] / 4.0
    assert min(orders) > 2.0

    cylinder_volume = np.pi * 0.3**2
    for n in (8, 16, 32):
        geometry = CutCellGeometry(
            AMRHierarchy(base_shape=(n, n, n)),
            Cylinder((0.5, 0.5, 0.0), (0.5, 0.5, 1.0), 0.3),
        )
        assert geometry.total_body_volume == pytest.approx(cylinder_volume, rel=1e-4)
    errors, orders = _l1_convergence(
        lambda: Cylinder((0.5, 0.5, 0.0), (0.5, 0.5, 1.0), 0.3),
        3,
        (8, 16, 32),
    )
    assert errors[-1] < errors[0] / 4.0
    assert min(orders) > 2.0


def test_volume_and_face_consistency_on_refined_levels() -> None:
    mesh = AMRHierarchy(base_shape=(8, 8))
    mesh.add_patch(level=1, box=((4, 8), (4, 8)))
    mesh.add_patch(level=2, box=((12, 16), (12, 16)))
    geometry = CutCellGeometry(mesh, Circle((0.55, 0.55), 0.3))
    assert geometry.cells.num_cells > 64
    assert geometry.total_fluid_volume + geometry.total_body_volume == (
        pytest.approx(geometry.cells.volumes.sum(), rel=1e-14)
    )
    assert geometry.total_body_volume == pytest.approx(np.pi * 0.3**2, rel=1e-4)
    cell_levels = np.array([mesh.patches[p].level for p in geometry.cells.patch])
    hanging = 0
    for axis in (0, 1):
        faces = geometry.faces(axis)
        aperture = faces["aperture"]
        assert np.all((aperture >= 0.0) & (aperture <= 1.0))
        assert np.all(np.isfinite(aperture))
        assert np.all(np.isfinite(faces["centroid"]))
        assert np.all(faces["area"] > 0.0)
        assert np.all(faces["open_area"] <= faces["area"] + 1e-14)
        # one aperture per cell pair: the same value from both sides
        pairs = list(zip(faces["low"].tolist(), faces["high"].tolist(), strict=True))
        assert len(pairs) == len(set(pairs))
        hanging += int(np.sum(cell_levels[faces["low"]] != cell_levels[faces["high"]]))
        boundary = geometry.boundary(axis)
        assert np.all((boundary["aperture"] >= 0.0) & (boundary["aperture"] <= 1.0))
        assert np.all(np.isfinite(boundary["centroid"]))
        # the full domain's boundary has two sides of unit length per axis
        assert boundary["area"].sum() == pytest.approx(2.0, rel=1e-14)
    assert hanging > 0
    assert geometry.cut_cells.sum() > 0
    assert np.all(np.isfinite(geometry.centroids))


def test_periodic_seam_and_body_outside_domain() -> None:
    mesh = AMRHierarchy(base_shape=(16, 16), periodic=(True, True))
    geometry = CutCellGeometry(mesh, Circle((0.02, 0.5), 0.2))
    assert geometry.total_body_volume == pytest.approx(np.pi * 0.2**2, rel=1e-4)
    assert geometry.total_fluid_volume + geometry.total_body_volume == (
        pytest.approx(1.0, rel=1e-14)
    )
    seam = geometry.faces(0)
    seam_mask = seam["plane"] == 16
    assert np.any(seam_mask)
    seam_aperture = seam["aperture"][seam_mask]
    assert np.any((seam_aperture > 0.0) & (seam_aperture < 1.0))
    # markers on both sides of the periodic seam see the body
    points = np.array([[0.99, 1.01, 0.5], [0.5, 0.5, 0.2]])
    assert geometry.in_body(points).tolist() == [True, True, False]
    assert geometry.in_fluid(points).tolist() == [False, False, True]

    corner_mesh = AMRHierarchy(base_shape=(16, 16))
    corner = CutCellGeometry(corner_mesh, Circle((0.0, 0.0), 0.27))
    assert corner.total_body_volume == pytest.approx(np.pi * 0.27**2 / 4.0, rel=1e-4)
    assert corner.total_fluid_volume + corner.total_body_volume == (
        pytest.approx(1.0, rel=1e-14)
    )
    boundary_cuts = corner.cut_faces(boundary=True)
    assert sum(len(data["aperture"]) for data in boundary_cuts.values()) > 0
    for data in boundary_cuts.values():
        assert np.all(np.isfinite(data["centroid"]))
        assert np.all(data["aperture"] > 0.0)
        assert np.all(data["aperture"] < 1.0)


def test_simgeometry_boolean_shapes_and_callbacks() -> None:
    ring = Circle((0.5, 0.5), 0.35) - Circle((0.5, 0.5), 0.2)
    geometry = CutCellGeometry(AMRHierarchy(base_shape=(16, 16)), ring)
    assert geometry.total_body_volume == pytest.approx(
        np.pi * (0.35**2 - 0.2**2), rel=1e-4
    )
    hole = np.array([[0.5], [0.5]])
    wall = np.array([[0.775], [0.5]])
    assert geometry.in_fluid(hole).tolist() == [True]
    assert geometry.in_body(wall).tolist() == [True]

    islands = Circle((0.3, 0.5), 0.12) | Circle((0.7, 0.5), 0.12)
    geometry = CutCellGeometry(AMRHierarchy(base_shape=(16, 16)), islands)
    assert geometry.total_body_volume == pytest.approx(2.0 * np.pi * 0.12**2, rel=2e-4)
    assert geometry.in_fluid(np.array([[0.5], [0.5]])).tolist() == [True]
    assert geometry.in_body(np.array([[0.3, 0.7], [0.5, 0.5]])).tolist() == [
        True,
        True,
    ]

    def disc_function(p):
        return np.hypot(p[0] - 0.5, p[1] - 0.5) - 0.3

    implicit = implicit_body(disc_function, (0.0, 0.0), (1.0, 1.0), lipschitz=1.0)
    assert isinstance(implicit, EmbeddedBody)
    disc = CutCellGeometry(AMRHierarchy(base_shape=(16, 16)), implicit)
    assert disc.total_body_volume == pytest.approx(np.pi * 0.3**2, rel=1e-4)
    assert disc.total_body_volume == pytest.approx(
        CutCellGeometry(
            AMRHierarchy(base_shape=(16, 16)), Circle((0.5, 0.5), 0.3)
        ).total_body_volume,
        rel=1e-9,
    )
    membership = membership_body(
        lambda p: np.hypot(p[0] - 0.5, p[1] - 0.5) <= 0.3,
        (0.0, 0.0),
        (1.0, 1.0),
    )
    assert not membership.has_level_set
    mem = CutCellGeometry(AMRHierarchy(base_shape=(16, 16)), membership)
    assert mem.total_body_volume == pytest.approx(np.pi * 0.3**2, rel=1e-4)

    inverted = implicit_body(
        disc_function, (0.0, 0.0), (1.0, 1.0), lipschitz=1.0, inverted=True
    )
    outside = CutCellGeometry(AMRHierarchy(base_shape=(16, 16)), inverted)
    assert outside.total_body_volume == pytest.approx(1.0 - np.pi * 0.3**2, rel=1e-4)
    assert outside.in_body(np.array([[0.5, 0.05], [0.5, 0.05]])).tolist() == [
        False,
        True,
    ]

    # factory dispatch and errors
    assert isinstance(embedded_body(Circle((0.5, 0.5), 0.2)), EmbeddedBody)
    made = embedded_body(
        lambda p: (p[0] - 0.5) ** 2 + (p[1] - 0.5) ** 2 - 0.04,
        (0.0, 0.0),
        (1.0, 1.0),
        kind="level_set",
        lipschitz=1.0,
    )
    assert isinstance(made, EmbeddedBody)
    assert isinstance(embedded_body(implicit), EmbeddedBody)
    with pytest.raises(ValueError, match="kind must be"):
        embedded_body(disc_function, (0.0, 0.0), (1.0, 1.0), kind="other")
    with pytest.raises(ValueError, match="both lower_bound and upper_bound"):
        embedded_body(disc_function, (0.0, 0.0))
    bad_level = implicit_body(lambda p: np.zeros(3), (0.0, 0.0), (1.0, 1.0))
    with pytest.raises(ValueError, match="level_set callback must return"):
        bad_level.level_set(np.array([[0.5], [0.5]]))
    bad_membership = membership_body(lambda p: np.zeros(3, dtype=bool), (0.0,), (1.0,))
    with pytest.raises(ValueError, match="inside callback must return"):
        bad_membership.contains_points(np.array([[0.5]]))


def test_adapter_errors_degenerate_dimensions_and_small_grids() -> None:
    with pytest.raises(ValueError, match="empty shape"):
        from_simgeometry(None)
    with pytest.raises(ValueError, match="empty shape"):
        from_simgeometry(GeometryCollection({}, bounds=((0.0, 0.0), (1.0, 1.0))))
    assert isinstance(
        embedded_body(
            lambda p: p[0] > 0.5,
            (0.0,),
            (1.0,),
        ),
        EmbeddedBody,
    )
    with pytest.raises(ValueError, match="lower_bound and upper_bound"):
        embedded_body(Circle((0.5, 0.5), 0.2), (0.0, 0.0))

    mesh2 = AMRHierarchy(base_shape=(4, 4))
    with pytest.raises(ValueError, match="body is 3D"):
        CutCellGeometry(mesh2, Sphere((0.5, 0.5, 0.5), 0.2))
    mesh3 = AMRHierarchy(base_shape=(4, 4, 4))
    with pytest.raises(ValueError, match="body is 2D"):
        CutCellGeometry(mesh3, Circle((0.5, 0.5), 0.2))
    with pytest.raises(ValueError, match="needs 1, 2 or 3 dimensions"):
        implicit_body(lambda p: p[0], (0.0,), (1.0,), ndim=4)
    with pytest.raises(ValueError, match="bounds must be finite"):
        implicit_body(lambda p: p[0], (np.nan,), (1.0,))
    with pytest.raises(ValueError, match="upper bound must not be below"):
        implicit_body(lambda p: p[0], (1.0,), (0.0,))
    with pytest.raises(ValueError, match="expected 2 coordinates"):
        background = implicit_body(
            lambda p: np.hypot(p[0], p[1]) - 1.0, (-2.0, -2.0), (2.0, 2.0)
        )
        background.contains((0.0, 0.0, 0.0))

    # 1D hierarchy and 1D simgeometry shape
    mesh1 = AMRHierarchy(base_shape=(8,))
    segment = Segment1D((0.5,), (0.3,))
    geometry1 = CutCellGeometry(mesh1, segment)
    assert geometry1.total_body_volume == pytest.approx(0.3, rel=1e-12)
    assert geometry1.faces(0)["aperture"].shape == (7,)
    assert geometry1.boundary(0)["aperture"].shape == (2,)
    clipped = CutCellGeometry(AMRHierarchy(base_shape=(8,)), Segment1D((0.95,), (0.2,)))
    assert clipped.total_body_volume == pytest.approx(0.15, rel=1e-5)

    # one-cell grid and a degenerate 3D dimension (nz = 1)
    one_cell = CutCellGeometry(AMRHierarchy(base_shape=(1, 1)), Circle((0.5, 0.5), 0.3))
    assert one_cell.total_body_volume == pytest.approx(np.pi * 0.3**2, rel=5e-3)
    assert np.all(np.isfinite(one_cell.centroids))
    flat3 = CutCellGeometry(
        AMRHierarchy(base_shape=(8, 8, 1)),
        Cylinder((0.5, 0.5, 0.0), (0.5, 0.5, 1.0), 0.3),
    )
    assert flat3.total_body_volume == pytest.approx(np.pi * 0.3**2, rel=1e-4)
    assert flat3.cells.num_cells == 64
    assert np.all(np.isfinite(flat3.centroids))


def test_tiny_sliver_full_body_and_zero_volume() -> None:
    mesh = AMRHierarchy(base_shape=(4, 4))
    sliver = Rectangle((1.25e-9, 0.125), (2.5e-9, 0.25))
    geometry = CutCellGeometry(mesh, sliver)
    expected = 1e-8
    assert geometry.body_fraction.max() == pytest.approx(expected, rel=1e-6)
    assert np.all(geometry.body_fraction >= 0.0)
    assert np.all(geometry.body_fraction <= 1.0)
    assert np.all(np.isfinite(geometry.body_fraction))
    assert np.all(np.isfinite(geometry.centroids))
    assert np.all(np.isfinite(geometry.normals))
    assert geometry.total_fluid_volume + geometry.total_body_volume == pytest.approx(
        1.0, rel=1e-14
    )
    for axis in (0, 1):
        aperture = geometry.faces(axis)["aperture"]
        assert np.all((aperture >= 0.0) & (aperture <= 1.0))
        assert np.all(np.isfinite(aperture))

    empty = membership_body(
        lambda p: np.zeros(p.shape[1], dtype=bool), (0.0, 0.0), (1.0, 1.0)
    )
    no_body = CutCellGeometry(mesh, empty)
    assert no_body.total_body_volume == 0.0
    assert no_body.total_fluid_volume == pytest.approx(1.0, rel=1e-14)
    assert no_body.fluid_cells.all()
    assert not no_body.cut_cells.any()
    assert np.all(np.isfinite(no_body.centroids))
    for axis in (0, 1):
        assert np.all(no_body.faces(axis)["aperture"] == 1.0)
        assert np.all(no_body.boundary(axis)["aperture"] == 1.0)

    degenerate = implicit_body(lambda p: np.ones(p.shape[1]), (0.0, 0.5), (0.0, 0.5))
    empty_volume = CutCellGeometry(mesh, degenerate)
    assert empty_volume.total_body_volume == 0.0
    assert np.all(np.isfinite(empty_volume.volume_fraction))

    full = Rectangle((0.5, 0.5), (1.0, 1.0))
    filled = CutCellGeometry(mesh, full)
    assert filled.total_fluid_volume == 0.0
    assert filled.total_body_volume == pytest.approx(1.0, rel=1e-14)
    assert filled.body_cells.all()
    assert not filled.cut_cells.any()
    assert np.all(np.isfinite(filled.centroids))
    assert np.all(np.isfinite(filled.normals))
    for axis in (0, 1):
        assert np.all(filled.faces(axis)["aperture"] == 0.0)
        assert np.all(filled.boundary(axis)["aperture"] == 0.0)

    # one aligned cell filled completely, the rest fluid
    one_cell = CutCellGeometry(mesh, Rectangle((0.625, 0.875), (0.25, 0.25)))
    assert one_cell.body_cells.sum() == 1
    assert one_cell.body_fraction[indices := np.argmax(one_cell.body_fraction)] == 1.0
    assert one_cell.cell_centres[indices] == pytest.approx([0.625, 0.875])
    assert one_cell.centroids[indices] == pytest.approx([0.625, 0.875])
    assert np.all(np.isfinite(one_cell.centroids))

    # a circle tangent to grid faces and a corner: finite and non-negative
    tangent = CutCellGeometry(mesh, Circle((0.25, 0.25), 0.25))
    assert np.all(tangent.body_fraction >= 0.0)
    assert np.all(tangent.body_fraction <= 1.0)
    assert np.all(np.isfinite(tangent.body_fraction))
    assert tangent.total_body_volume == pytest.approx(np.pi * 0.25**2, rel=1e-3)


def test_markers_cut_faces_normals_and_cell_order() -> None:
    mesh = AMRHierarchy(base_shape=(8, 8))
    geometry = CutCellGeometry(mesh, Circle((0.5, 0.5), 0.25))
    points = np.array(
        [
            [0.75, 0.74, 0.76, 2.0, 0.5],
            [0.5, 0.5, 0.5, 0.5, 0.2],
        ]
    )
    assert geometry.in_body(points).tolist() == [True, True, False, False, False]
    assert geometry.in_fluid(points).tolist() == [False, False, True, False, True]
    assert geometry.locate(points)[3] == -1
    assert geometry.locate(points)[4] >= 0
    empty_points = np.empty((2, 0))
    assert geometry.in_body(empty_points).shape == (0,)
    assert geometry.in_fluid(empty_points).shape == (0,)
    assert geometry.locate(empty_points).shape == (0,)
    # boundary membership agrees with the shape's closed surface
    assert geometry.body_mask(points[:, :1]).tolist() == [True]

    cut = geometry.cut_cells
    assert cut.any()
    assert np.allclose(np.linalg.norm(geometry.normals[cut], axis=1), 1.0)
    radial = geometry.cell_centres[cut] - np.array([0.5, 0.5])
    assert np.all(np.sum(geometry.normals[cut] * radial, axis=1) > 0.0)
    assert np.all(geometry.normals[geometry.fluid_cells] == 0.0)
    assert np.all(geometry.normals[geometry.body_cells] == 0.0)
    domain_cells = (geometry.cell_centres >= 0.0) & (geometry.cell_centres <= 1.0)
    assert np.all(domain_cells)
    assert np.all((geometry.centroids >= 0.0) & (geometry.centroids <= 1.0))

    internal_cuts = geometry.cut_faces()
    assert sum(len(data["aperture"]) for data in internal_cuts.values()) > 0
    for data in internal_cuts.values():
        assert np.all(np.isfinite(data["centroid"]))
        assert np.all((data["aperture"] > 0.0) & (data["aperture"] < 1.0))
        assert np.all((data["centroid"] >= 0.0) & (data["centroid"] <= 1.0))

    # inverted body: the normal points into the fluid cavity
    inverted = CutCellGeometry(
        AMRHierarchy(base_shape=(8, 8)),
        Circle((0.5, 0.5), 0.25, inverted=True),
    )
    cut_inv = inverted.cut_cells
    assert cut_inv.any()
    radial_inv = inverted.cell_centres[cut_inv] - np.array([0.5, 0.5])
    assert np.all(np.sum(inverted.normals[cut_inv] * radial_inv, axis=1) < 0.0)

    # asymmetric single-cell body: the cell index and centroid follow axis order
    order_mesh = AMRHierarchy(base_shape=(4, 4))
    single = CutCellGeometry(order_mesh, Rectangle((0.625, 0.875), (0.25, 0.25)))
    expected = 2 * 4 + 3
    assert np.flatnonzero(single.body_cells).tolist() == [expected]
    assert single.cell_centres[expected] == pytest.approx([0.625, 0.875])

    order3 = CutCellGeometry(
        AMRHierarchy(base_shape=(2, 2, 2)),
        Cuboid((0.25, 0.75, 0.25), (0.5, 0.5, 0.5)),
    )
    expected_cell = np.flatnonzero(order3.body_cells)
    assert expected_cell.size == 1
    # base_shape (2, 2, 2): axis order (x, y, z), index x*4 + y*2 + z
    assert order3.cell_centres[expected_cell[0]] == pytest.approx([0.25, 0.75, 0.25])


def test_cylindrical_uses_ring_measure() -> None:
    cylindrical = AMRHierarchy(
        (16, 16), bounds=((0.5, 1.0), (0.0, 1.0)), geometry="cylindrical"
    )
    geometry = CutCellGeometry(cylindrical, Circle((0.7, 0.5), 0.1))
    assert geometry.total_fluid_volume + geometry.total_body_volume == pytest.approx(
        2.0 * np.pi * 0.5 * (1.0 - 0.25), rel=1e-12
    )
    assert geometry.total_body_volume == pytest.approx(
        2.0 * np.pi**2 * 0.7 * 0.1**2, rel=2e-2
    )
    periodic = AMRHierarchy(base_shape=(8, 8), periodic=(True, True))
    with pytest.raises(ValueError, match="inverted"):
        CutCellGeometry(periodic, Circle((0.5, 0.5), 0.2, inverted=True))

    # A linear measure weight: box integral of r, and centroid 2/3 r.
    body = from_simgeometry(Rectangle((0.5, 0.5), (1.0, 1.0)))
    fraction, centroid = measure_boxes(
        body,
        np.array([[0.0, 0.0]]),
        np.array([[1.0, 1.0]]),
        weight_axis=0,
    )
    assert fraction == pytest.approx(1.0)
    assert centroid[0, 0] == pytest.approx(2.0 / 3.0)
    assert centroid[0, 1] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="weight_axis"):
        measure_boxes(
            body, np.array([[0.1, 0.1]]), np.array([[0.9, 0.9]]), weight_axis=2
        )
    with pytest.raises(ValueError, match="weight_axis"):
        measure_boxes(
            body, np.array([[0.1, 0.1]]), np.array([[0.9, 0.9]]), weight_axis=0.5
        )


def test_mapped_cut_cells_measures_and_markers() -> None:
    n = 32
    radius = 0.2
    centre = (0.75, 0.0)
    annulus = AMRHierarchy(
        (n, 2 * n),
        bounds=((0.5, 1.0), (0.0, 2.0 * np.pi)),
        periodic=(False, True),
        map=AnnulusMap(2),
    )
    geometry = CutCellGeometry(annulus, Circle(centre, radius))
    assert geometry.total_body_volume == pytest.approx(np.pi * radius**2, rel=1.0e-3)
    assert geometry.interface_area.sum() == pytest.approx(
        2.0 * np.pi * radius, rel=1.0e-3
    )
    assert geometry.total_fluid_volume + geometry.total_body_volume == pytest.approx(
        0.75 * np.pi, rel=1.0e-12
    )
    assert np.all(np.abs(geometry.interface_vector.sum(axis=0)) < 1.0e-12)
    cut = np.flatnonzero(geometry.cut_cells)
    assert cut.size > 0
    assert np.allclose(np.linalg.norm(geometry.normals[cut], axis=1), 1.0, atol=1.0e-12)
    samples = geometry.interface_sample_point - np.array(centre)
    outward = np.sum(samples * geometry.interface_sample_normal, axis=1)
    assert np.all(outward > 0.0)
    for axis in range(2):
        for face in (geometry.faces(axis), geometry.boundary(axis)):
            assert np.all(face["aperture"] >= 0.0)
            assert np.all(face["aperture"] <= 1.0)
            assert np.all(face["open_area"] <= face["area"] + 1.0e-12)
            assert np.all(np.isfinite(face["centroid"]))
        assert np.all(geometry.boundary(axis)["aperture"] == 1.0)

    points = np.array([[0.75, 0.98, 0.2], [0.0, 0.0, 0.0]])
    assert geometry.in_body(points).tolist() == [True, False, False]
    assert geometry.in_fluid(points).tolist() == [False, True, False]
    charges = geometry.deposit(points, np.array([1.0, 2.0, 3.0]))
    assert charges.sum() == pytest.approx(2.0)
    values = np.arange(geometry.cells.num_cells, dtype=float)
    gathered = geometry.gather(points, values)
    assert gathered[0] == 0.0 and gathered[2] == 0.0
    assert gathered[1] == values[geometry.locate(points[:, 1:2])[0]]

    # A non-orthogonal map uses the full cofactor in cells, faces and interface.
    colella = AMRHierarchy(
        (n, n),
        bounds=((0.0, 1.0), (0.0, 1.0)),
        map=ColellaMap(2, amplitude=0.05),
    )
    mapped = CutCellGeometry(colella, Circle((0.52, 0.48), radius))
    assert mapped.total_body_volume == pytest.approx(np.pi * radius**2, rel=2.0e-3)
    assert mapped.interface_area.sum() == pytest.approx(
        2.0 * np.pi * radius, rel=1.0e-3
    )
    assert mapped.total_fluid_volume + mapped.total_body_volume == pytest.approx(
        1.0, rel=1.0e-12
    )
    assert np.all(np.abs(mapped.interface_vector.sum(axis=0)) < 1.0e-12)
    for axis in range(2):
        assert np.all(
            mapped.faces(axis)["open_area"] <= mapped.faces(axis)["area"] + 1.0e-12
        )

    # Three dimensions on the extruded annulus: a sphere inside the ring.
    spatial = AMRHierarchy(
        (8, 16, 8),
        bounds=((0.5, 1.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        periodic=(False, True, False),
        map=AnnulusMap(3),
    )
    sphere = CutCellGeometry(spatial, Sphere((0.75, 0.0, 0.5), 0.15))
    assert sphere.total_body_volume == pytest.approx(
        4.0 / 3.0 * np.pi * 0.15**3, rel=2.0e-2
    )
    assert sphere.interface_area.sum() == pytest.approx(
        4.0 * np.pi * 0.15**2, rel=2.0e-2
    )
    assert sphere.total_fluid_volume + sphere.total_body_volume == pytest.approx(
        0.75 * np.pi, rel=1.0e-12
    )
    assert np.all(np.abs(sphere.interface_vector.sum(axis=0)) < 1.0e-12)
    for axis in range(3):
        faces = sphere.faces(axis)
        assert np.all(faces["open_area"] <= faces["area"] + 1.0e-12)


def test_mapped_body_uses_lipschitz_classification() -> None:
    grid = (32, 64)
    bounds = ((0.5, 1.0), (0.0, 2.0 * np.pi))

    def measure(lipschitz: float | None):
        evaluated = 0

        def level(points: np.ndarray) -> np.ndarray:
            nonlocal evaluated
            evaluated += points.shape[1]
            return np.hypot(points[0] - 0.75, points[1]) - 0.2

        body = implicit_body(
            level, (0.55, -0.2), (0.95, 0.2), ndim=2, lipschitz=lipschitz
        )
        mesh = AMRHierarchy(
            base_shape=grid,
            bounds=bounds,
            periodic=(False, True),
            map=AnnulusMap(2),
        )
        geometry = CutCellGeometry(mesh, body)
        return geometry, evaluated

    reference, points_reference = measure(None)
    classified, points_classified = measure(1.0)
    # The pulled-back Lipschitz bound classifies whole boxes from their
    # centre values, cutting the level-set evaluations to under a third.
    assert points_classified < 0.5 * points_reference
    logical = classified._logical_body
    assert logical.lipschitz is not None
    rng = np.random.default_rng(4)
    first = np.vstack((rng.uniform(0.55, 0.95, 64), rng.uniform(0.0, 2.0 * np.pi, 64)))
    step = rng.normal(size=(2, 64)) * 0.01
    slope = np.abs(logical.level_set(first + step) - logical.level_set(first))
    distance = np.linalg.norm(step, axis=0)
    assert np.all(slope <= logical.lipschitz * distance + 1.0e-12)
    for name in (
        "volume_fraction",
        "body_fraction",
        "centroids",
        "normals",
        "interface_area",
        "interface_centroid",
        "interface_vector",
    ):
        np.testing.assert_allclose(
            getattr(classified, name), getattr(reference, name), atol=1.0e-12, rtol=0
        )
    for axis in range(2):
        for left, right in (
            (classified.faces(axis), reference.faces(axis)),
            (classified.boundary(axis), reference.boundary(axis)),
        ):
            for key in left:
                a, b = np.asarray(left[key]), np.asarray(right[key])
                if a.dtype == bool:
                    assert np.array_equal(a, b)
                else:
                    np.testing.assert_allclose(a, b, atol=1.0e-12, rtol=0)


def test_measure_boxes_api_and_validation() -> None:
    body = from_simgeometry(Circle((0.5, 0.5), 0.3))
    fraction, centroid = measure_boxes(
        body,
        np.array([[0.2, 0.2], [0.8, 0.8]]),
        np.array([[0.5, 0.5], [1.0, 1.0]]),
        order=6,
    )
    assert fraction.shape == (2,)
    assert centroid.shape == (2, 2)
    assert np.all((fraction >= 0.0) & (fraction <= 1.0))
    with pytest.raises(ValueError, match="one distinct axis"):
        measure_boxes(
            body,
            np.array([[0.0, 0.0]]),
            np.array([[1.0, 1.0]]),
            axes=(0, 0),
        )
    with pytest.raises(ValueError, match="order"):
        measure_boxes(
            body,
            np.array([[0.0, 0.0]]),
            np.array([[1.0, 1.0]]),
            order=0,
        )
    with pytest.raises(ValueError, match="samples"):
        measure_boxes(
            body,
            np.array([[0.0, 0.0]]),
            np.array([[1.0, 1.0]]),
            samples=0,
        )
    with pytest.raises(ValueError, match="upper box bound"):
        measure_boxes(
            body,
            np.array([[1.0, 0.0]]),
            np.array([[0.0, 1.0]]),
        )


def test_measure_boxes_line_faces_avoid_per_box_unique(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = from_simgeometry(Circle((0.5, 0.5), 0.3))
    n = 16
    edges = np.linspace(0.0, 1.0, n + 1)
    lower = edges[:-1, None]
    upper = edges[1:, None]
    original = embedded.np.unique
    calls = 0

    def counting(values, *args, **kwargs):
        nonlocal calls
        calls += 1
        return original(values, *args, **kwargs)

    monkeypatch.setattr(embedded.np, "unique", counting)
    fraction, centroid = measure_boxes(
        body, lower, upper, axes=(0,), fixed={1: np.full(n, 0.5)}
    )
    # Only the grouping of exact-line orientations sorts choices; whole boxes
    # need no per-box sorting.
    assert calls == 1
    expected = np.clip(
        np.minimum(upper[:, 0], 0.8) - np.maximum(lower[:, 0], 0.2), 0.0, None
    ) / (upper[:, 0] - lower[:, 0])
    np.testing.assert_allclose(fraction, expected, atol=1e-12)
    np.testing.assert_allclose(centroid[:, 1], 0.5)


def test_box_surface_skips_boxes_off_the_interface() -> None:
    evaluated: list[int] = []

    def level(points: np.ndarray) -> np.ndarray:
        evaluated.append(points.shape[1])
        return np.hypot(points[0] - 0.1, points[1] - 0.1) - 0.05

    body = implicit_body(level, (0.05, 0.05), (0.15, 0.15), ndim=2, lipschitz=1.0)
    n = 32
    edges = np.linspace(0.0, 1.0, n + 1)
    first = np.repeat(edges[:-1], n)
    second = np.tile(edges[:-1], n)
    lower = np.column_stack([first, second])
    upper = lower + (1.0 / n)
    area, moment = box_surface_measures(body, lower, upper, order=4, samples=4)
    assert area.sum() == pytest.approx(2.0 * np.pi * 0.05, rel=0.05)
    # A box far from the circle is skipped without a level-set evaluation.
    # Without the skip the 1024 boxes take over 50 000 points.
    assert sum(evaluated) < 20000
    assert not np.any(area[first > 0.5])
    assert not np.any(moment[first > 0.5])
    evaluated.clear()
    empty_quad = box_surface_quadrature(body, lower[:1], upper[:1], order=2, samples=2)
    assert not evaluated
    assert empty_quad[0].size == 0
    # A candidate is always sampled, even when it lies off the interface.
    candidate_quad = box_surface_quadrature(
        body,
        lower[:1],
        upper[:1],
        order=2,
        samples=2,
        candidates=np.array([True]),
    )
    assert evaluated
    assert candidate_quad[0].size == 0


def test_notch_domain_and_body_touching_domain_face() -> None:
    notch_mesh = AMRHierarchy(
        base_shape=(4, 4),
        base_boxes=(((0, 4), (0, 2)), ((0, 2), (2, 4))),
    )
    notch = CutCellGeometry(notch_mesh, Circle((0.5, 0.5), 0.2))
    assert notch.cells.num_cells == 12
    assert notch.cells.volumes.sum() == pytest.approx(0.75, rel=1e-14)
    assert notch.total_fluid_volume + notch.total_body_volume == pytest.approx(
        0.75, rel=1e-14
    )
    assert notch.total_body_volume == pytest.approx(
        3.0 / 4.0 * np.pi * 0.2**2, rel=1e-3
    )
    # a point in the notch is outside the domain: neither body nor fluid
    assert notch.in_body(np.array([[0.8], [0.8]])).tolist() == [False]
    assert notch.in_fluid(np.array([[0.8], [0.8]])).tolist() == [False]

    touching_mesh = AMRHierarchy(base_shape=(4, 4))
    touching = CutCellGeometry(touching_mesh, Rectangle((0.125, 0.5), (0.25, 0.5)))
    assert touching.total_body_volume == pytest.approx(0.125, abs=1e-15)
    boundary = touching.boundary(0)
    on_lower_face = boundary["plane"] == 0
    # the part of the lower domain face inside the body is closed
    assert boundary["aperture"][on_lower_face].tolist() == [1.0, 0.0, 0.0, 1.0]
    assert np.all(boundary["aperture"][~on_lower_face] == 1.0)
    assert np.all(np.isfinite(boundary["centroid"]))


def test_fluid_and_cut_face_centroids_match_analytic_moments() -> None:
    mesh = AMRHierarchy(base_shape=(4, 4))
    body = Rectangle((0.0625, 0.5), (0.125, 1.0))
    geometry = CutCellGeometry(mesh, body)
    cells = geometry.cells
    left = np.isclose(cells.centers[:, 0], 0.125)
    assert int(left.sum()) == 4
    assert np.allclose(geometry.volume_fraction[left], 0.5, atol=1e-12)
    # the fluid in each left-column cell is x in [0.125, 0.25], centroid x = 0.1875
    assert np.allclose(geometry.centroids[left, 0], 0.1875, atol=1e-12)
    assert np.allclose(geometry.centroids[left, 1], cells.centers[left, 1], atol=1e-12)
    # horizontal faces of the left column open on x in [0.125, 0.25]
    faces = geometry.faces(1)
    cut = (faces["aperture"] > 0.0) & (faces["aperture"] < 1.0)
    assert int(cut.sum()) == 3
    assert np.allclose(faces["aperture"][cut], 0.5, atol=1e-12)
    assert np.allclose(faces["centroid"][cut, 0], 0.1875, atol=1e-12)
    heights = np.asarray(mesh.node_positions(mesh.max_level, 1))
    assert np.allclose(
        faces["centroid"][cut, 1], heights[faces["plane"][cut]], atol=1e-12
    )
    listed = geometry.cut_faces(1)[1]
    assert len(listed["aperture"]) == 3
    assert np.allclose(listed["centroid"][:, 0], 0.1875, atol=1e-12)


def test_embedded_body_inverted_constructor_applies_inversion_once() -> None:
    def raw_level(points: np.ndarray) -> np.ndarray:
        return np.hypot(points[0] - 0.5, points[1] - 0.5) - 0.2

    def raw_contains(points: np.ndarray) -> np.ndarray:
        return raw_level(points) <= 0.0

    bounds = ((0.0, 0.0), (1.0, 1.0))
    plain = EmbeddedBody(
        2, bounds[0], bounds[1], raw_contains, level_set=raw_level, lipschitz=1.0
    )
    inverted = EmbeddedBody(
        2,
        bounds[0],
        bounds[1],
        raw_contains,
        level_set=raw_level,
        lipschitz=1.0,
        inverted=True,
    )
    assert not plain.inverted and inverted.inverted
    assert plain.contains_points(np.array([[0.5], [0.5]])).tolist() == [True]
    assert inverted.contains_points(np.array([[0.5], [0.5]])).tolist() == [False]
    assert inverted.contains_points(np.array([[0.05], [0.05]])).tolist() == [True]
    assert inverted.level_set(np.array([[0.5], [0.5]]))[0] > 0.0
    assert inverted.level_set(np.array([[0.05], [0.05]]))[0] < 0.0
    disc = np.pi * 0.2**2
    plain_geometry = CutCellGeometry(AMRHierarchy(base_shape=(8, 8)), plain)
    inverted_geometry = CutCellGeometry(AMRHierarchy(base_shape=(8, 8)), inverted)
    assert plain_geometry.total_body_volume == pytest.approx(disc, rel=2e-3)
    assert inverted_geometry.total_body_volume == pytest.approx(1.0 - disc, rel=2e-3)
    member_inverted = EmbeddedBody(2, bounds[0], bounds[1], raw_contains, inverted=True)
    assert not member_inverted.contains_points(np.array([[0.5], [0.5]]))[0]
    assert member_inverted.contains_points(np.array([[0.05], [0.05]]))[0]


def test_marker_membership_is_closed_on_cut_surfaces() -> None:
    mesh = AMRHierarchy(base_shape=(4, 4))
    rectangle = Rectangle((0.5, 0.5), (0.5, 0.5))
    polygon = Polygon([(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)])
    surface = np.array(
        [
            [0.5, 0.5, 0.25, 0.75, 0.5, 0.25, 0.75],
            [0.5, 0.25, 0.5, 0.5, 0.75, 0.25, 0.75],
        ]
    )
    outside = np.array([[0.5, 0.2, 0.8], [0.8, 0.5, 0.8]])
    for shape in (rectangle, polygon):
        geometry = CutCellGeometry(mesh, shape)
        assert geometry.in_body(surface).all()
        assert not geometry.in_fluid(surface).any()
        assert geometry.body_mask(surface).all()
        assert not geometry.in_body(outside).any()
        assert geometry.in_fluid(outside).all()
        mixed = np.hstack((surface, outside))
        assert (
            geometry.in_body(mixed).tolist()
            == [True] * surface.shape[1] + [False] * outside.shape[1]
        )


def test_boolean_and_inverted_shape_face_apertures() -> None:
    mesh = AMRHierarchy(base_shape=(4, 4))
    frame = Rectangle((0.5, 0.5), (1.0, 1.0)) - Rectangle((0.5, 0.5), (0.5, 0.5))
    geometry = CutCellGeometry(mesh, frame)
    assert geometry.total_body_volume == pytest.approx(0.75, abs=1e-14)
    assert np.all(np.isin(geometry.body_fraction, (0.0, 1.0)))
    for axis in (0, 1):
        assert np.all(geometry.boundary(axis)["aperture"] == 0.0)
        faces = geometry.faces(axis)
        assert np.all(np.isin(faces["aperture"], (0.0, 1.0)))
        assert int(np.sum(faces["aperture"] == 1.0)) >= 2
        assert int(np.sum(faces["aperture"] == 0.0)) > int(
            np.sum(faces["aperture"] == 1.0)
        )

    islands = Rectangle((0.125, 0.5), (0.25, 1.0)) | Rectangle(
        (0.875, 0.5), (0.25, 1.0)
    )
    union = CutCellGeometry(mesh, islands)
    assert union.total_body_volume == pytest.approx(0.5, abs=1e-14)
    assert np.all(np.isin(union.body_fraction, (0.0, 1.0)))
    for axis in (0, 1):
        faces = union.faces(axis)
        assert np.all(np.isin(faces["aperture"], (0.0, 1.0)))
        assert np.any(faces["aperture"] == 0.0)
        assert np.any(faces["aperture"] == 1.0)
    assert np.all(union.boundary(0)["aperture"] == 0.0)
    assert np.any(union.boundary(1)["aperture"] == 0.0)
    assert np.any(union.boundary(1)["aperture"] == 1.0)

    inverted = CutCellGeometry(
        AMRHierarchy(base_shape=(8, 8)), Circle((0.5, 0.5), 0.25, inverted=True)
    )
    assert inverted.total_body_volume == pytest.approx(1.0 - np.pi * 0.25**2, rel=1e-4)
    for axis in (0, 1):
        assert np.all(inverted.boundary(axis)["aperture"] == 0.0)
        aperture = inverted.faces(axis)["aperture"]
        assert aperture.min() == 0.0
        assert aperture.max() == 1.0
        assert np.any((aperture > 0.0) & (aperture < 1.0))


def test_3d_face_measures_and_cut_faces() -> None:
    geometry = CutCellGeometry(
        AMRHierarchy(base_shape=(8, 8, 8)), Sphere((0.5, 0.5, 0.5), 0.3)
    )
    for axis in range(3):
        faces = geometry.faces(axis)
        assert faces["aperture"].size > 0
        assert np.all((faces["aperture"] >= 0.0) & (faces["aperture"] <= 1.0))
        assert np.all(faces["open_area"] <= faces["area"] + 1e-14)
        assert np.all(np.isfinite(faces["centroid"]))
        boundary = geometry.boundary(axis)
        assert np.all(np.isfinite(boundary["centroid"]))
        assert boundary["area"].sum() == pytest.approx(2.0, rel=1e-13)
        cuts = geometry.cut_faces(axis)[axis]
        assert cuts["aperture"].size > 0
        assert np.all(np.isfinite(cuts["centroid"]))
