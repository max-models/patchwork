"""Given fields onto the spaces (interpolants, L² projection) and edge/face patch fields."""

import numpy as np
import pytest
import scipy.sparse as sparse
import scipy.sparse.linalg

from patchwork import (
    AMRHierarchy,
    CompositeCells,
    CompositeEdges,
    CompositeFaces,
    CompositeNodes,
    interpolate,
    project,
)

BOUNDS = ((0.0, 1.0), (0.0, 2.0), (0.0, 1.5))


def mesh_of(ndim: int, periodic=None, geometry: str = "cartesian") -> AMRHierarchy:
    if ndim == 1:
        mesh = AMRHierarchy(base_shape=(8,), bounds=BOUNDS[:1], periodic=periodic)
        mesh.add_patch(level=1, box=((4, 12),))
        mesh.add_patch(level=2, box=((12, 18),))
    elif ndim == 2:
        mesh = AMRHierarchy(
            base_shape=(8, 8), bounds=BOUNDS[:2], periodic=periodic, geometry=geometry
        )
        mesh.add_patch(level=1, box=((4, 12), (0, 10)))
        mesh.add_patch(level=2, box=((12, 18), (8, 16)))
    else:
        mesh = AMRHierarchy(base_shape=(8, 8, 8), bounds=BOUNDS, periodic=periodic)
        mesh.add_patch(level=1, box=((4, 12), (2, 10), (6, 14)))
        mesh.add_patch(level=2, box=((12, 18), (8, 16), (14, 22)))
    return mesh


def spaces(ndim: int, periodic=None, geometry: str = "cartesian"):
    mesh = mesh_of(ndim, periodic, geometry)
    nodes = CompositeNodes(mesh)
    edges = CompositeEdges(nodes)
    faces = CompositeFaces(edges) if ndim > 1 else None
    return mesh, nodes, edges, faces


def staggered_fields(mesh: AMRHierarchy, kind: str, prefix: str) -> list[str]:
    names = []
    for axis in range(mesh.ndim):
        name = f"{prefix}{'xyz'[axis]}"
        mesh.allocate_field(name, centering=f"{'xyz'[axis]}-{kind}")
        names.append(name)
    return names


# Patch fields -------------------------------------------------------------------#
@pytest.mark.parametrize(
    ("ndim", "periodic"),
    [(1, None), (2, None), (2, (False, True)), (3, None), (3, (False, True, False))],
)
def test_edge_values_go_to_the_patches_and_back(ndim, periodic) -> None:
    mesh, _, edges, _ = spaces(ndim, periodic)
    names = staggered_fields(mesh, "edge", "E")
    values = edges.reduction @ np.random.default_rng(0).random(edges.num_edges)
    edges.to_patches(values, names)
    assert np.allclose(edges.from_patches(names), values, rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    ("ndim", "periodic"), [(2, None), (2, (False, True)), (3, None)]
)
def test_face_values_go_to_the_patches_and_back(ndim, periodic) -> None:
    mesh, _, _, faces = spaces(ndim, periodic)
    names = staggered_fields(mesh, "face", "B")
    values = faces.reduction @ np.random.default_rng(1).random(faces.num_faces)
    faces.to_patches(values, names)
    assert np.allclose(faces.from_patches(names), values, rtol=0, atol=1e-14)


@pytest.mark.parametrize("ndim", [2, 3])
def test_a_uniform_field_has_its_components_as_the_means_on_every_patch(ndim) -> None:
    mesh, _, edges, faces = spaces(ndim)
    components = np.array([1.0, -2.0, 0.5][:ndim])
    field = lambda *x: tuple(c + 0 * x[0] for c in components)  # noqa: E731
    edge_names = staggered_fields(mesh, "edge", "E")
    face_names = staggered_fields(mesh, "face", "B")
    edges.to_patches(interpolate(edges, field), edge_names)
    faces.to_patches(interpolate(faces, field), face_names)
    for patch in mesh.patches:
        for axis in range(ndim):
            assert np.allclose(patch.field(edge_names[axis]).local, components[axis])
            assert np.allclose(patch.field(face_names[axis]).local, components[axis])


def test_a_coarse_patch_edge_under_finer_cells_takes_their_mean() -> None:
    mesh, _, edges, _ = spaces(2)
    names = staggered_fields(mesh, "edge", "E")
    edges.to_patches(interpolate(edges, lambda x, y: (x * x, y + 0 * x)), names)
    coarse = mesh.patches[0].field(names[0]).local
    # the x-edge of the base level from (4, 2) to (5, 2): covered by the level-1 patch
    h = 1.0 / 8
    exact = ((5 * h) ** 3 - (4 * h) ** 3) / 3 / h  # mean of x^2 along it
    assert coarse[4, 2] == pytest.approx(exact, rel=1e-12)


def test_patch_fields_are_checked() -> None:
    mesh, _, edges, faces = spaces(2)
    edge_names = staggered_fields(mesh, "edge", "E")
    face_names = staggered_fields(mesh, "face", "B")
    with pytest.raises(ValueError, match="one edge field per axis"):
        edges.to_patches(np.zeros(edges.num_edges), "Ex")
    with pytest.raises(ValueError, match="expected x-edge"):
        edges.from_patches(face_names)
    with pytest.raises(ValueError, match="values of the"):
        faces.to_patches(np.zeros(3), face_names)
    assert edges.from_patches(edge_names).shape == (edges.num_edges,)


# Interpolants -------------------------------------------------------------------#
def potential(*x):
    return np.sin(x[0]) * x[1] ** 2 + x[0] * x[-1]


def potential_gradient(*x):
    if len(x) == 2:
        return (np.cos(x[0]) * x[1] ** 2 + x[1], 2 * x[1] * np.sin(x[0]) + x[0])
    return (np.cos(x[0]) * x[1] ** 2 + x[2], 2 * x[1] * np.sin(x[0]), x[0])


@pytest.mark.parametrize("ndim", [2, 3])
def test_the_interpolants_commute_with_the_gradient(ndim) -> None:
    _, nodes, edges, _ = spaces(ndim)
    difference = edges.gradient @ interpolate(nodes, potential) - interpolate(
        edges, potential_gradient, order=8
    )
    assert np.abs(difference).max() < 1e-13


def test_the_interpolants_commute_with_the_curl_in_3d() -> None:
    _, _, edges, faces = spaces(3)

    def field(x, y, z):
        return (y * z**2, x**2 * z, x * y * z)

    def curl(x, y, z):
        return (x * z - x**2, y * z, 2 * x * z - z**2)

    difference = faces.curl @ interpolate(edges, field) - interpolate(faces, curl)
    assert np.abs(difference).max() < 1e-13


def test_the_interpolants_commute_with_the_2d_curl() -> None:
    mesh, _, edges, faces = spaces(2)

    def field(x, y):
        return (x * y**2, x**3 + y)

    cells = CompositeCells(mesh)
    curl = interpolate(cells, lambda x, y: 3 * x**2 - 2 * x * y)
    assert np.abs(faces.cell_curl() @ interpolate(edges, field) - curl).max() < 1e-13


@pytest.mark.parametrize("ndim", [2, 3])
def test_the_interpolants_commute_with_the_divergence(ndim) -> None:
    mesh, _, _, faces = spaces(ndim)

    def field(*x):
        return (x[0] ** 2 * x[1], x[1] * x[-1], x[-1] ** 3)[:ndim]

    def divergence(*x):
        if ndim == 2:
            return 2 * x[0] * x[1] + 2 * x[1]
        return 2 * x[0] * x[1] + x[2] + 3 * x[2] ** 2

    difference = faces.divergence @ interpolate(faces, field) - interpolate(
        CompositeCells(mesh), divergence
    )
    assert np.abs(difference).max() < 1e-13


def test_the_interpolants_check_their_inputs() -> None:
    _, nodes, edges, _ = spaces(2)
    with pytest.raises(ValueError, match="2 components"):
        interpolate(edges, lambda x, y: (x,))
    with pytest.raises(ValueError, match="at least 1"):
        interpolate(edges, potential_gradient, order=0)
    with pytest.raises(TypeError, match="CompositeNodes"):
        interpolate(nodes.hierarchy, potential)


# L2 projection --------------------------------------------------------------------#
def trilinear(x, y, z):
    return 1.0 + x - 2.0 * y + 3.0 * z + x * y - y * z + 2.0 * x * z + 5.0 * x * y * z


def trilinear_gradient(x, y, z):
    return (
        1.0 + y + 2.0 * z + 5.0 * y * z,
        -2.0 + x - z + 5.0 * x * z,
        3.0 - y + 2.0 * x + 5.0 * x * y,
    )


def test_the_projection_reproduces_fields_of_the_spaces() -> None:
    mesh, nodes, edges, faces = spaces(3)
    values = trilinear(*nodes.coordinates.T)
    assert np.abs(project(nodes, trilinear) - values).max() < 1e-12
    gradient = edges.reduction @ edges.gradient @ nodes.reduction @ values
    assert np.abs(project(edges, trilinear_gradient) - gradient).max() < 1e-12

    def uniform(x, y, z):
        return (1.0 + 0 * x, -2.0 + 0 * x, 0.5 + 0 * x)

    flux = faces.reduction @ interpolate(faces, uniform)
    assert np.abs(project(faces, uniform) - flux).max() < 1e-13
    cells = CompositeCells(mesh)
    assert np.allclose(project(cells, trilinear), interpolate(cells, trilinear))


def test_the_lumped_projection_is_close_and_the_ring_projection_differs() -> None:
    _, nodes, edges, _ = spaces(2, geometry="cylindrical")

    def field(r, z):
        return (np.cos(r) * z, r * r)

    consistent = project(edges, field)
    lumped = project(edges, field, lumped=True)
    rings = project(edges, field, metric="cylindrical")
    exact = edges.reduction @ interpolate(edges, field)
    assert np.abs(consistent - exact).max() < 2e-3
    assert np.abs(lumped - exact).max() < 3e-2
    assert np.abs(rings - exact).max() < 5e-3
    assert np.abs(rings - consistent).max() > 1e-6
    cells = CompositeCells(nodes.hierarchy)
    means = project(cells, lambda r, z: r, metric="cylindrical")
    # the ring mean of r over [a, b] is (2/3)(b^3 - a^3)/(b^2 - a^2)
    a = cells.centers[:, 0] - cells.sizes[:, 0] / 2
    b = a + cells.sizes[:, 0]
    expected = 2 / 3 * (b**3 - a**3) / (b**2 - a**2) * np.prod(cells.sizes, axis=1)
    assert np.allclose(means, expected, rtol=1e-12)


def test_the_cylindrical_metric_needs_an_rz_hierarchy() -> None:
    _, _, edges, _ = spaces(2)
    with pytest.raises(ValueError, match="r-z hierarchy"):
        project(edges, potential_gradient, metric="cylindrical")
    with pytest.raises(ValueError, match="metric must be one of"):
        edges.mass(metric="spherical")


def test_the_lumped_ring_projection_is_refused_on_the_axis() -> None:
    _, nodes, edges, faces = spaces(2, geometry="cylindrical")
    for space, field in ((nodes, potential), (edges, potential_gradient)):
        with pytest.raises(ValueError, match="axis"):
            project(space, field, lumped=True, metric="cylindrical")
    with pytest.raises(ValueError, match="axis"):
        project(faces, potential_gradient, lumped=True, metric="cylindrical")


# Mapped hierarchies ----------------------------------------------------------------#
def _mapped_mesh(ndim: int, map_name: str) -> AMRHierarchy:
    """A refined mapped mesh: the annulus or the smooth non-affine Colella map."""
    base = (4, 8, 4)[:ndim]
    periodic = (False, True, False)[:ndim]
    if map_name == "annulus":
        bounds = ((1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0))[:ndim]
        mesh = AMRHierarchy(
            base,
            bounds,
            periodic=periodic,
            map="annulus",  # type: ignore[arg-type]
        )
        box = ((2, 6), (4, 12), (2, 6))[:ndim]
    else:
        mesh = AMRHierarchy(base, map="colella")
        box = ((2, 6),) * ndim
    mesh.add_patch(level=1, box=box)
    return mesh


def _mapped_potential(mesh: AMRHierarchy, coefficients: np.ndarray):
    """A function linear in the logical coordinates (periodic angle excluded)."""

    def potential(*x):
        logical = mesh.logical_points(x)
        return sum(c * value for c, value in zip(coefficients, logical, strict=True))

    return potential


def _mapped_gradient(mesh: AMRHierarchy, coefficients: np.ndarray):
    """The physical gradient of `_mapped_potential`, ``J^{-T} c``."""

    def gradient(*x):
        logical = mesh.logical_points(x)
        jacobian = mesh.map.jacobian(logical)
        inverse = np.linalg.inv(np.moveaxis(jacobian, (0, 1), (-2, -1)))
        gradient = np.einsum("...io,i->o...", inverse, coefficients)
        return tuple(gradient[a] for a in range(mesh.ndim))

    return gradient


def _mapped_flux(mesh: AMRHierarchy, coefficients: np.ndarray):
    """A physical field with constant logical 2-form coefficients, ``J c / det J``."""

    def flux(*x):
        logical = mesh.logical_points(x)
        jacobian = mesh.map.jacobian(logical)
        determinant = mesh.map.det(logical)
        return tuple(
            np.einsum("ik,i->k", jacobian[a], coefficients) / determinant
            for a in range(mesh.ndim)
        )

    return flux


@pytest.mark.parametrize(
    ("ndim", "map_name"),
    [(2, "annulus"), (2, "colella"), (3, "annulus"), (3, "colella")],
)
def test_the_mapped_projection_reproduces_fields_of_the_spaces(
    ndim: int, map_name: str
) -> None:
    mesh = _mapped_mesh(ndim, map_name)
    nodes = CompositeNodes(mesh)
    edges = CompositeEdges(nodes)
    faces = CompositeFaces(edges)
    cells = CompositeCells(mesh)
    if map_name == "annulus":
        # no linear theta: the angle wraps around the seam
        order_coefficients = np.array([1.0, 0.0, 1.0])[:ndim]
        flux_coefficients = np.array([1.3, -0.7, 0.4])[:ndim]
    else:
        order_coefficients = np.array([1.0, -2.0, 0.5])[:ndim]
        flux_coefficients = np.array([1.3, -0.7, 0.4])[:ndim]
    potential = _mapped_potential(mesh, order_coefficients)
    values = interpolate(nodes, potential)
    nodes_result = project(nodes, potential, order=3)
    np.testing.assert_allclose(nodes_result, values, rtol=0.0, atol=1e-11)
    gradient = _mapped_gradient(mesh, order_coefficients)
    edge_exact = edges.reduction @ edges.gradient @ nodes.reduction @ values
    np.testing.assert_allclose(
        project(edges, gradient, order=3), edge_exact, rtol=0.0, atol=1e-11
    )
    flux = _mapped_flux(mesh, flux_coefficients)
    face_exact = faces.reduction @ interpolate(faces, flux, order=3)
    np.testing.assert_allclose(
        project(faces, flux, order=3), face_exact, rtol=0.0, atol=1e-11
    )
    source = lambda *x: potential(*x) ** 2  # noqa: E731
    np.testing.assert_allclose(
        project(cells, source, order=3),
        interpolate(cells, source, order=3),
        rtol=0.0,
        atol=1e-12,
    )


def test_the_mapped_projection_takes_the_lumped_mass() -> None:
    mesh = _mapped_mesh(2, "annulus")
    nodes = CompositeNodes(mesh)
    potential = _mapped_potential(mesh, np.array([1.0, 0.0]))
    exact = interpolate(nodes, potential)
    lumped = project(nodes, potential, lumped=True, order=3)
    reduction = sparse.csr_matrix(nodes.reduction)
    free = np.flatnonzero(~np.asarray(nodes.hanging))
    conforming = sparse.csr_matrix(reduction[:, free])
    system = sparse.csc_matrix(conforming.T @ nodes.mass(lumped=True) @ conforming)
    right = conforming.T @ (nodes.mass(lumped=False) @ exact)
    expected = conforming @ scipy.sparse.linalg.spsolve(system, right)
    np.testing.assert_allclose(lumped, expected, rtol=0.0, atol=1e-11)


def test_the_mapped_projection_refuses_the_cylindrical_metric() -> None:
    mesh = _mapped_mesh(2, "annulus")
    edges = CompositeEdges(CompositeNodes(mesh))
    with pytest.raises(ValueError, match="r-z hierarchy"):
        project(edges, lambda x, y: (y, x), metric="cylindrical")
