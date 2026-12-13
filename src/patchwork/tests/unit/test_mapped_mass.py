"""Mapped masses, measures and solvers on the annulus.

The blocks are checked against Gauss quadrature of the metric weights, a
uniform field's energy against the annulus volume, the Poisson and the
cell-centred operators against their analytic annulus solutions, and the de
Rham interpolants against the complex.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sparse
from scipy import special

from patchwork import (
    AMRHierarchy,
    CellOperator,
    CompositeCells,
    CompositeEdges,
    CompositeFaces,
    CompositeNodes,
    CurlCurl,
    Dirichlet,
    Neumann,
    NodalPoisson,
)
from patchwork.spaces.mapped import (
    edge_mass_blocks,
    face_mass_blocks,
    node_mass_blocks,
)
from patchwork.spaces.mass import corner_bits, edge_corners
from patchwork.spaces.projections import interpolate


def annulus(n: int = 4, height: int = 3, **kwargs: object) -> AMRHierarchy:
    """A ring, r in [1, 2], the full angle, z in [0, 1], with ``n, 2n, height`` cells."""
    return AMRHierarchy(
        (n, 2 * n, height),
        ((1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        periodic=(False, True, False),
        map="annulus",
        **kwargs,  # type: ignore[arg-type]
    )


def _cell(mesh: AMRHierarchy) -> tuple[np.ndarray, np.ndarray]:
    """The logical lower corner and span of the first leaf cell."""
    spacing = mesh.spacing(0)
    lower = np.array([[mesh.lower_bound[a] for a in range(mesh.ndim)]])
    span = np.array([spacing], dtype=float)
    return lower, span


def _quadrature(order: int = 12) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(order)
    grid = np.meshgrid(*([x] * 3), indexing="ij")
    weights = np.meshgrid(*([w] * 3), indexing="ij")
    return (
        0.5 * (np.stack([g.reshape(-1) for g in grid], axis=1) + 1.0),
        0.5**3 * np.prod([g.reshape(-1) for g in weights], axis=0),
    )


# The blocks ---------------------------------------------------------------------#
def test_the_node_mass_is_quadrature_of_the_metric_weight() -> None:
    mesh = annulus()
    lower, span = _cell(mesh)
    points, weights = _quadrature()
    logical = lower + span * points
    determinant = mesh.map.det(tuple(logical.T)) * np.prod(span)
    bits = corner_bits(3)
    basis = np.prod(
        np.where(bits[None, :, :] == 1, points[:, None, :], 1.0 - points[:, None, :]),
        axis=2,
    )
    reference = np.einsum("q,qi,qj->ij", determinant * weights, basis, basis)
    consistent = node_mass_blocks(mesh.map, lower, span, lumped=False, order=12)[0]
    np.testing.assert_allclose(consistent, reference, rtol=0.0, atol=1e-13)
    # the lumped block is the vertex rule: a diagonal of |K| sqrt(g)/2**3 per corner
    corners = corner_bits(3).astype(float)
    at = lower + span * corners
    reference = np.diag(mesh.map.det(tuple(at.T)) * np.prod(span) / 8.0)
    lumped = node_mass_blocks(mesh.map, lower, span, lumped=True, order=12)[0]
    np.testing.assert_allclose(lumped, reference, rtol=0.0, atol=1e-13)


def test_the_edge_mass_is_quadrature_of_the_metric_weight() -> None:
    mesh = annulus()
    lower, span = _cell(mesh)
    points, weights = _quadrature()
    logical = lower + span * points
    determinant = mesh.map.det(tuple(logical.T)) * np.prod(span)
    inverse = mesh.map.inverse_metric(tuple(logical.T))
    blocks = edge_mass_blocks(mesh.map, lower, span, lumped=False, order=12)[0]
    rng = np.random.default_rng(1)
    values = rng.normal(size=(3, 4))
    coefficient = np.zeros((3, points.shape[0]))
    for axis in range(3):
        bits = corner_bits(3)[[start for start, _ in edge_corners(3, axis)]]
        others = [a for a in range(3) if a != axis]
        basis = np.prod(
            np.where(
                bits[None, :, others] == 1,
                points[:, None, others],
                1.0 - points[:, None, others],
            ),
            axis=2,
        )
        for k in range(4):
            coefficient[axis] += values[axis, k] * basis[:, k] / span[0, axis]
    reference = np.sum(
        weights
        * determinant
        * np.einsum("aq,abq,bq->q", coefficient, inverse, coefficient)
    )
    assert np.isclose(
        np.einsum("ij,i,j->", blocks, values.ravel(), values.ravel()),
        reference,
        rtol=1e-12,
    )

    # the lumped block is the vertex rule of the same weight
    vertex = corner_bits(3).astype(float)
    logical = lower + span * vertex
    determinant = mesh.map.det(tuple(logical.T)) * np.prod(span) / 8.0
    inverse = mesh.map.inverse_metric(tuple(logical.T))
    points = vertex
    coefficient = np.zeros((3, points.shape[0]))
    for axis in range(3):
        bits = corner_bits(3)[[start for start, _ in edge_corners(3, axis)]]
        others = [a for a in range(3) if a != axis]
        basis = np.prod(
            np.where(
                bits[None, :, others] == 1,
                points[:, None, others],
                1.0 - points[:, None, others],
            ),
            axis=2,
        )
        for k in range(4):
            coefficient[axis] += values[axis, k] * basis[:, k] / span[0, axis]
    reference = np.sum(
        determinant * np.einsum("aq,abq,bq->q", coefficient, inverse, coefficient)
    )
    lumped = edge_mass_blocks(mesh.map, lower, span, lumped=True)[0]
    assert np.isclose(
        np.einsum("ij,i,j->", lumped, values.ravel(), values.ravel()),
        reference,
        rtol=1e-12,
    )


def test_the_face_mass_is_quadrature_of_the_metric_weight() -> None:
    mesh = annulus()
    lower, span = _cell(mesh)
    points, weights = _quadrature()
    logical = lower + span * points
    determinant = mesh.map.det(tuple(logical.T))
    metric = mesh.map.metric(tuple(logical.T))
    blocks = face_mass_blocks(mesh.map, lower, span, lumped=False, order=12)[0]
    rng = np.random.default_rng(2)
    values = rng.normal(size=(3, 2))
    coefficient = np.zeros((3, points.shape[0]))
    for axis in range(3):
        for side in range(2):
            hat = 1.0 - points[:, axis] if side == 0 else points[:, axis]
            coefficient[axis] += values[axis, side] * hat
    reference = 0.0
    areas = np.prod(span, axis=1)[0] / span[0]
    for a in range(3):
        for b in range(3):
            reference += np.sum(
                weights
                * determinant
                * np.prod(span)
                * metric[a, b]
                * coefficient[a]
                * coefficient[b]
                / (areas[a] * areas[b] * determinant**2)
            )
    assert np.isclose(
        np.einsum("ij,i,j->", blocks, values.ravel(), values.ravel()),
        reference,
        rtol=1e-12,
    )

    # the lumped block is the vertex rule of the same 2-form weight
    vertex = corner_bits(3).astype(float)
    at = lower + span * vertex
    determinant = mesh.map.det(tuple(at.T))
    metric = mesh.map.metric(tuple(at.T))
    areas = np.prod(span, axis=1)[0] / span[0]
    coefficient = np.zeros((3, at.shape[0]))
    for axis in range(3):
        for side in range(2):
            hat = 1.0 - vertex[:, axis] if side == 0 else vertex[:, axis]
            coefficient[axis] += values[axis, side] * hat
    reference = 0.0
    for a in range(3):
        for b in range(3):
            reference += np.sum(
                (1.0 / 8.0)
                * determinant
                * np.prod(span)
                * metric[a, b]
                * coefficient[a]
                * coefficient[b]
                / (areas[a] * areas[b] * determinant**2)
            )
    lumped = face_mass_blocks(mesh.map, lower, span, lumped=True)[0]
    assert np.isclose(
        np.einsum("ij,i,j->", lumped, values.ravel(), values.ravel()),
        reference,
        rtol=1e-12,
    )


def test_a_uniform_field_has_the_annulus_volume() -> None:
    mesh = annulus()
    volume = np.pi * (2.0**2 - 1.0**2) * 1.0
    nodes = CompositeNodes(mesh)
    cells = CompositeCells(mesh)
    assert np.isclose(cells.volumes.sum(), volume, rtol=1e-12)
    assert np.isclose(nodes.volumes.sum(), volume, rtol=1e-12)
    one = np.ones(nodes.num_nodes)
    assert np.isclose(one @ nodes.mass(lumped=False) @ one, volume, rtol=1e-12)
    # a constant 0-form on the cells: its mass is the volume too
    assert np.isclose(one @ nodes.mass(lumped=True) @ one, volume, rtol=1e-12)


def test_marker_operations_are_refused_on_a_mapped_hierarchy() -> None:
    mesh = annulus()
    nodes = CompositeNodes(mesh)
    points = np.array([[1.2], [0.4], [0.5]])
    with pytest.raises(NotImplementedError, match="Jacobian"):
        nodes.deposit(points, np.array([1.0]))
    edges = CompositeEdges(nodes)
    with pytest.raises(NotImplementedError, match="Jacobian"):
        edges.gather(points, np.zeros(edges.num_edges))


# The solvers --------------------------------------------------------------------#
def _log_solution(radius: np.ndarray) -> np.ndarray:
    return np.log(radius) / np.log(2.0)


def test_the_vacuum_annulus_converges_at_second_order() -> None:
    errors = []
    for n in (4, 8, 16):
        mesh = annulus(n, max(1, n // 2))
        nodes = CompositeNodes(mesh)
        radius = np.hypot(nodes.coordinates[:, 0], nodes.coordinates[:, 1])
        faces = {
            "x_lower": Dirichlet(0.0),
            "x_upper": Dirichlet(1.0),
            "z_lower": Neumann(0.0),
            "z_upper": Neumann(0.0),
        }
        solver = NodalPoisson(mesh, faces=faces, backend="lu")
        potential = solver.solve(source=np.zeros(nodes.num_nodes))
        errors.append(np.sqrt(np.mean((potential - _log_solution(radius)) ** 2)))
    assert errors[0] / errors[1] > 2.8 and errors[1] / errors[2] > 2.8


def test_the_cell_operator_converges_on_the_annulus() -> None:
    errors = []
    a, b = 1.0, 2.0
    constant = (b * b - a * a) / (4.0 * np.log(b / a))
    offset = a * a / 4.0 - constant * np.log(a)
    for n in (4, 8, 16):
        mesh = annulus(n, max(1, n // 2))
        faces = {
            "x_lower": Dirichlet(0.0),
            "x_upper": Dirichlet(0.0),
            "z_lower": Neumann(0.0),
            "z_upper": Neumann(0.0),
        }
        solver = CellOperator(mesh, faces=faces)
        values = solver.solve(np.ones(solver.cells.num_cells))
        radius = np.hypot(solver.cells.centers[:, 0], solver.cells.centers[:, 1])
        exact = -(radius**2) / 4.0 + constant * np.log(radius) + offset
        errors.append(np.sqrt(np.mean((values - exact) ** 2)))
    assert errors[1] / errors[2] > 2.8


def test_the_curl_curl_assembles_the_mapped_masses() -> None:
    solver = CurlCurl(annulus(4, 3), beta=1.0, solver="lu")
    edges, faces = solver.edges, solver.faces
    operator = faces.curl.T @ faces.mass(lumped=True) @ faces.curl + edges.mass(
        lumped=True, weight=1.0
    )
    reduction = sparse.csr_matrix(edges.reduction)
    full = sparse.csr_matrix(reduction.T @ operator @ reduction)
    np.testing.assert_array_equal(
        solver.matrix.toarray(), full[solver.free][:, solver.free].toarray()
    )


def test_the_identity_map_keeps_the_curl_curl_bit_for_bit() -> None:
    first = AMRHierarchy((4, 4, 4))
    second = AMRHierarchy((4, 4, 4), map="identity")
    left = CurlCurl(first, beta=1.0, solver="lu")
    right = CurlCurl(second, beta=1.0, solver="lu")
    np.testing.assert_array_equal(left.matrix.toarray(), right.matrix.toarray())
    np.testing.assert_array_equal(
        left.edges.mass(lumped=True).toarray(),
        right.edges.mass(lumped=True).toarray(),
    )


def test_the_de_rham_complex_commutes_on_the_annulus() -> None:
    mesh = annulus(4, 3)
    mesh.add_patch(level=1, box=((0, 2), (2, 6), (0, 2)))
    nodes = CompositeNodes(mesh)
    edges = CompositeEdges(nodes)
    faces = CompositeFaces(edges)

    phi = interpolate(nodes, lambda x, y, z: x * x - y * y + 0.5 * z * z, order=8)
    grad = interpolate(edges, lambda x, y, z: (2.0 * x, -2.0 * y, z), order=8)
    np.testing.assert_allclose(edges.gradient @ phi, grad, rtol=0.0, atol=1e-13)

    def vector(x, y, z):
        return -y, x, 0.5 * z

    a = interpolate(edges, vector, order=8)
    b = interpolate(
        faces,
        lambda x, y, z: (np.zeros_like(x), np.zeros_like(x), 2.0 + 0.0 * x),
        order=8,
    )
    np.testing.assert_allclose(faces.curl @ a, b, rtol=0.0, atol=1e-13)


def test_a_bessel_mode_commutes_with_the_curl() -> None:
    """A coaxial mode ``A_theta = J_1(k r) + c Y_1(k r)`` on the annulus."""
    mesh = annulus(4, 3)
    a, b = 1.0, 2.0
    k = 5.0
    scale = special.jv(1, k * a) * special.yv(1, k * b) - special.yv(
        1, k * a
    ) * special.jv(1, k * b)
    scale = -special.jv(1, k * a) / scale
    nodes = CompositeNodes(mesh)
    edges = CompositeEdges(nodes)
    faces = CompositeFaces(edges)

    def radial(x, y):
        radius = np.hypot(x, y)
        return radius, special.jv(1, k * radius) + scale * special.yv(1, k * radius)

    def vector(x, y, z):
        radius, theta = radial(x, y)
        angle = np.arctan2(y, x)
        return -np.sin(angle) * theta, np.cos(angle) * theta, np.zeros_like(radius)

    def curl(x, y, z):
        radius, _ = radial(x, y)
        values = k * (special.jv(0, k * radius) + scale * special.yv(0, k * radius))
        return np.zeros_like(radius), np.zeros_like(radius), values

    values = interpolate(edges, vector, order=12)
    flux = interpolate(faces, curl, order=12)
    np.testing.assert_allclose(faces.curl @ values, flux, rtol=0.0, atol=1e-13)
