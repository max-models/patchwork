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
from scipy.optimize import brentq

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
from patchwork.solvers.cell_operator import CellMultigridBackend
from patchwork.spaces.boundaries import faces_of
from patchwork.spaces.mapped import (
    cell_volumes as mapped_cell_volumes,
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


def _edge_basis(points: np.ndarray, axis: int) -> np.ndarray:
    bits = corner_bits(3)[[start for start, _ in edge_corners(3, axis)]]
    others = [a for a in range(3) if a != axis]
    return np.prod(
        np.where(
            bits[None, :, others] == 1,
            points[:, None, others],
            1.0 - points[:, None, others],
        ),
        axis=2,
    )


def _face_basis(points: np.ndarray, axis: int) -> np.ndarray:
    return np.stack((1.0 - points[:, axis], points[:, axis]), axis=1)


def test_the_edge_mass_is_quadrature_of_the_metric_weight() -> None:
    mesh = annulus()
    lower, span = _cell(mesh)
    for lumped, points, weights in (
        (False, *_quadrature(12)),
        (True, corner_bits(3).astype(float), np.full(8, 1.0 / 8.0)),
    ):
        logical = lower + span * points
        measure = mesh.map.det(tuple(logical.T)) * np.prod(span)
        inverse = mesh.map.inverse_metric(tuple(logical.T))
        basis = [_edge_basis(points, axis) for axis in range(3)]
        reference = np.zeros((12, 12))
        for a in range(3):
            for b in range(3):
                weight = weights * measure * inverse[a, b] / (span[0, a] * span[0, b])
                reference[a * 4 : (a + 1) * 4, b * 4 : (b + 1) * 4] = np.einsum(
                    "q,qi,qj->ij", weight, basis[a], basis[b]
                )
        blocks = edge_mass_blocks(mesh.map, lower, span, lumped=lumped, order=12)[0]
        np.testing.assert_allclose(blocks, reference, rtol=0.0, atol=1e-13)


def test_the_face_mass_is_quadrature_of_the_metric_weight() -> None:
    mesh = annulus()
    lower, span = _cell(mesh)
    areas = np.prod(span) / span[0]
    for lumped, points, weights in (
        (False, *_quadrature(12)),
        (True, corner_bits(3).astype(float), np.full(8, 1.0 / 8.0)),
    ):
        logical = lower + span * points
        determinant = mesh.map.det(tuple(logical.T))
        measure = determinant * np.prod(span)
        metric = mesh.map.metric(tuple(logical.T))
        basis = [_face_basis(points, axis) for axis in range(3)]
        reference = np.zeros((6, 6))
        for a in range(3):
            for b in range(3):
                weight = (
                    weights
                    * measure
                    * metric[a, b]
                    / (areas[a] * areas[b] * determinant**2)
                )
                reference[2 * a : 2 * (a + 1), 2 * b : 2 * (b + 1)] = np.einsum(
                    "q,qi,qj->ij", weight, basis[a], basis[b]
                )
        blocks = face_mass_blocks(mesh.map, lower, span, lumped=lumped, order=12)[0]
        np.testing.assert_allclose(blocks, reference, rtol=0.0, atol=1e-13)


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


def test_the_node_deposit_of_a_point_charge_is_logical() -> None:
    mesh = AMRHierarchy(
        (4, 8),
        ((1.0, 2.0), (0.0, 2.0 * np.pi)),
        periodic=(False, True),
        map="annulus",
    )
    nodes = CompositeNodes(mesh)
    rng = np.random.default_rng(0)
    points = np.array([[1.0], [0.0]]) + rng.random((2, 40)) * np.array(
        [[1.0], [2.0 * np.pi]]
    )
    points[1] = np.clip(points[1], 0.0, 2.0 * np.pi - 1e-9)
    charges = rng.random(40)
    deposited = nodes.deposit(points, charges, logical=True)
    # the physical points of the same markers give the same charge
    physical = np.stack(mesh.map.physical(tuple(points)))
    assert np.allclose(nodes.deposit(physical, charges), deposited, atol=1e-10)
    # the charge is kept, and its first moment is the logical one: no Jacobian
    assert np.isclose(deposited.sum(), charges.sum(), rtol=1e-13)
    # (the periodic angle's seam nodes are separate nodes, so the moment holds there too)
    radial = deposited @ (mesh.bounds[0][0] + nodes.lattice[:, 0] * mesh.spacing(0)[0])
    assert np.isclose(radial, charges @ points[0], rtol=1e-12)


def test_marker_gather_is_refused_on_a_mapped_hierarchy() -> None:
    mesh = annulus()
    nodes = CompositeNodes(mesh)
    points = np.array([[1.2], [0.4], [0.5]])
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
    """The coaxial Dirichlet mode of an annulus, ``A_theta(a) = A_theta(b) = 0``.

    $A_\\theta = J_1(k r) + c\\,Y_1(k r)$ with $k$ the first root of the
    Dirichlet condition and $c$ chosen to vanish at $r = a$; on a refined
    mapped mesh its curl is the flux of $B_z = k (J_0 + c Y_0)$ to 1e-13.
    """
    mesh = annulus(4, 3)
    mesh.add_patch(level=1, box=((0, 2), (2, 6), (0, 2)))
    a, b = 1.0, 2.0

    def cross(k: float) -> float:
        return special.jv(1, k * a) * special.yv(1, k * b) - special.yv(
            1, k * a
        ) * special.jv(1, k * b)

    k = brentq(cross, 3.0, 4.0)
    scale = -special.jv(1, k * a) / special.yv(1, k * a)

    def mode(radius):
        return special.jv(1, k * radius) + scale * special.yv(1, k * radius)

    assert abs(mode(a)) < 1e-12 and abs(mode(b)) < 1e-12
    nodes = CompositeNodes(mesh)
    edges = CompositeEdges(nodes)
    faces = CompositeFaces(edges)

    def vector(x, y, z):
        radius = np.hypot(x, y)
        angle = np.arctan2(y, x)
        tangential = mode(radius)
        return (
            -np.sin(angle) * tangential,
            np.cos(angle) * tangential,
            np.zeros_like(radius),
        )

    def curl(x, y, z):
        radius = np.hypot(x, y)
        values = k * (special.jv(0, k * radius) + scale * special.yv(0, k * radius))
        return np.zeros_like(radius), np.zeros_like(radius), values

    values = interpolate(edges, vector, order=12)
    flux = interpolate(faces, curl, order=12)
    np.testing.assert_allclose(faces.curl @ values, flux, rtol=0.0, atol=1e-13)


def test_a_mapped_2d_cell_operator_converges() -> None:
    errors = []
    for n in (4, 8, 16):
        mesh = AMRHierarchy(
            (n, 2 * n),
            ((1.0, 2.0), (0.0, 2.0 * np.pi)),
            periodic=(False, True),
            map="annulus",
        )
        faces = {"x_lower": Dirichlet(0.0), "x_upper": Dirichlet(1.0)}
        solver = CellOperator(mesh, faces=faces)
        values = solver.solve(np.zeros(solver.cells.num_cells))
        radius = np.hypot(solver.cells.centers[:, 0], solver.cells.centers[:, 1])
        errors.append(np.sqrt(np.mean((values - np.log(radius) / np.log(2.0)) ** 2)))
    assert errors[0] / errors[1] > 2.8 and errors[1] / errors[2] > 2.8


def test_a_mapped_cell_operator_takes_symmetric_coarse_fine_faces_only() -> None:
    mesh = AMRHierarchy(
        (4, 8),
        ((1.0, 2.0), (0.0, 2.0 * np.pi)),
        periodic=(False, True),
        map="annulus",
    )
    mesh.add_patch(level=1, box=((2, 6), (4, 12)))
    default = CellOperator(mesh)
    assert default.coarse_fine == "symmetric"
    explicit = CellOperator(mesh, coarse_fine="symmetric")
    np.testing.assert_array_equal(default.matrix.toarray(), explicit.matrix.toarray())
    assert abs(default.matrix - default.matrix.T).max() < 1e-12
    with pytest.raises(NotImplementedError, match="symmetric"):
        CellOperator(mesh, coarse_fine="conservative")


@pytest.mark.parametrize("name", ["colella", "core_disc", "tokamak"])
def test_the_cell_operator_converges_on_linear_fields_on_non_orthogonal_maps(
    name: str,
) -> None:
    """The reconstructed physical gradient is consistent across kinks and curved faces."""
    errors = []
    for n in (12, 24):
        mesh = AMRHierarchy((n, n), ((0.0, 1.0), (0.0, 1.0)), map=name)
        faces = {
            f"{a}_{e}": Dirichlet(lambda x, y: x + 2.0 * y)
            for a in "xy"
            for e in ("lower", "upper")
        }
        solver = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
        points = solver.cells.centers
        difference = solver.solve(lambda x, y: x + 2.0 * y) - (
            points[:, 0] + 2.0 * points[:, 1]
        )
        volumes = solver.cells.volumes
        errors.append(np.sqrt(np.sum(difference**2 * volumes) / volumes.sum()))
    assert errors[0] < 1.0e-12 or errors[0] / errors[1] > 3.7


def test_the_cell_operator_mixed_faces_on_a_non_orthogonal_map_are_exact_for_linear_fields() -> (
    None
):
    """Dirichlet on x and Neumann outward gradients on y reproduce a linear field."""
    mesh = AMRHierarchy((12, 12), ((0.0, 1.0), (0.0, 1.0)), map="colella")
    faces = {
        "x_lower": Dirichlet(lambda x, y: x + 2.0 * y),
        "x_upper": Dirichlet(lambda x, y: x + 2.0 * y),
        "y_lower": Neumann(-2.0),
        "y_upper": Neumann(2.0),
    }
    solver = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
    points = solver.cells.centers
    difference = solver.solve(lambda x, y: x + 2.0 * y) - (
        points[:, 0] + 2.0 * points[:, 1]
    )
    assert np.max(np.abs(difference)) < 1.0e-10


@pytest.mark.parametrize("name", ["colella", "core_disc", "tokamak"])
def test_the_cell_operator_converges_at_second_order_on_non_orthogonal_maps(
    name: str,
) -> None:
    def exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.sin(0.7 * x + 0.3 * y)

    def source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (0.7**2 + 0.3**2) * np.sin(0.7 * x + 0.3 * y)

    errors = []
    for n in (12, 24):
        mesh = AMRHierarchy((n, n), ((0.0, 1.0), (0.0, 1.0)), map=name)
        faces = {f"{a}_{e}": Dirichlet(exact) for a in "xy" for e in ("lower", "upper")}
        solver = CellOperator(mesh, faces=faces, backend="lu")
        points = solver.cells.centers
        difference = solver.solve(source) - exact(points[:, 0], points[:, 1])
        volumes = solver.cells.volumes
        errors.append(np.sqrt(np.sum(difference**2 * volumes) / volumes.sum()))
    assert errors[0] / errors[1] > 3.7


def test_a_non_orthogonal_cell_operator_takes_variable_diffusion_and_complex_reaction() -> (
    None
):
    def exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.sin(np.pi * x) * np.sin(np.pi * y)

    def diffusion(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return 1.0 + 0.5 * x

    reaction = 1j + 0.5

    def source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (
            -0.5 * np.pi * np.cos(np.pi * x) * np.sin(np.pi * y)
            + diffusion(x, y) * 2.0 * np.pi**2 * exact(x, y)
            + reaction * exact(x, y)
        )

    errors = []
    for n in (16, 32):
        mesh = AMRHierarchy((n, n), ((0.0, 1.0), (0.0, 1.0)), map="colella")
        faces = {f"{a}_{e}": Dirichlet(exact) for a in "xy" for e in ("lower", "upper")}
        solver = CellOperator(
            mesh,
            diffusion=diffusion,
            reaction=reaction,
            faces=faces,
            backend="lu",
        )
        points = solver.cells.centers
        difference = solver.solve(source) - exact(points[:, 0], points[:, 1])
        volumes = solver.cells.volumes
        errors.append(
            np.sqrt(np.sum(np.abs(difference) ** 2 * volumes) / volumes.sum())
        )
    assert errors[0] / errors[1] > 3.7


def test_a_non_orthogonal_cell_operator_takes_periodic_axes() -> None:
    """The square ring is non-orthogonal and periodic around its angle."""

    def exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.sin(0.7 * x + 0.3 * y)

    def source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return ((0.7**2 + 0.3**2) + 1.0) * exact(x, y)

    errors = []
    for n in (16, 32):
        mesh = AMRHierarchy((n, 2 * n), periodic=(False, True), map="square_ring")
        faces = {
            "x_lower": Dirichlet(exact),
            "x_upper": Dirichlet(exact),
        }
        solver = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
        points = solver.cells.centers
        difference = solver.solve(source) - exact(points[:, 0], points[:, 1])
        volumes = solver.cells.volumes
        errors.append(np.sqrt(np.sum(difference**2 * volumes) / volumes.sum()))
    assert errors[0] / errors[1] > 3.2


def test_a_non_orthogonal_cell_operator_converges_on_coarse_fine_faces() -> None:
    """A refined patch on the Colella map keeps second order."""

    def exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.sin(0.7 * x + 0.3 * y)

    def source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return ((0.7**2 + 0.3**2) + 1.0) * exact(x, y)

    errors = []
    for n in (8, 16):
        mesh = AMRHierarchy((n, n), ((0.0, 1.0), (0.0, 1.0)), map="colella")
        mesh.add_patch(level=1, box=((n // 2, 3 * n // 2), (n // 2, 3 * n // 2)))
        faces = {f"{a}_{e}": Dirichlet(exact) for a in "xy" for e in ("lower", "upper")}
        solver = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
        assert np.array_equal(np.unique(solver.cells.level), [0, 1])
        points = solver.cells.centers
        difference = solver.solve(source) - exact(points[:, 0], points[:, 1])
        volumes = solver.cells.volumes
        errors.append(np.sqrt(np.sum(difference**2 * volumes) / volumes.sum()))
    assert errors[0] / errors[1] > 3.5


@pytest.mark.parametrize("ratio", [3, (2, 4)], ids=["3", "2x4"])
def test_a_non_orthogonal_cell_operator_converges_with_other_refinement_ratios(
    ratio: int | tuple[int, int],
) -> None:
    """Ratio 3 and a per-axis (2, 4) patch keep second order on the Colella map."""

    def exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.sin(0.7 * x + 0.3 * y)

    def source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return ((0.7**2 + 0.3**2) + 1.0) * exact(x, y)

    x_ratio, y_ratio = (ratio, ratio) if isinstance(ratio, int) else ratio
    errors = []
    for n in (6, 12):
        mesh = AMRHierarchy(
            (n, n),
            ((0.0, 1.0), (0.0, 1.0)),
            refinement_ratio=ratio,
            map="colella",
        )
        mesh.add_patch(
            level=1,
            box=(
                (x_ratio * (n // 3), x_ratio * (2 * n // 3)),
                (y_ratio * (n // 3), y_ratio * (2 * n // 3)),
            ),
        )
        faces = {f"{a}_{e}": Dirichlet(exact) for a in "xy" for e in ("lower", "upper")}
        solver = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
        assert np.array_equal(np.unique(solver.cells.level), [0, 1])
        points = solver.cells.centers
        difference = solver.solve(source) - exact(points[:, 0], points[:, 1])
        volumes = solver.cells.volumes
        errors.append(np.sqrt(np.sum(difference**2 * volumes) / volumes.sum()))
    assert errors[0] / errors[1] > 3.5


@pytest.mark.parametrize("ratio", [2, (2, 3)], ids=["2", "2x3"])
def test_a_non_orthogonal_cell_operator_converges_with_a_one_cell_coarse_strip(
    ratio: int | tuple[int, int],
) -> None:
    """A patch leaving one coarse cell at each wall keeps second order."""

    def exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.sin(0.7 * x + 0.3 * y)

    def source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return ((0.7**2 + 0.3**2) + 1.0) * exact(x, y)

    x_ratio, y_ratio = (ratio, ratio) if isinstance(ratio, int) else ratio
    errors = []
    for n in (8, 16):
        mesh = AMRHierarchy(
            (n, n),
            ((0.0, 1.0), (0.0, 1.0)),
            refinement_ratio=ratio,
            map="colella",
        )
        mesh.add_patch(
            level=1,
            box=((x_ratio, (n - 1) * x_ratio), (0, n * y_ratio)),
        )
        faces = {f"{a}_{e}": Dirichlet(exact) for a in "xy" for e in ("lower", "upper")}
        solver = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
        assert np.array_equal(np.unique(solver.cells.level), [0, 1])
        points = solver.cells.centers
        difference = solver.solve(source) - exact(points[:, 0], points[:, 1])
        volumes = solver.cells.volumes
        errors.append(np.sqrt(np.sum(difference**2 * volumes) / volumes.sum()))
    assert errors[0] / errors[1] > 3.5


@pytest.mark.parametrize("name", ["colella", "core_disc", "tokamak"])
def test_a_non_orthogonal_cell_operator_solves_after_adaptive_regrid(name: str) -> None:
    """Regridding a non-orthogonal map to a one-cell coarse strip keeps second order."""

    def exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.sin(0.7 * x + 0.3 * y)

    def source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return ((0.7**2 + 0.3**2) + 1.0) * exact(x, y)

    errors = []
    for n in (12, 24):
        mesh = AMRHierarchy((n, n), ((0.0, 1.0), (0.0, 1.0)), map=name)
        mesh.allocate_field("u", halo=1)
        for patch in mesh.patches:
            patch.field("u").local[...] = 2.0
        points = np.meshgrid(
            *((np.arange(k) + 0.5) / n for k in mesh.level_shape(0)), indexing="ij"
        )
        refined = mesh.regrid({0: np.abs(points[0] - 0.5) < 0.36})
        assert refined.max_level == 1
        faces = {f"{a}_{e}": Dirichlet(exact) for a in "xy" for e in ("lower", "upper")}
        solver = CellOperator(refined, reaction=1.0, faces=faces, backend="lu")
        assert np.array_equal(np.unique(solver.cells.level), [0, 1])
        centres = solver.cells.centers
        difference = solver.solve(source) - exact(centres[:, 0], centres[:, 1])
        volumes = solver.cells.volumes
        errors.append(np.sqrt(np.sum(difference**2 * volumes) / volumes.sum()))
    assert errors[0] / errors[1] > 3.5


def test_a_3d_non_orthogonal_cell_operator_converges_with_a_one_cell_coarse_strip() -> (
    None
):
    """A 3D patch leaving one coarse cell at each x wall keeps second order."""

    def exact(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.sin(0.2 * x + 0.15 * y + 0.4 * z)

    k2 = 0.2**2 + 0.15**2 + 0.4**2

    def source(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return (k2 + 1.0) * exact(x, y, z)

    errors = []
    for n in (4, 8):
        mesh = AMRHierarchy((n, n, n), map="colella")
        mesh.add_patch(1, ((2, 2 * n - 2), (0, 2 * n), (0, 2 * n)))
        faces = {face: Dirichlet(exact) for face in faces_of(3)}
        solver = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
        assert np.array_equal(np.unique(solver.cells.level), [0, 1])
        points = solver.cells.centers
        difference = solver.solve(source) - exact(
            points[:, 0], points[:, 1], points[:, 2]
        )
        volumes = solver.cells.volumes
        errors.append(np.sqrt(np.sum(difference**2 * volumes) / volumes.sum()))
    assert errors[0] / errors[1] > 3.5


def test_a_non_orthogonal_cell_operator_reuses_geometry(monkeypatch) -> None:
    """A new coefficient and a fresh operator reuse the face geometry."""
    from patchwork.solvers.cell_operator import CellOperator as Operator

    calls = 0
    original = Operator._build_nonorthogonal_geometry

    def counting(self):
        nonlocal calls
        calls += 1
        return original(self)

    monkeypatch.setattr(Operator, "_build_nonorthogonal_geometry", counting)

    def exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.sin(0.7 * x + 0.3 * y)

    mesh = AMRHierarchy((8, 8), map="colella")
    faces = {f"{a}_{e}": Dirichlet(exact) for a in "xy" for e in ("lower", "upper")}
    solver = Operator(mesh, reaction=1.0, faces=faces, backend="lu")
    assert calls == 1
    solver.set_diffusion(2.0)
    assert calls == 1
    other = Operator(mesh, diffusion=2.0, reaction=1.0, faces=faces, backend="lu")
    assert calls == 1
    fresh = Operator(mesh, diffusion=2.0, reaction=1.0, faces=faces, backend="lu")
    assert calls == 1
    np.testing.assert_allclose(
        solver.matrix.toarray(), fresh.matrix.toarray(), atol=1e-13
    )
    np.testing.assert_allclose(
        other.matrix.toarray(), fresh.matrix.toarray(), atol=1e-13
    )


def test_a_non_orthogonal_cell_operator_shares_volumes_across_operators(
    monkeypatch,
) -> None:
    """Operators on one mapped layout reuse the leaf volumes and orthogonal check."""
    import patchwork.solvers.cell_operator as module
    from patchwork.spaces.cells import CompositeCells

    volume_calls = 0
    original_volumes = CompositeCells._find_volumes

    def counting_volumes(self, lattice, span):
        nonlocal volume_calls
        volume_calls += 1
        return original_volumes(self, lattice, span)

    monkeypatch.setattr(CompositeCells, "_find_volumes", counting_volumes)
    orthogonal_calls = 0
    original_orthogonal = module._orthogonal_mapped

    def counting_orthogonal(cells):
        nonlocal orthogonal_calls
        orthogonal_calls += 1
        return original_orthogonal(cells)

    monkeypatch.setattr(module, "_orthogonal_mapped", counting_orthogonal)

    mesh = AMRHierarchy((6, 6), map="tokamak")
    faces = {f"{a}_{e}": Dirichlet(0.0) for a in "xy" for e in ("lower", "upper")}
    first = module.CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
    second = module.CellOperator(mesh, reaction=2.0, faces=faces, backend="lu")
    assert (volume_calls, orthogonal_calls) == (1, 1)
    np.testing.assert_array_equal(second.cells.volumes, first.cells.volumes)
    box = ((4, 8), (4, 8))
    mesh.add_patch(level=1, box=box)
    changed = module.CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
    assert (volume_calls, orthogonal_calls) == (2, 2)
    reference_mesh = AMRHierarchy((6, 6), map="tokamak")
    reference_mesh.add_patch(level=1, box=box)
    reference = module.CellOperator(
        reference_mesh, reaction=1.0, faces=faces, backend="lu"
    )
    np.testing.assert_allclose(
        changed.matrix.toarray(), reference.matrix.toarray(), atol=1e-13
    )


def test_a_non_orthogonal_cell_operator_takes_periodic_coarse_fine_faces() -> None:
    """The periodic seam and the refined patch meet on the square ring."""

    def exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.sin(0.7 * x + 0.3 * y)

    def source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return ((0.7**2 + 0.3**2) + 1.0) * exact(x, y)

    errors = []
    for n in (16, 32):
        mesh = AMRHierarchy((n, 2 * n), periodic=(False, True), map="square_ring")
        mesh.add_patch(level=1, box=((n // 2, 3 * n // 2), (n, 3 * n)))
        faces = {
            "x_lower": Dirichlet(exact),
            "x_upper": Dirichlet(exact),
        }
        solver = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
        assert np.array_equal(np.unique(solver.cells.level), [0, 1])
        points = solver.cells.centers
        difference = solver.solve(source) - exact(points[:, 0], points[:, 1])
        volumes = solver.cells.volumes
        errors.append(np.sqrt(np.sum(difference**2 * volumes) / volumes.sum()))
    assert errors[0] / errors[1] > 3.0


@pytest.mark.parametrize("name", ["colella", "core_disc", "tokamak"])
def test_the_cell_operator_converges_at_second_order_on_3d_non_orthogonal_maps(
    name: str,
) -> None:
    def exact(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.sin(0.2 * x + 0.15 * y + 0.4 * z)

    k2 = 0.2**2 + 0.15**2 + 0.4**2

    def source(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return (k2 + 1.0) * exact(x, y, z)

    errors = []
    for n in (6, 12):
        mesh = AMRHierarchy((n, n, n), map=name)
        faces = {
            face: Dirichlet(exact)
            for face, (axis, _) in faces_of(3).items()
            if not mesh.periodic[axis]
        }
        solver = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
        points = solver.cells.centers
        difference = solver.solve(source) - exact(
            points[:, 0], points[:, 1], points[:, 2]
        )
        volumes = solver.cells.volumes
        errors.append(np.sqrt(np.sum(difference**2 * volumes) / volumes.sum()))
    assert errors[0] / errors[1] > 3.7


@pytest.mark.parametrize("name", ["colella", "core_disc", "tokamak"])
def test_a_mapped_cell_operator_multigrid_matches_the_lu_in_3d(name: str) -> None:
    """The logical-coordinate prolongation converges to the same 3-D solution."""

    def exact(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.sin(0.2 * x + 0.15 * y + 0.4 * z)

    k2 = 0.2**2 + 0.15**2 + 0.4**2

    def source(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return (k2 + 1.0) * exact(x, y, z)

    mesh = AMRHierarchy((12, 12, 12), map=name)
    faces = {
        face: Dirichlet(exact)
        for face, (axis, _) in faces_of(3).items()
        if not mesh.periodic[axis]
    }
    direct = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu").solve(source)
    solver = CellOperator(
        mesh, reaction=1.0, faces=faces, backend="multigrid", rtol=1.0e-10
    )
    found = solver.solve(source)
    assert solver.iterations > 0
    scale = max(float(np.abs(direct).max()), 1.0)
    assert float(np.abs(found - direct).max()) < 1.0e-7 * scale


@pytest.mark.parametrize("steps", [1, 2])
def test_a_mapped_cell_multigrid_runs_the_compiled_cycle(steps: int) -> None:
    """The compiled Chebyshev cycle matches the host cycle and scales coefficients."""
    mesh = AMRHierarchy((12, 12, 12), map="colella")
    faces = {face: Dirichlet(0.0) for face in faces_of(3)}
    backend = CellMultigridBackend(rtol=1.0e-10, smoothing_steps=steps)
    solver = CellOperator(mesh, reaction=1.0, faces=faces, backend=backend)
    compiled = solver.solver._compiled_cycle
    assert compiled is not None
    vector = np.random.default_rng(4).normal(size=solver.solver.matrix.shape[0])
    host = solver.solver.vcycle.cycle(vector)
    np.testing.assert_allclose(
        compiled.cycle(vector),
        host,
        rtol=1.0e-12,
        atol=1.0e-12 * float(np.abs(host).max()),
    )
    source = lambda x, y, z: 1.0 + x + 0.5 * y  # noqa: E731
    found = solver.solve(source)
    direct = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu").solve(source)
    scale = max(float(np.abs(direct).max()), 1.0)
    assert float(np.abs(found - direct).max()) < 1.0e-7 * scale


def test_a_mapped_cell_multigrid_rebuilds_the_compiled_cycle() -> None:
    """Updating the operator rebuilds the compiled cycle with its new matrices."""
    mesh = AMRHierarchy((12, 12, 12), map="colella")
    faces = {face: Dirichlet(0.0) for face in faces_of(3)}
    solver = CellOperator(mesh, reaction=1.0, faces=faces, backend="multigrid")
    source = lambda x, y, z: 1.0 + x + 0.5 * y  # noqa: E731
    solver.solve(source)
    before = solver.solver._compiled_cycle
    assert before is not None
    solver.set_reaction(2.0)
    assert solver.solver._compiled_cycle is not None
    assert solver.solver._compiled_cycle is not before
    found = solver.solve(source)
    direct = CellOperator(mesh, reaction=2.0, faces=faces, backend="lu").solve(source)
    scale = max(float(np.abs(direct).max()), 1.0)
    assert float(np.abs(found - direct).max()) < 1.0e-7 * scale


def test_a_mapped_cell_multigrid_smooths_anisotropic_levels_along_lattice_lines() -> (
    None
):
    """The annulus r/theta aspect ratio converges in a handful of iterations."""

    def exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.sin(0.7 * x + 0.3 * y)

    def source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (0.7**2 + 0.3**2 + 1.0) * exact(x, y)

    mesh = AMRHierarchy(
        (32, 32),
        ((1.0, 2.0), (0.0, 2.0 * np.pi)),
        periodic=(False, True),
        map="annulus",
    )
    faces = {"x_lower": Dirichlet(exact), "x_upper": Dirichlet(exact)}
    solver = CellOperator(
        mesh, reaction=1.0, faces=faces, backend="multigrid", rtol=1.0e-10
    )
    found = solver.solve(source)
    assert solver.iterations < 20
    direct = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu").solve(source)
    scale = max(float(np.abs(direct).max()), 1.0)
    assert float(np.abs(found - direct).max()) < 1.0e-7 * scale


def test_a_mapped_cell_operator_multigrid_handles_coarse_fine_faces_and_periodicity() -> (
    None
):
    """Refined and periodic mapped hierarchies keep the logical prolongation."""

    def exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.cos(np.hypot(x, y)) + 0.2 * x

    def source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return 3.0 * exact(x, y)

    mesh = AMRHierarchy(
        (16, 32),
        ((1.0, 2.0), (0.0, 2.0 * np.pi)),
        periodic=(False, True),
        map="annulus",
    )
    mesh.add_patch(level=1, box=((8, 24), (8, 32)))
    faces = {"x_lower": Dirichlet(exact), "x_upper": Dirichlet(exact)}
    direct = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu").solve(source)
    solver = CellOperator(
        mesh, reaction=1.0, faces=faces, backend="multigrid", rtol=1.0e-10
    )
    found = solver.solve(source)
    assert np.array_equal(np.unique(solver.cells.level), [0, 1])
    assert solver.iterations > 0
    scale = max(float(np.abs(direct).max()), 1.0)
    assert float(np.abs(found - direct).max()) < 1.0e-8 * scale


def test_a_mapped_cell_operator_multigrid_handles_a_refined_3d_map() -> None:
    """Bilinear prolongation in logical coordinates on a 3-D coarse-fine map."""

    def exact(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.sin(0.2 * x + 0.15 * y + 0.4 * z)

    k2 = 0.2**2 + 0.15**2 + 0.4**2

    def source(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return (k2 + 1.0) * exact(x, y, z)

    mesh = AMRHierarchy((12, 12, 12), map="colella")
    mesh.add_patch(level=1, box=((4, 12), (4, 12), (4, 12)))
    faces = {face: Dirichlet(exact) for face in faces_of(3)}
    direct = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu").solve(source)
    solver = CellOperator(
        mesh, reaction=1.0, faces=faces, backend="multigrid", rtol=1.0e-10
    )
    found = solver.solve(source)
    assert np.array_equal(np.unique(solver.cells.level), [0, 1])
    assert solver.iterations > 0
    scale = max(float(np.abs(direct).max()), 1.0)
    assert float(np.abs(found - direct).max()) < 1.0e-8 * scale


def test_locate_logical_matches_locate_on_a_mapped_hierarchy() -> None:
    """Logical points avoid inverting the map; non-finite and outside give -1."""
    mesh = AMRHierarchy(
        (6, 12),
        ((1.0, 2.0), (0.0, 2.0 * np.pi)),
        periodic=(False, True),
        map="annulus",
    )
    cells = CompositeCells(mesh)
    points = cells.centers
    logical = mesh.logical_points((points[:, 0], points[:, 1]))
    logical_points = np.vstack((np.asarray(logical[0]), np.asarray(logical[1])))
    np.testing.assert_array_equal(
        cells.locate_logical(logical_points), cells.locate(points.T)
    )
    outside = logical_points.copy()
    outside[0, 0] = mesh.bounds[0][0] - 1.0
    assert cells.locate_logical(outside)[0] == -1
    non_finite = logical_points.copy()
    non_finite[1, 1] = np.nan
    assert cells.locate_logical(non_finite)[1] == -1
    with pytest.raises(ValueError, match="points must be"):
        cells.locate_logical(logical_points[0])


def test_the_cell_operator_mixed_faces_on_a_3d_non_orthogonal_map_are_exact_for_linear_fields() -> (
    None
):
    def exact(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return x + 2.0 * y + 3.0 * z

    mesh = AMRHierarchy((12, 12, 12), map="colella")
    faces = {
        "x_lower": Dirichlet(exact),
        "x_upper": Dirichlet(exact),
        "y_lower": Neumann(-2.0),
        "y_upper": Neumann(2.0),
        "z_lower": Neumann(-3.0),
        "z_upper": Neumann(3.0),
    }
    solver = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
    points = solver.cells.centers
    difference = solver.solve(exact) - exact(points[:, 0], points[:, 1], points[:, 2])
    assert np.max(np.abs(difference)) < 1.0e-10


def test_a_3d_non_orthogonal_cell_operator_converges_on_coarse_fine_faces() -> None:
    def exact(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.sin(0.2 * x + 0.15 * y + 0.4 * z)

    k2 = 0.2**2 + 0.15**2 + 0.4**2

    def source(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return (k2 + 1.0) * exact(x, y, z)

    errors = []
    for n in (8, 16):
        mesh = AMRHierarchy((n, n, n), map="colella")
        q = n // 2
        mesh.add_patch(level=1, box=((q, 3 * q), (q, 3 * q), (q, 3 * q)))
        faces = {face: Dirichlet(exact) for face in faces_of(3)}
        solver = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
        assert np.array_equal(np.unique(solver.cells.level), [0, 1])
        points = solver.cells.centers
        difference = solver.solve(source) - exact(
            points[:, 0], points[:, 1], points[:, 2]
        )
        volumes = solver.cells.volumes
        errors.append(np.sqrt(np.sum(difference**2 * volumes) / volumes.sum()))
    assert errors[0] / errors[1] > 3.7


def test_a_3d_non_orthogonal_cell_operator_takes_periodic_coarse_fine_faces() -> None:
    def exact(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.sin(0.2 * x + 0.15 * y + 0.4 * z)

    k2 = 0.2**2 + 0.15**2 + 0.4**2

    def source(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return (k2 + 1.0) * exact(x, y, z)

    errors = []
    for n, box in (
        (6, ((4, 8), (4, 8), (2, 6))),
        (12, ((8, 16), (8, 16), (4, 20))),
    ):
        mesh = AMRHierarchy((n, n, n), map="tokamak")
        mesh.add_patch(level=1, box=box)
        faces = {
            face: Dirichlet(exact)
            for face, (axis, _) in faces_of(3).items()
            if not mesh.periodic[axis]
        }
        solver = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
        assert np.array_equal(np.unique(solver.cells.level), [0, 1])
        points = solver.cells.centers
        difference = solver.solve(source) - exact(
            points[:, 0], points[:, 1], points[:, 2]
        )
        volumes = solver.cells.volumes
        errors.append(np.sqrt(np.sum(difference**2 * volumes) / volumes.sum()))
    assert errors[0] / errors[1] > 3.7


def test_a_mapped_2d_curl_curl_uses_the_cell_areas() -> None:
    mesh = AMRHierarchy(
        (4, 8),
        ((1.0, 2.0), (0.0, 2.0 * np.pi)),
        periodic=(False, True),
        map="annulus",
    )
    solver = CurlCurl(mesh, beta=1.0, solver="lu")
    edges, faces = solver.edges, solver.faces
    mapping = mesh.map
    area = mapped_cell_volumes(
        mapping, solver.nodes.logical_lower, solver.nodes.logical_span
    )
    operator = faces.cell_curl().T @ sparse.diags(
        1.0 / area
    ) @ faces.cell_curl() + edges.mass(lumped=True, weight=1.0)
    reduction = sparse.csr_matrix(edges.reduction)
    full = sparse.csr_matrix(reduction.T @ operator @ reduction)
    np.testing.assert_array_equal(
        solver.matrix.toarray(), full[solver.free][:, solver.free].toarray()
    )


def test_a_mapped_curl_curl_takes_the_gauge() -> None:
    mesh = annulus(4, 3)
    solver = CurlCurl(mesh, beta=1.0, gauge=1.0, solver="lu")
    edges, faces = solver.edges, solver.faces
    mapping = mesh.map
    volume = mapped_cell_volumes(
        mapping, solver.nodes.logical_lower, solver.nodes.logical_span
    )
    size = volume ** (1.0 / 3.0)
    operator = (
        faces.curl.T @ faces.mass(lumped=True) @ faces.curl
        + edges.mass(lumped=True, weight=1.0)
        + edges.mass(lumped=True, weight=1.0 / size**2)
    )
    reduction = sparse.csr_matrix(edges.reduction)
    full = sparse.csr_matrix(reduction.T @ operator @ reduction)
    np.testing.assert_array_equal(
        solver.matrix.toarray(), full[solver.free][:, solver.free].toarray()
    )


def test_the_mapped_boundary_faces_have_their_area() -> None:
    nodes = CompositeNodes(annulus())
    assert np.isclose(nodes.face_pieces("x_lower")[1].sum(), 2.0 * np.pi * 1.0 * 1.0)
    assert np.isclose(nodes.face_pieces("x_upper")[1].sum(), 2.0 * np.pi * 2.0 * 1.0)
    assert np.isclose(nodes.face_pieces("z_upper")[1].sum(), np.pi * (2.0**2 - 1.0**2))


def test_the_mapped_edges_and_faces_have_their_physical_measure() -> None:
    nodes = CompositeNodes(annulus(4, 3))
    edges = CompositeEdges(nodes)
    faces = CompositeFaces(edges)
    # the angular edges are arcs: r * dtheta, the radial and axial ones are straight
    theta = edges.direction == 1
    midpoint = 0.5 * (
        np.hypot(
            nodes.coordinates[edges.ends[:, 0], 0],
            nodes.coordinates[edges.ends[:, 0], 1],
        )
        + np.hypot(
            nodes.coordinates[edges.ends[:, 1], 0],
            nodes.coordinates[edges.ends[:, 1], 1],
        )
    )
    np.testing.assert_allclose(edges.length[theta], midpoint[theta] * 2.0 * np.pi / 8.0)
    np.testing.assert_allclose(edges.length[edges.direction == 0], 0.25)
    np.testing.assert_allclose(edges.length[edges.direction == 2], 1.0 / 3.0)
    # the z faces are annuli: (r1^2 - r0^2) dtheta / 2
    vertical = faces.normal == 2
    hierarchy = nodes.hierarchy
    spacing = hierarchy.spacing(0)
    lower = hierarchy.lower_bound[0] + faces.lattice[vertical, 0] * spacing[0]
    expected = 0.5 * ((lower + spacing[0]) ** 2 - lower**2) * 2.0 * np.pi / 8.0
    np.testing.assert_allclose(faces.area[vertical], expected)
    np.testing.assert_allclose(faces.area[faces.normal == 1], 0.25 / 3.0)


def test_the_mapped_face_areas_agree_with_the_metric_quadrature() -> None:
    from patchwork.maps.mapping import face_measures
    from patchwork.spaces.leaves import span_rows
    from patchwork.spaces.mapped import face_measures_at

    cube = AMRHierarchy((4, 4, 2), map="colella")
    cube.add_patch(level=1, box=((2, 4), (2, 4), (2, 4)))
    for mesh in (
        annulus(4, 3),
        AMRHierarchy((4, 4), map="colella"),
        AMRHierarchy(
            (8, 64),
            ((0.0, 2.0), (0.0, 4.0)),
            periodic=(False, True),
            map="square_ring",
        ),
        cube,
    ):
        nodes = CompositeNodes(mesh)
        faces = CompositeFaces(CompositeEdges(nodes))
        ndim = nodes.ndim
        spacing = np.asarray(nodes._spacing, dtype=float)
        position = np.asarray(mesh.lower_bound, dtype=float) + faces.lattice * spacing
        extent = span_rows(np.asarray(faces.span, dtype=float)) * spacing
        for axis in range(ndim):
            mine = np.nonzero(faces.normal == axis)[0]
            if not mine.size:
                continue
            face_span = extent[mine].copy()
            face_span[:, axis] = 0.0
            here = tuple(position[mine][:, a] for a in range(ndim))
            side = tuple(face_span[:, a] for a in range(ndim))
            np.testing.assert_allclose(
                face_measures_at(mesh.map, axis, here, side, order=4),
                face_measures(mesh.map, axis, here, side, order=4),
                rtol=1e-12,
            )


def test_mapped_fft_and_cylindrical_are_refused_but_multigrid_runs() -> None:
    mesh = annulus()
    nodes = CompositeNodes(mesh)
    with pytest.raises(ValueError, match="fft"):
        NodalPoisson(mesh, backend="fft")
    with pytest.raises(ValueError, match="cylindrical"):
        nodes.mass(metric="cylindrical")
    solver = NodalPoisson(mesh, backend="multigrid")
    source = np.cos(3.0 * solver.nodes.coordinates[:, 0])
    exact = NodalPoisson(mesh).solve(source)
    np.testing.assert_allclose(
        solver.solve(source), exact, atol=1e-8 * np.abs(exact).max()
    )


def test_mapped_edge_and_face_fields_go_to_the_patches() -> None:
    mesh = annulus(4, 3)
    nodes = CompositeNodes(mesh)
    edges = CompositeEdges(nodes)
    faces = CompositeFaces(edges)
    for name in ("x-edge", "y-edge", "z-edge", "x-face", "y-face", "z-face"):
        mesh.allocate_field(name, centering=name)
    edge_values = np.ones(edges.num_edges)
    edges.to_patches(edge_values, ("x-edge", "y-edge", "z-edge"))
    np.testing.assert_allclose(
        edges.from_patches(("x-edge", "y-edge", "z-edge")), edge_values, rtol=1e-12
    )
    face_values = np.ones(faces.num_faces)
    faces.to_patches(face_values, ("x-face", "y-face", "z-face"))
    np.testing.assert_allclose(
        faces.from_patches(("x-face", "y-face", "z-face")), face_values, rtol=1e-12
    )


@pytest.mark.parametrize("name", ["core_disc", "tokamak"])
@pytest.mark.parametrize("mass", ["lumped", "consistent"])
def test_the_maps_with_kinks_converge_at_second_order(name: str, mass: str) -> None:
    """A corner on a kink takes the Jacobian of its own cell, not of the neighbour's."""

    def exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.sin(3.0 * x + y + 1.0) * np.cos(2.0 * y - x)

    def source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        cross = np.cos(3.0 * x + y + 1.0) * np.sin(2.0 * y - x)
        return 15.0 * exact(x, y) - 2.0 * cross

    errors = []
    for n in (48, 96):
        mesh = AMRHierarchy((n, n), ((0.0, 1.0),) * 2, map=name)
        faces = {
            f"{axis}_{end}": Dirichlet(exact)
            for axis in "xy"
            for end in ("lower", "upper")
        }
        solver = NodalPoisson(mesh, faces=faces, mass=mass)
        points = solver.nodes.coordinates.T
        difference = solver.solve(source(*points)) - exact(*points)
        errors.append(np.sqrt((solver.volumes * difference**2).sum()))
    assert np.log2(errors[0] / errors[1]) > 1.9


@pytest.mark.parametrize(
    "blocks", [node_mass_blocks, edge_mass_blocks, face_mass_blocks]
)
def test_a_lumped_block_takes_the_side_of_its_cell_at_a_kink(blocks) -> None:
    """A cell that ends on a kink has the block of one that ends just before it."""
    from patchwork import CoreDiscMap

    mapping = CoreDiscMap(2)
    lower, span = np.array([[0.25, 0.5]]), np.array([[1.0 / 3.0 - 0.25, 0.1]])
    short = span - np.array([[1.0e-7, 0.0]])
    on_kink = blocks(mapping, lower, span, lumped=True)
    before = blocks(mapping, lower, short, lumped=True)
    np.testing.assert_allclose(on_kink, before, rtol=1.0e-5, atol=1.0e-9)
    # and one that starts on it, of one that starts just after
    lower, span = np.array([[1.0 / 3.0, 0.5]]), np.array([[0.1, 0.1]])
    on_kink = blocks(mapping, lower, span, lumped=True)
    after = blocks(mapping, lower + np.array([[1.0e-7, 0.0]]), span, lumped=True)
    np.testing.assert_allclose(on_kink, after, rtol=1.0e-5, atol=1.0e-9)


@pytest.mark.parametrize("size", [1.0e-1, 1.0e-3, 1.0e-6])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("across", [0.1, 0.5, 0.8])
def test_the_side_of_a_kink_holds_down_to_the_smallest_cells(
    size: float, axis: int, across: float
) -> None:
    """The corners of a cell of any size have the determinant just beside the kink.

    ``across`` 0.5 is a side of the core, the others are lines between two blocks of
    the frame, whose block the map chooses with a tolerance.
    """
    from patchwork import CoreDiscMap

    mapping = CoreDiscMap(2)
    kink = 1.0 / 3.0

    def point(along: float) -> np.ndarray:
        return np.array([along, across] if axis == 0 else [across, along])

    def beside(offset: float) -> float:
        return float(mapping.det(tuple(point(kink + offset)[:, None]))[0])

    # the two sides differ, or the test would show nothing
    assert abs(beside(1.0e-10) / beside(-1.0e-10) - 1.0) > 0.05
    for start, corner, offset in (
        (kink, [0.0, 0.0], 1.0e-10),
        (kink - size, [1.0, 0.0] if axis == 0 else [0.0, 1.0], -1.0e-10),
    ):
        k = int(np.flatnonzero((corner_bits(2) == corner).all(axis=1))[0])
        cell = point(start)[None], np.array([[size, size]])
        found = node_mass_blocks(mapping, *cell, lumped=True)[0, k, k]
        assert 4.0 * found / size**2 == pytest.approx(beside(offset), rel=2.0e-6)


def test_the_kinks_of_a_map_may_be_arrays() -> None:
    """A map with NumPy arrays as ``kinks`` has the blocks of one with tuples."""
    from patchwork import CoreDiscMap

    cells = np.array([[1.0 / 3.0, 0.5]]), np.array([[0.1, 0.1]])
    tuples, arrays = CoreDiscMap(2), CoreDiscMap(2)
    arrays.kinks = tuple(np.array(lines) for lines in tuples.kinks)
    np.testing.assert_array_equal(
        edge_mass_blocks(arrays, *cells, lumped=True),
        edge_mass_blocks(tuples, *cells, lumped=True),
    )
