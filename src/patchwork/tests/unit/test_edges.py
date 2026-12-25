"""Tests for the lowest-order edge space of a 1D and 2D hierarchy."""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    CompositeEdges,
    CompositeNodes,
    Dirichlet,
    Neumann,
    NodalPoisson,
)
from patchwork.tests.unit.test_kernels import IMPLEMENTATIONS

#: Patch layouts on a 16 x 16 base mesh, as in the nodal tests: none, nested, a
#: level-2 patch that touches its parent's edge, and two separate patches.
LAYOUTS = {
    "uniform": [],
    "nested": [(1, ((8, 24), (8, 24))), (2, ((24, 40), (24, 40)))],
    "level jump": [(1, ((8, 24), (8, 24))), (2, ((16, 32), (16, 32)))],
    "two patches": [(1, ((4, 12), (4, 12))), (1, ((16, 28), (12, 30)))],
}


def _edges(layout: str, **kwargs) -> CompositeEdges:
    mesh = AMRHierarchy(base_shape=(16, 16), bounds=((0.0, 2.0), (0.0, 1.0)), **kwargs)
    for level, box in LAYOUTS[layout]:
        mesh.add_patch(level=level, box=box)
    return CompositeEdges(CompositeNodes(mesh))


def _points(count: int = 2000, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.vstack((2.0 * rng.random(count), rng.random(count)))


def _potential(nodes: CompositeNodes, seed: int = 5) -> np.ndarray:
    """A random potential with its hanging nodes filled: a field of the composite space."""
    return nodes.reduction @ np.random.default_rng(seed).normal(size=nodes.num_nodes)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_gradient_of_a_linear_potential_is_exact(layout: str) -> None:
    edges = _edges(layout)
    x, y = edges.nodes.coordinates.T
    e = edges.gradient @ (0.5 + 3.0 * x - 2.0 * y)
    along = np.where(edges.direction == 0, 3.0, -2.0)
    np.testing.assert_allclose(e, along * edges.length, atol=1e-13)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("periodic", [(False, False), (False, True), (True, True)])
def test_the_constraints_commute_with_the_gradient(layout, periodic) -> None:
    """``G T = T1 G T``: the gradient of a composite potential is a composite edge field."""
    edges = _edges(layout, periodic=periodic)
    nodes = edges.nodes
    expected = (edges.gradient @ nodes.reduction).toarray()
    constrained = (edges.reduction @ edges.gradient @ nodes.reduction).toarray()
    np.testing.assert_allclose(constrained, expected, atol=1e-13)
    assert edges.hanging.any() == (layout != "uniform")


def test_a_half_edge_carries_half_the_coarse_edge() -> None:
    edges = _edges("nested")
    hanging = np.flatnonzero(edges.hanging)
    rows = edges.reduction[hanging]
    # each hanging edge takes its share of the coarse edge it lies in
    np.testing.assert_allclose(
        rows.sum(axis=1).A1, edges.span[hanging] / edges.span[rows.indices], atol=0
    )
    assert np.all(np.diff(rows.indptr) == 1)
    assert not edges.hanging[rows.indices].any()


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("periodic", [(False, False), (False, True)])
def test_the_lumped_mass_gives_the_nodal_poisson_operator(layout, periodic) -> None:
    """``T^T G^T M1 G T`` on the free nodes is ``NodalPoisson``'s matrix."""
    edges = _edges(layout, periodic=periodic)
    nodes = edges.nodes
    faces = {"x_lower": Dirichlet(0.0), "x_upper": Neumann(0.0)}
    if not periodic[1]:
        faces |= {"y_lower": Neumann(0.0), "y_upper": Dirichlet(1.0)}
    poisson = NodalPoisson(nodes.hierarchy, faces=faces, nodes=nodes)
    gradient = edges.gradient @ nodes.reduction
    stiffness = (gradient.T @ edges.mass(lumped=True) @ gradient).tocsr()
    free = poisson.free
    difference = stiffness[free][:, free] - poisson.matrix
    assert abs(difference).max() < 1e-12 * abs(poisson.matrix).max()


@pytest.mark.parametrize("lumped", [True, False])
def test_the_mass_is_the_energy_of_a_uniform_field(lumped: bool) -> None:
    edges = _edges("nested")
    field = np.array([0.7, -1.3])
    e = edges.length * field[edges.direction]  # the line integrals of a uniform field
    mass = edges.mass(lumped=lumped)
    assert e @ mass @ e == pytest.approx(2.0 * float(field @ field), rel=1e-13)
    # symmetric and positive definite on the free edges
    free = np.flatnonzero(~edges.hanging)
    reduced = (edges.reduction.T @ mass @ edges.reduction)[free][:, free].toarray()
    np.testing.assert_allclose(reduced, reduced.T, atol=1e-14)
    assert np.linalg.eigvalsh(reduced).min() > 0.0


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_gather_of_the_gradient_is_the_gradient_of_the_bilinear_potential(
    layout: str,
) -> None:
    edges = _edges(layout, periodic=(False, True))
    nodes = edges.nodes
    phi = _potential(nodes)
    e = edges.gradient @ phi
    points = _points()
    field = np.array([matrix @ e for matrix in edges.evaluation(points)])
    # the bilinear interpolant is linear along each axis inside a cell
    step = 1e-7
    for axis in range(2):
        shift = np.zeros((2, 1))
        shift[axis] = step
        upper = nodes.evaluation(points + shift) @ phi
        lower = nodes.evaluation(points - shift) @ phi
        same = (
            nodes.point_cells(points + shift)[0] == nodes.point_cells(points - shift)[0]
        )
        np.testing.assert_allclose(
            field[axis][same],
            ((upper - lower) / (2 * step))[same],
            rtol=1e-6,
            atol=1e-6,
        )


def test_a_point_outside_the_domain_has_no_field() -> None:
    edges = _edges("nested")
    e = edges.gradient @ _potential(edges.nodes)
    points = np.array([[-0.1, 2.5, 1.0], [0.5, 0.5, 1.5]])
    for matrix in edges.evaluation(points):
        np.testing.assert_array_equal(matrix @ e, 0.0)


def test_the_deposit_is_the_transposed_gather() -> None:
    edges = _edges("level jump", periodic=(False, True))
    points = _points(300)
    vectors = np.random.default_rng(7).normal(size=(2, 300))
    e = edges.reduction @ np.random.default_rng(8).normal(size=edges.num_edges)
    gathered = np.array([matrix @ e for matrix in edges.evaluation(points)])
    assert edges.deposit(points, vectors) @ e == pytest.approx(
        float(np.sum(vectors * gathered)), rel=1e-12
    )


def test_a_uniform_mesh_has_two_edges_per_node_and_no_hanging_edges() -> None:
    edges = _edges("uniform", periodic=(True, True))
    assert edges.num_edges == 2 * edges.nodes.num_nodes
    assert not edges.hanging.any()
    np.testing.assert_array_equal(edges.cell_edges.shape, (256, 4))


def _line(periodic: bool = False) -> CompositeEdges:
    """A line of 16 cells on (0, 2), refined twice over part of it."""
    mesh = AMRHierarchy(base_shape=(16,), bounds=((0.0, 2.0),), periodic=(periodic,))
    mesh.add_patch(level=1, box=((4, 20),))
    mesh.add_patch(level=2, box=((12, 28),))
    return CompositeEdges(CompositeNodes(mesh))


def test_on_a_line_the_edges_are_the_leaf_cells() -> None:
    edges = _line()
    nodes = edges.nodes
    assert edges.num_edges == nodes.cell_span.size == nodes.num_nodes - 1
    assert not edges.hanging.any()
    assert edges.cell_edges.shape == (nodes.cell_span.size, 1)
    np.testing.assert_allclose(edges.length.sum(), 2.0)
    # G of a linear potential is its difference along every edge
    (x,) = nodes.coordinates.T
    np.testing.assert_allclose(edges.gradient @ (3.0 * x), 3.0 * edges.length)
    # the mass of a cell's edge is 1 / h, lumped or consistent
    for lumped in (True, False):
        mass = edges.mass(lumped=lumped)
        np.testing.assert_allclose(mass.diagonal(), 1.0 / edges.length)
        assert mass.nnz == edges.num_edges


def _continuity_error(edges: CompositeEdges, start, end, charges) -> float:
    """``(G T)^T j`` against the change of the composite nodal charge, relative."""
    nodes = edges.nodes
    current = edges.deposit_paths(start, end, charges)
    divergence = (edges.gradient @ nodes.reduction).T @ current
    change = nodes.reduction.T @ (
        nodes.deposit(end, charges) - nodes.deposit(start, charges)
    )
    return float(np.abs(divergence - change).max() / np.abs(charges).max())


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("periodic", [False, True])
def test_the_compiled_line_path_deposit_is_the_piecewise_one(
    periodic: bool, implementation: str
) -> None:
    """deposit_paths on a line (a kernel) against the NumPy pieces of 2D and 3D."""
    edges = _line(periodic)
    rng = np.random.default_rng(3)
    start = rng.uniform(-0.3, 2.3, size=(1, 400))
    end = start + rng.normal(scale=0.4, size=start.shape)
    # paths that start, end or stay on lattice nodes, and paths that stay put
    start[0, :40] = rng.integers(0, 65, 40) / 32.0
    end[0, 40:80] = rng.integers(0, 65, 40) / 32.0
    end[0, 80:90] = start[0, 80:90]
    if not periodic:  # and some out of the domain
        end[0, 90:100] = 2.5
    charges = rng.normal(size=400)
    expected = edges._deposit_pieces(start, end, charges)

    with xp.kernels.use_host_kernel_implementation(implementation):
        current = edges.deposit_paths(start, end, charges)
        assert not edges.deposit_paths(start[:, :0], end[:, :0], charges[:0]).any()

    np.testing.assert_allclose(current, expected, rtol=0.0, atol=1e-12)
    if periodic:
        assert _continuity_error(edges, start, end, charges) < 1e-12
    else:
        inside = (np.abs(start[0] - 1.0) <= 1.0) & (np.abs(end[0] - 1.0) <= 1.0)
        args = start[:, inside], end[:, inside], charges[inside]
        assert _continuity_error(edges, *args) < 1e-12


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ((0.03, 0.03), (0.05, 0.06)),  # inside a coarse cell
        ((0.03, 0.03), (0.2, 0.05)),  # across faces of coarse cells
        ((0.45, 0.4), (0.55, 0.62)),  # across the edge of the level-1 patch
        ((0.4, 0.4), (1.3, 0.85)),  # through both patches and out
        ((1.0, 0.97), (1.1, 1.08)),  # across the periodic seam
        ((0.6, 0.5), (0.6, 0.7)),  # along a lattice line
        ((0.5, 0.5), (0.75, 0.75)),  # through lattice corners
    ],
)
def test_the_path_deposit_conserves_the_charge(start, end) -> None:
    edges = _edges("nested", periodic=(False, True))
    start, end = np.array(start)[:, None], np.array(end)[:, None]
    assert _continuity_error(edges, start, end, np.array([1.5])) < 1e-12


@pytest.mark.parametrize("layout", LAYOUTS)
def test_many_random_paths_conserve_the_charge(layout: str) -> None:
    edges = _edges(layout, periodic=(False, True))
    rng = np.random.default_rng(4)
    start = _points(500, seed=9) * np.array([[0.9], [1.0]]) + np.array([[0.1], [0.0]])
    end = start + rng.normal(scale=0.15, size=start.shape)
    end[0] = np.clip(end[0], 0.0, 2.0)  # bounded in x, periodic in y
    charges = rng.normal(size=500)
    assert _continuity_error(edges, start, end, charges) < 1e-12


def test_the_work_of_a_gradient_field_is_the_potential_difference() -> None:
    edges = _edges("level jump", periodic=(False, True))
    nodes = edges.nodes
    phi = _potential(nodes)
    start = np.array([[0.3, 0.9, 1.6], [0.2, 0.95, 0.4]])
    end = np.array([[1.4, 1.1, 0.7], [0.65, 1.3, 0.55]])
    charges = np.array([1.0, -2.0, 0.5])
    work = edges.deposit_paths(start, end, charges) @ (edges.gradient @ phi)
    expected = charges @ (nodes.evaluation(end) @ phi - nodes.evaluation(start) @ phi)
    assert work == pytest.approx(expected, rel=1e-12)


def test_a_uniform_field_does_the_work_of_its_displacement() -> None:
    edges = _edges("two patches")
    field = np.array([2.0, -0.5])
    e = edges.length * field[edges.direction]
    start = np.array([[0.1, 1.9], [0.1, 0.8]])
    end = np.array([[1.7, 0.2], [0.9, 0.15]])
    charges = np.array([0.7, 1.1])
    work = edges.deposit_paths(start, end, charges) @ e
    assert work == pytest.approx(float(charges @ (field @ (end - start))), rel=1e-12)


def test_a_path_that_stays_put_deposits_nothing_and_shapes_are_checked() -> None:
    edges = _edges("nested")
    point = np.array([[0.4], [0.3]])
    np.testing.assert_array_equal(edges.deposit_paths(point, point, np.ones(1)), 0.0)
    with pytest.raises(ValueError, match="paths"):
        edges.deposit_paths(point, np.zeros((2, 2)), np.ones(1))


def _random_paths(edges: CompositeEdges, count: int, seed: int, scale: float):
    """Paths from points in the domain, some ending outside or across seams."""
    rng = np.random.default_rng(seed)
    lower = np.asarray(edges.nodes._origin)
    size = np.asarray(edges.nodes._spacing) * edges.nodes._cells
    start = lower[:, None] + size[:, None] * rng.random((lower.size, count))
    end = start + rng.normal(scale=scale, size=start.shape)
    return start, end, rng.normal(size=count)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("periodic", [(False, False), (False, True), (True, True)])
def test_the_compiled_path_deposit_is_the_piecewise_one(layout, periodic) -> None:
    """deposit_paths (patchwork's block kernels per patch) against the NumPy pieces."""
    edges = _edges(layout, periodic=periodic)
    start, end, charges = _random_paths(edges, 600, seed=21, scale=0.4)
    # paths that stay put, run along lattice lines and wrap more than once
    end[:, :10] = start[:, :10]
    end[1, 10:20] = start[1, 10:20]
    end[1, 20:25] = start[1, 20:25] + 2.7
    expected = edges._deposit_pieces(start, end, charges)
    np.testing.assert_allclose(
        edges.deposit_paths(start, end, charges), expected, rtol=0.0, atol=1e-12
    )


def _nested_3d(periodic=None) -> CompositeEdges:
    mesh = AMRHierarchy(
        base_shape=(6, 6, 6),
        bounds=((0.0, 1.0), (0.0, 1.0), (0.0, 1.5)),
        periodic=periodic,
    )
    mesh.add_patch(level=1, box=((2, 10), (0, 6), (4, 12)))
    mesh.add_patch(level=2, box=((6, 14), (2, 8), (10, 18)))
    return CompositeEdges(CompositeNodes(mesh))


@pytest.mark.parametrize("periodic", [None, (True, False, True)])
def test_the_compiled_path_deposit_in_3d(periodic) -> None:
    edges = _nested_3d(periodic)
    start, end, charges = _random_paths(edges, 300, seed=22, scale=0.3)
    expected = edges._deposit_pieces(start, end, charges)
    current = edges.deposit_paths(start, end, charges)
    np.testing.assert_allclose(current, expected, rtol=0.0, atol=1e-12)
    if periodic is not None:  # every path stays in the domain on the bounded axis
        start[1] = np.clip(start[1], 0.0, 1.0)
        end[1] = np.clip(end[1], 0.0, 1.0)
        assert _continuity_error(edges, start, end, charges) < 1e-12


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("periodic", [(False, False), (True, True)])
def test_the_compiled_gather_is_the_evaluation(layout, periodic) -> None:
    edges = _edges(layout, periodic=periodic)
    values = edges.reduction @ np.random.default_rng(23).normal(size=edges.num_edges)
    points = _points(1500, seed=24)
    # points on lattice lines and patch edges, and outside the domain
    points[:, :20] = np.round(points[:, :20] * 32.0) / 32.0
    points[0, 20:30] = 2.3
    expected = np.array([matrix @ values for matrix in edges.evaluation(points)])
    np.testing.assert_allclose(edges.gather(points, values), expected, atol=1e-11)


def test_the_compiled_gather_in_3d() -> None:
    edges = _nested_3d((False, True, False))
    values = edges.reduction @ np.random.default_rng(25).normal(size=edges.num_edges)
    rng = np.random.default_rng(26)
    points = rng.random((3, 800)) * np.array([[1.0], [1.0], [1.5]])
    expected = np.array([matrix @ values for matrix in edges.evaluation(points)])
    np.testing.assert_allclose(edges.gather(points, values), expected, atol=1e-11)


#: The nodes of a graded axis of the meshes below.
GRADED = tuple(np.linspace(0.0, 1.0, 9) ** 1.3)


def _faces_mesh(
    ndim: int, periodic: bool = False, graded: bool = False
) -> CompositeEdges:
    """Patches that share faces: base and base, parent and child, child and child.

    The right half of the second base patch ends halfway along the face of the first.
    With the gap above it, that leaves walls and a re-entrant corner at the middle.
    """
    wide, half = (0, 8), (0, 4)
    mesh = AMRHierarchy(
        base_shape=(8,) * ndim,
        bounds=None if graded else ((0.0, 1.0),) * ndim,
        axis_nodes=(GRADED,) * ndim if graded else None,
        periodic=(periodic,) * ndim,
        base_boxes=[
            (half, *(wide,) * (ndim - 1)),
            ((4, 8), half, *(wide,) * (ndim - 2)),
        ],
    )
    rest = ((2, 6),) * (ndim - 2)
    mesh.add_patch(level=1, box=((2, 6), (2, 6), *rest))
    mesh.add_patch(level=1, box=((6, 8), (2, 6), *rest))
    return CompositeEdges(CompositeNodes(mesh))


def _plane_paths(
    ndim: int, towards: float | None, graded: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paths along every axis, in planes through faces, walls and patch edges.

    The other coordinates are those of base planes, moved by one rounding error
    ``towards`` a value (``None``: exact), except on the outer faces.
    """
    planes = np.array(GRADED) if graded else np.linspace(0.0, 1.0, 9)
    rng = np.random.default_rng(31)
    count = 300 * ndim
    start = rng.choice(planes, size=(ndim, count))
    if towards is not None:
        outer = (start == 0.0) | (start == 1.0)
        start = np.where(outer, start, np.nextafter(start, towards))
    end = start.copy()
    for axis in range(ndim):
        mine = np.arange(count) % ndim == axis
        start[axis, mine] = rng.random(mine.sum())
        end[axis, mine] = rng.random(mine.sum())
    return start, end, rng.normal(size=count)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize(
    ("periodic", "graded"), [(False, False), (True, False), (False, True)]
)
@pytest.mark.parametrize("towards", [None, np.inf, -np.inf])
def test_a_path_along_a_face_or_wall_is_deposited_once(
    ndim, periodic, graded, towards
) -> None:
    edges = _faces_mesh(ndim, periodic, graded)
    start, end, charges = _plane_paths(ndim, towards, graded)
    np.testing.assert_allclose(
        edges.deposit_paths(start, end, charges),
        edges._deposit_pieces(start, end, charges),
        rtol=0.0,
        atol=1e-12,
    )
    # continuity for the paths that stay in the domain
    nodes = edges.nodes
    path, a, b = edges._pieces(start, end)
    outside = np.zeros(charges.size, dtype=bool)
    np.logical_or.at(outside, path, ~nodes.point_cells(0.5 * (a + b))[2])
    assert (~outside).sum() > 100
    args = start[:, ~outside], end[:, ~outside], charges[~outside]
    assert _continuity_error(edges, *args) < 1e-12


def test_a_unit_charge_along_a_shared_face() -> None:
    mesh = AMRHierarchy(
        base_shape=(8, 8),
        bounds=((0.0, 1.0), (0.0, 1.0)),
        base_boxes=[((0, 4), (0, 8)), ((4, 8), (0, 4))],
    )
    edges = CompositeEdges(CompositeNodes(mesh))
    # past the end of the right patch, where only the left one has the face
    start, end = np.array([[0.5], [0.1]]), np.array([[0.5], [0.9]])
    current = edges.deposit_paths(start, end, np.ones(1))
    assert current.sum() * 0.125 == pytest.approx(0.8, abs=1e-12)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("x", [0.5 + 1e-6, 0.875])
def test_a_path_beyond_a_wall_has_no_current(ndim, x) -> None:
    """In the gap, a millionth of a cell beyond its wall at x = 0.5, and far inside."""
    edges = _faces_mesh(ndim)
    start = np.full((ndim, 1), 0.25)
    start[0], start[1] = 0.5 + 1e-6 * 0.125 if x < 0.6 else x, 0.6
    end = start.copy()
    end[1] = 0.9
    np.testing.assert_array_equal(edges.deposit_paths(start, end, np.ones(1)), 0.0)


def test_a_path_in_an_edge_of_four_patches_is_deposited_once() -> None:
    halves = ((0, 4), (4, 8))
    mesh = AMRHierarchy(
        base_shape=(8, 8, 8),
        bounds=((0.0, 1.0),) * 3,
        base_boxes=[(x, y, (0, 8)) for x in halves for y in halves],
    )
    edges = CompositeEdges(CompositeNodes(mesh))
    start, end = np.array([[0.5], [0.5], [0.1]]), np.array([[0.5], [0.5], [0.9]])
    current = edges.deposit_paths(start, end, np.ones(1))
    assert current.sum() * 0.125 == pytest.approx(0.8, abs=1e-12)


@pytest.mark.parametrize("periodic", [False, True])
def test_only_paths_in_the_plane_of_a_patch_face_are_split(periodic: bool) -> None:
    """Patch faces at x = 0, 1/8, 3/8, 1/2 and 1 (again a period further); x = 1/4 is a plane within patches."""
    edges = _faces_mesh(2, periodic)
    x0 = np.array([0.5, 0.25, 0.5, 0.5, 0.5 + 1e-15, 0.0, 1.0, 1.5])
    x1 = np.array([0.5, 0.25, 0.9, 0.3, 0.5 - 1e-15, 0.0, 1.0, 1.5])
    start = np.vstack((x0, np.full(8, 0.2)))
    end = np.vstack((x1, np.full(8, 0.3)))
    np.testing.assert_array_equal(
        edges._on_patch_faces(start, end),
        [True, False, False, False, True, True, True, periodic],
    )


def test_a_path_on_a_wall_at_a_periodic_seam() -> None:
    """The gap starts at x = 0, so its wall there is the upper face of the last patch."""
    mesh = AMRHierarchy(
        base_shape=(8, 8),
        bounds=((0.0, 1.0), (0.0, 1.0)),
        periodic=(True, False),
        base_boxes=[((2, 8), (0, 8))],
    )
    edges = CompositeEdges(CompositeNodes(mesh))
    start, end = np.array([[0.0], [0.1]]), np.array([[0.0], [0.9]])
    assert edges._on_patch_faces(start, end).all()
    current = edges.deposit_paths(start, end, np.ones(1))
    assert current.sum() * 0.125 == pytest.approx(0.8, abs=1e-12)


@pytest.mark.parametrize("end", [np.nan, np.inf, -np.inf])
def test_a_path_on_a_face_with_a_non_finite_end_deposits_nothing(end: float) -> None:
    edges = _faces_mesh(2)
    start = np.array([[0.0], [0.2]])
    current = edges.deposit_paths(start, np.array([[0.0], [end]]), np.ones(1))
    np.testing.assert_array_equal(current, 0.0)


@pytest.mark.parametrize("far", [1e12, -1e12])
def test_a_path_along_a_face_to_far_outside_is_cut_at_the_domain(far: float) -> None:
    edges = _faces_mesh(2)
    start, end = np.array([[0.0], [0.25]]), np.array([[0.0], [far]])
    for a, b in ((start, end), (end, start)):
        current = edges.deposit_paths(a, b, np.ones(1))
        # up to the wall at y = 1, or down to y = 0
        length = 0.75 if far > 0 else 0.25
        assert np.abs(current).sum() * 0.125 == pytest.approx(length, abs=1e-3)


def test_a_path_a_millionth_of_a_cell_off_a_face_is_not_split() -> None:
    edges = _faces_mesh(2)
    x = 0.5 + 1e-6 / 16.0  # the finest cells are 1/16
    start, end = np.array([[x], [0.1]]), np.array([[x], [0.4]])
    assert not edges._on_patch_faces(start, end).any()


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("x", [0.125, 0.375, 0.5])
def test_the_current_of_a_path_on_an_interface_is_continuous(ndim, x) -> None:
    """Moved by one rounding error to either side, ``T1^T j`` stays."""
    edges = _faces_mesh(ndim)
    currents = []
    for position in (np.nextafter(x, 0.0), x, np.nextafter(x, 1.0)):
        start = np.full((ndim, 1), 0.2)
        start[0], start[1] = position, 0.1
        end = start.copy()
        end[1] = 0.4
        current = edges.deposit_paths(start, end, np.ones(1))
        currents.append(edges.reduction.T @ current)
    np.testing.assert_allclose(currents[0], currents[1], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(currents[2], currents[1], rtol=0.0, atol=1e-12)
