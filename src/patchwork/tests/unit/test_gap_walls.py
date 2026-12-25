"""Points on the walls of a gap in the domain: their charge, value and field are kept."""

from __future__ import annotations

import itertools

import cunumpy as xp
import numpy as np
import pytest

from patchwork import AMRHierarchy
from patchwork.spaces.edges import CompositeEdges
from patchwork.spaces.faces import CompositeFaces
from patchwork.spaces.nodes import CompositeNodes, _deposit_kernel

#: The number of axes with the kernel version: C, which only 2D has, is the default there.
CASES = pytest.mark.parametrize(
    ("ndim", "implementation"),
    [
        *itertools.product((1, 2, 3), ("numpy", "pyccel")),
        (2, "c"),
    ],
)


def deposit(nodes: CompositeNodes, implementation: str, *arguments, **options):
    """`CompositeNodes.deposit` with one version of the kernel, skipped without it."""
    host = _deposit_kernel(nodes.ndim).host_kernel.kernel
    if implementation != "numpy" and not host.available(implementation):
        pytest.skip(f"no {implementation} version: {host.errors.get(implementation)}")
    with xp.kernels.use_host_kernel_implementation(implementation):
        return nodes.deposit(*arguments, **options)


#: Lower bounds, lengths and cell counts: ``(x - lower) / h`` rounds to either side.
BOXES = [
    (lower, length, n)
    for lower in (-1.0, -0.4, 0.0, 0.1, 0.7, 1000.0)
    for length in (0.3, 0.7, 1.1, 2.3)
    for n in (7, 9)
]


def gapped(ndim: int, lower: float, length: float, n: int, **options) -> AMRHierarchy:
    """A box without the cells 2 to 4 of every axis at once: a hole with corners in 2D, 3D."""
    parts = ((0, 2), (2, 5), (5, n))
    boxes = [
        box
        for box in itertools.product(parts, repeat=ndim)
        if any(part != (2, 5) for part in box)
    ]
    if "axis_nodes" not in options:
        options["bounds"] = ((lower, lower + length),) * ndim
    return AMRHierarchy((n,) * ndim, base_boxes=boxes, **options)


def wall_points(nodes: CompositeNodes) -> np.ndarray:
    """The nodes on the walls of the gap, as coordinates and as ``lower + i h``."""
    base = nodes.hierarchy.refinement_ratio**nodes.hierarchy.max_level
    index = nodes.lattice / base
    on_wall = np.all((index >= 2) & (index <= 5), axis=1)
    lower = np.array([low for low, _ in nodes.hierarchy.bounds])
    step = np.array(nodes.hierarchy.spacing(nodes.hierarchy.max_level))
    return np.hstack(
        [nodes.coordinates[on_wall].T, (lower + nodes.lattice[on_wall] * step).T]
    )


def check(nodes: CompositeNodes, points: np.ndarray, implementation: str) -> None:
    """The charge of every point is on the nodes around it, as the evaluation has it."""
    linear = 1.0 + nodes.coordinates @ np.arange(1.0, nodes.ndim + 1.0)
    expected = 1.0 + np.arange(1.0, nodes.ndim + 1.0) @ points
    evaluation = nodes.evaluation(points)
    np.testing.assert_allclose(evaluation.sum(axis=1), 1.0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(evaluation @ linear, expected, atol=1e-10, rtol=1e-10)
    assert evaluation.data.min() > -1e-10  # no extrapolation
    charges = np.random.default_rng(3).random(points.shape[1])
    charge = deposit(nodes, implementation, points, charges)
    each = [
        deposit(nodes, implementation, point[:, None], np.ones(1)).sum()
        for point in points.T
    ]
    np.testing.assert_allclose(each, 1.0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(charge, evaluation.T @ charges, rtol=0, atol=1e-10)


@CASES
def test_a_point_on_a_wall_keeps_its_charge_and_value(ndim, implementation) -> None:
    for lower, length, n in BOXES if ndim < 3 else BOXES[::5]:
        nodes = CompositeNodes(gapped(ndim, lower, length, n))
        check(nodes, wall_points(nodes), implementation)


@CASES
def test_either_side_of_a_wall_by_rounding(ndim, implementation) -> None:
    """Every wall and corner, with each coordinate moved by one rounding error."""
    nodes = CompositeNodes(gapped(ndim, 0.1, 1.1, 7))
    points = wall_points(nodes)
    for signs in itertools.product((-1.0, 0.0, 1.0), repeat=ndim):
        moved = np.nextafter(points, points + np.array(signs)[:, None])
        check(nodes, moved, implementation)


@CASES
def test_a_point_in_the_gap_has_no_weight(ndim, implementation) -> None:
    nodes = CompositeNodes(gapped(ndim, 0.1, 1.1, 7))
    h = 1.1 / 7
    inside = [0.1 + (2 + 1e-6) * h, 0.1 + 3.5 * h, 0.1 + 4 * h, 0.1 + (5 - 1e-6) * h]
    points = np.array(list(itertools.product(inside, repeat=ndim))).T
    assert nodes.evaluation(points).nnz == 0
    assert not deposit(nodes, implementation, points, np.ones(points.shape[1])).any()


@CASES
def test_finer_patches_at_the_wall(ndim, implementation) -> None:
    """A level-1 patch that ends at one wall of the gap, coarse cells at the others."""
    for lower, length, n in BOXES[::7]:
        mesh = gapped(ndim, lower, length, n)
        mesh.add_patch(level=1, box=((0, 4), *((0, 2 * n),) * (ndim - 1)))
        nodes = CompositeNodes(mesh)
        check(nodes, wall_points(nodes), implementation)


@CASES
def test_a_gap_on_a_graded_axis(ndim, implementation) -> None:
    s = np.linspace(0.0, 1.0, 8)
    graded = (-0.4 + 1.7 * (s + 2.0 * s**2) / 3.0, None, None)
    mesh = gapped(ndim, 0.1, 1.1, 7, axis_nodes=graded[:ndim])
    nodes = CompositeNodes(mesh)
    points = wall_points(nodes)[:, : wall_points(nodes).shape[1] // 2]
    for towards in (-10.0, 10.0):
        check(nodes, np.nextafter(points, towards), implementation)


def check_gathers(nodes: CompositeNodes, points: np.ndarray) -> None:
    """The compiled edge and face gathers give the field of `evaluation`."""
    edges = CompositeEdges(nodes)
    spaces = [(edges, edges.num_edges)]
    if nodes.ndim > 1:
        faces = CompositeFaces(edges)
        spaces.append((faces, faces.num_faces))
    for space, size in spaces:
        values = np.random.default_rng(1).random(size) + 1.0
        expected = np.array([matrix @ values for matrix in space.evaluation(points)])
        assert np.all(expected > 0.0)
        np.testing.assert_allclose(space.gather(points, values), expected, rtol=1e-10)


@CASES
@pytest.mark.parametrize("corner", [False, True])
@pytest.mark.parametrize("cells", [(0, 5), (2, 7)])
def test_a_gap_that_ends_at_a_periodic_seam(
    cells, corner, ndim, implementation
) -> None:
    """The domain is on one side of the seam only: a point on it, or a period on, counts."""
    others = (cells if corner else (0, 7),) * (ndim - 1)
    mesh = AMRHierarchy(
        (7,) * ndim,
        ((0.1, 1.2),) * ndim,
        base_boxes=[(cells, *others)],
        periodic=(True,) * ndim,
    )
    nodes = CompositeNodes(mesh)
    seam = int(np.flatnonzero((nodes.lattice == 0).all(axis=1))[0])
    for x in (0.1, 1.2, 1.2 + 1.1, np.nextafter(0.1, 0), np.nextafter(1.2, 0)):
        # on the seam of every axis: at a corner it crosses them all
        point = np.array([[x], *[[0.1]] * (ndim - 1)])
        for values in (
            nodes.evaluation(point).toarray()[0],
            deposit(nodes, implementation, point, np.ones(1)),
        ):
            assert values[seam] == pytest.approx(1.0, abs=1e-12)
            assert np.abs(values).sum() == pytest.approx(1.0, abs=1e-12)
    # half a cell inside along the others: the gathers read the block at the seam
    middle = 0.1 + (cells[0] + 0.5) * 1.1 / 7
    for x in (0.1, 1.2, np.nextafter(0.1, 0), np.nextafter(1.2, 0)):
        check_gathers(nodes, np.array([[x], *[[middle]] * (ndim - 1)]))


@CASES
@pytest.mark.parametrize(
    ("cells", "bound", "wall"), [((0, 3), 1.0, 0.75), ((1, 4), 0.0, 0.25)]
)
def test_the_outer_bound_beyond_a_gap_has_no_weight(
    cells, bound, wall, ndim, implementation
) -> None:
    """A gap one cell wide at an outer face: no extrapolation, no wrap to the other end."""
    boxes = [(cells, *((0, 4),) * (ndim - 1))]
    nodes = CompositeNodes(AMRHierarchy((4,) * ndim, base_boxes=boxes))
    point = np.array([[bound], *[[0.4]] * (ndim - 1)])
    assert nodes.evaluation(point).nnz == 0
    assert not deposit(nodes, implementation, point, np.ones(1)).any()
    point[0] = wall
    charge = deposit(nodes, implementation, point, np.ones(1))
    assert charge.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_compiled_gathers_in_many_boxes(ndim) -> None:
    for box in BOXES[::5]:
        nodes = CompositeNodes(gapped(ndim, *box))
        check_gathers(nodes, wall_points(nodes))


@pytest.mark.parametrize("implementation", ["numpy", "pyccel", "c"])
@pytest.mark.parametrize("periodic", [False, True])
def test_a_gap_in_an_annulus(periodic, implementation) -> None:
    """A mapped mesh: the inverse of the map rounds the walls to either side."""
    parts = ((0, 2), (2, 5), (5, 9)), ((0, 3), (3, 6), (6, 16))
    boxes = [box for box in itertools.product(*parts) if box != ((2, 5), (3, 6))]
    for radii in ((1.0, 2.0), (0.1, 0.7)):
        mesh = AMRHierarchy(
            (9, 16),
            (radii, (0.0, 2.0 * np.pi)),
            base_boxes=boxes,
            map="annulus",
            periodic=(False, periodic),
        )
        nodes = CompositeNodes(mesh)
        low, high = np.array([2, 3]), np.array([5, 6])
        on_wall = np.all((nodes.lattice >= low) & (nodes.lattice <= high), axis=1)
        for point in nodes.coordinates[on_wall]:
            charge = deposit(nodes, implementation, point[:, None], np.ones(1))
            assert charge.sum() == pytest.approx(1.0, abs=1e-10)
            weights = nodes.evaluation(point[:, None])
            assert weights.sum() == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("refined", [False, True])
@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_compiled_gathers_at_the_walls(ndim, graded, refined) -> None:
    s = np.linspace(0.0, 1.0, 8)
    axis = 0.1 + 1.1 * (s + 2.0 * s**2) / 3.0
    options = {"axis_nodes": (axis,) * ndim} if graded else {}
    mesh = gapped(ndim, 0.1, 1.1, 7, **options)
    if refined:
        mesh.add_patch(level=1, box=((0, 4), *((0, 14),) * (ndim - 1)))
    nodes = CompositeNodes(mesh)
    points = wall_points(nodes)
    points = points[:, : points.shape[1] // 2]  # the coordinates
    for towards in (-10.0, 10.0):
        check_gathers(nodes, np.nextafter(points, towards))


@CASES
def test_a_corner_with_the_gap_all_around(ndim, implementation) -> None:
    """The edges and corners of a box in a larger rectangle: two or three planes to cross."""
    for box in itertools.product(((0, 2), (2, 4), (0, 4)), repeat=ndim):
        mesh = AMRHierarchy((4,) * ndim, ((0.1, 1.2),) * ndim, base_boxes=[box])
        nodes = CompositeNodes(mesh)
        # the middle of the rectangle, off the lattice where the box goes all the way
        cell = [1.3 if part == (0, 4) else 2.0 for part in box]
        point = 0.1 + 1.1 / 4 * np.array(cell)[:, None]
        for signs in itertools.product((-1.0, 0.0, 1.0), repeat=ndim):
            moved = np.nextafter(point, point + np.array(signs)[:, None])
            check(nodes, moved, implementation)


@CASES
def test_points_that_are_not_finite_have_no_weight(ndim, implementation) -> None:
    box = ((2, 7),) * ndim  # the first cell is in the gap
    nodes = CompositeNodes(AMRHierarchy((7,) * ndim, base_boxes=[box]))
    points = np.full((ndim, 3), 2 / 7)
    points[0] = np.nan, np.inf, -np.inf
    with np.errstate(invalid="raise"):
        assert not deposit(nodes, implementation, points, np.ones(3)).any()


@CASES
def test_the_patches_are_those_of_locate(ndim, implementation) -> None:
    """``deposit(patches=)`` stays with the half-open cells of `AMRHierarchy.locate`.

    The compiled 2D kernels multiply by ``1 / h``, which can round a point on a lattice
    line to its other side: they give the patch that `locate` finds there.
    """
    multiplies = ndim == 2 and implementation != "numpy"
    outside = 0
    for lower, length, n in BOXES if ndim < 3 else BOXES[::5]:
        mesh = gapped(ndim, lower, length, n)
        nodes = CompositeNodes(mesh)
        points = np.ascontiguousarray(nodes.coordinates.T)
        patches = np.empty(points.shape[1], dtype=np.int64)
        charges = np.ones(points.shape[1])
        deposit(nodes, implementation, points, charges, patches=patches)
        expected = points.copy()
        if multiplies:
            h = nodes._spacing[:, None]
            cell = np.floor((points - lower) * (1.0 / h))
            other = cell != np.floor((points - lower) / h)
            # the upper bound is in the last cell
            expected[other] = (lower + (np.minimum(cell, n - 1) + 0.5) * h)[other]
        np.testing.assert_array_equal(patches, mesh.locate(*expected))
        outside += np.count_nonzero(patches < 0)
    assert outside > 0  # walls on the upper side of the cells below the gap
    # a corner with the gap all around, at a position without rounding
    nodes = CompositeNodes(AMRHierarchy((4,) * ndim, base_boxes=[((0, 2),) * ndim]))
    corner, patches = np.full((ndim, 1), 0.5), np.zeros(1, dtype=np.int64)
    charge = deposit(nodes, implementation, corner, np.ones(1), patches=patches)
    assert charge.sum() == 1.0
    assert patches[0] == nodes.hierarchy.locate(*corner)[0] == -1


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_sizes_in_a_cell_are_those_of_the_finest_lattice(ndim, periodic) -> None:
    """To the last bit: a gather in a leaf cell does not depend on the rule for walls."""
    s = np.linspace(0.0, 1.0, 8)
    axis = 0.1 + 1.1 * (s + 2.0 * s**2) / 3.0
    options = {"refinement_ratio": 3, "periodic": (periodic,) * ndim}
    for graded in ({}, {"axis_nodes": (axis,) * ndim}):
        mesh = gapped(ndim, 0.1, 1.1, 7, **options, **graded)
        mesh.add_patch(level=1, box=((0, 6), *((0, 21),) * (ndim - 1)))
        nodes = CompositeNodes(mesh)
        points = np.random.default_rng(5).uniform(0.1, 1.2, (ndim, 2000))
        points = points[:, mesh.locate(*points) >= 0]
        _, lattice, sizes, inside = CompositeEdges(nodes)._places(points)
        assert inside.all()
        for a in range(ndim):
            position = (nodes._logical(points)[a] - nodes._origin[a]) / nodes._spacing[
                a
            ]
            np.testing.assert_array_equal(lattice[a], position)
            expected = np.full(position.size, nodes._spacing[a])
            if graded:
                ends = mesh.node_positions(mesh.max_level, a)
                cell = np.floor(position).astype(np.int64)
                expected = ends[cell + 1] - ends[cell]
            np.testing.assert_array_equal(sizes[a], expected)
