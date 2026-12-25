"""`Line`: the 1D mesh of sorted nodes, alone and taken from a refined hierarchy.

Every space and solve gives on ``hierarchy.line()`` what it gives on the hierarchy; the two
number their nodes, edges and cells differently, so the values are compared in the order of
their positions. Runs serially and under ``mpirun -n N python -m pytest`` (see ``test_mpi.py``).
"""

from __future__ import annotations

import numpy as np
import pytest
from maybempi import MPI

from patchwork import (
    AMRHierarchy,
    CellOperator,
    CompositeCells,
    CompositeEdges,
    CompositeNodes,
    Dirichlet,
    IdentityMap,
    Line,
    Neumann,
    NodalPoisson,
)

NODES = np.array([-1.0, -0.9, -0.6, 0.1, 0.3, 1.5])
PERIOD = 3.2
WALLS = ("x_lower", "x_upper")


def refined(periodic: bool = False, graded: bool = False, ratio: int = 2):
    """Three levels with two refined regions, one of them at the lower end."""
    n = 12
    nodes = None
    if graded:
        s = np.linspace(0.0, 1.0, n + 1)
        nodes = (-0.4 + 2.0 * (s + 0.12 * np.sin(2 * np.pi * s)),)
    mesh = AMRHierarchy(
        (n,),
        None if graded else ((-0.4, 1.6),),
        periodic=(periodic,),
        refinement_ratio=ratio,
        axis_nodes=nodes,
        comm=MPI.COMM_SELF,
    )
    mesh.add_patch(level=1, box=((0, 3 * ratio),))
    mesh.add_patch(level=1, box=((5 * ratio, 9 * ratio),))
    mesh.add_patch(level=2, box=((0, 2 * ratio**2),))
    mesh.add_patch(level=2, box=((6 * ratio**2, 8 * ratio**2),))
    return mesh


def close(actual, expected, tolerance: float = 1e-12) -> None:
    """Equal to ``tolerance`` relative to the largest expected value, which is not zero."""
    scale = np.abs(expected).max()
    assert scale > 0.0
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance * scale)


def order_of(positions) -> np.ndarray:
    return np.argsort(np.asarray(positions).reshape(-1))


MESHES = pytest.mark.parametrize(
    "mesh",
    [
        refined(),
        refined(periodic=True),
        refined(graded=True),
        refined(periodic=True, graded=True),
        refined(ratio=3),
    ],
    ids=["walls", "periodic", "graded", "graded periodic", "ratio 3"],
)


# The mesh --------------------------------------------------------------------------- #


def test_a_line_holds_its_nodes() -> None:
    line = Line(NODES)
    np.testing.assert_array_equal(line.nodes, NODES)
    assert line.period is None and line.periodic == (False,)
    assert line.bounds == ((-1.0, 1.5),) and line.max_level == 0
    nodes = CompositeNodes(line)
    np.testing.assert_array_equal(nodes.coordinates[:, 0], NODES)
    np.testing.assert_allclose(
        nodes.volumes, [0.05, 0.2, 0.5, 0.45, 0.7, 0.6], rtol=1e-14
    )
    assert line.line() is line


def test_a_periodic_line_has_a_last_cell_back_to_the_first_node() -> None:
    line = Line(NODES, period=PERIOD)
    np.testing.assert_array_equal(line.nodes, NODES)
    assert line.period == pytest.approx(PERIOD, rel=1e-15)
    nodes = CompositeNodes(line)
    np.testing.assert_array_equal(nodes.coordinates[:, 0], NODES)
    np.testing.assert_allclose(
        nodes.volumes, [0.4, 0.2, 0.5, 0.45, 0.7, 0.95], rtol=1e-14
    )
    # a quarter into the last cell, and the same point one period on
    x = 1.5 + 0.25 * 0.7
    for point in (x, x + PERIOD, x - 2 * PERIOD):
        charge = nodes.deposit(np.array([[point]]), np.array([2.0]))
        np.testing.assert_allclose(charge, [0.5, 0, 0, 0, 0, 1.5], atol=1e-13)


def test_the_nodes_are_copied_and_read_only() -> None:
    given = NODES.copy()
    line = Line(given)
    given[0] = -7.0
    assert line.nodes[0] == -1.0
    with pytest.raises(ValueError, match="read-only"):
        line.nodes[0] = 0.0


@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.int64])
def test_other_precisions_are_kept_in_float64(dtype) -> None:
    line = Line(np.array([0, 1, 3, 7], dtype=dtype), period=np.float32(8))
    assert line.nodes.dtype == np.float64
    np.testing.assert_array_equal(line.nodes, [0.0, 1.0, 3.0, 7.0])
    assert NodalPoisson(Line([0, 1, 3, 7])).solve(np.ones(4)).dtype == np.float64


@pytest.mark.parametrize("period", [None, 10.0])
@pytest.mark.parametrize(
    ("nodes", "message"),
    [
        ([0.0, 2.0, 1.0, 0.5], r"node 2 \(.*1\.0.*\) lies below node 1"),
        ([0.0, 1.0, 1.0, 1.0], r"node 2 \(.*1\.0.*\) repeats node 1"),
        ([0.0, 1.0, np.nan, np.inf], "node 2 is not finite: nan"),
        ([-np.inf, 1.0, 0.0], "node 0 is not finite: -inf"),
        ([], r"at least 2 nodes, got shape \(0,\)"),
        ([1.0], r"at least 2 nodes, got shape \(1,\)"),
        (3.0, r"at least 2 nodes, got shape \(\)"),
        ([[0.0, 1.0], [2.0, 3.0]], r"at least 2 nodes, got shape \(2, 2\)"),
    ],
)
def test_bad_nodes_are_refused_with_the_first_bad_index(nodes, message, period) -> None:
    with pytest.raises(ValueError, match=message):
        Line(nodes, period=period)


@pytest.mark.parametrize(
    "period", [2.5, np.nextafter(2.5, 0.0), 2.4, 0.0, -3.0, np.nan, np.inf]
)
def test_a_period_within_the_span_is_refused(period) -> None:
    with pytest.raises(ValueError, match="must be finite and exceed the span"):
        Line(NODES, period=period)


def test_a_last_cell_lost_to_rounding_is_refused() -> None:
    """``x_0 + period`` rounds onto the last node though the period exceeds the span."""
    nodes = np.array([1.0e9, 1.0e9 + 1.0])
    with pytest.raises(ValueError, match="must be finite and exceed the span"):
        Line(nodes, period=np.nextafter(1.0, 2.0))


def test_a_line_is_not_refined() -> None:
    with pytest.raises(
        ValueError, match=r"refine an AMRHierarchy and take its line\(\)"
    ):
        Line(NODES).add_patch(level=1, box=((0, 2),))


def test_a_period_equal_to_a_rounded_span_is_refused() -> None:
    """``-3 + (0.1 + 3)`` rounds to above 0.1: a last cell of one rounding error."""
    nodes = np.array([-3.0, 0.1])
    span = nodes[1] - nodes[0]
    assert nodes[0] + span > nodes[1]
    with pytest.raises(ValueError, match="must be finite and exceed the span"):
        Line(nodes, period=span)


def test_a_line_is_regridded_and_saved_as_a_hierarchy(tmp_path) -> None:
    line = Line(NODES, period=PERIOD)
    line.allocate_field("u")
    path = tmp_path / f"line{MPI.COMM_WORLD.Get_rank()}.h5"
    line.save(path)
    for kind in (AMRHierarchy, Line):
        loaded = kind.load(path, comm=MPI.COMM_SELF)
        assert type(loaded) is AMRHierarchy and loaded.field_names == ("u",)
        np.testing.assert_array_equal(loaded.line().nodes, NODES)
        assert loaded.periodic == (True,)
    fine = line.regrid({0: np.arange(6) == 0})
    assert fine.max_level == 1 and fine.line().nodes.size > NODES.size


def on_the_wall(mesh, x: float) -> tuple[float, float, float]:
    """The charge, the value of a constant and the field at a marker on ``x``."""
    nodes = CompositeNodes(mesh)
    edges = CompositeEdges(nodes)
    point = np.array([[x]])
    return (
        float(nodes.deposit(point, np.ones(1)).sum()),
        float((nodes.evaluation(point) @ np.ones(nodes.num_nodes))[0]),
        float(np.asarray(edges.gather(point, np.ones(edges.num_edges))).reshape(-1)[0]),
    )


# where (upper - lower) / h rounds above n, on the uniform or on the graded axis
WALL_CASES = [
    *((-1.0, 1.1, 7), (-0.4, 1.7, 7), (0.1, 1.2, 7), (0.6, 1.1, 7)),
    *((-1.0, -0.6, 3), (-1.0, -0.2, 3), (-1.0, 0.6, 3), (-1.0, 1.7, 3)),
    *((0.0, 1.0, 5), (-0.4, 1.6, 12)),
]


@pytest.mark.parametrize(("lower", "upper", "n"), WALL_CASES)
def test_a_marker_on_a_wall_keeps_its_charge(lower, upper, n) -> None:
    s = np.linspace(0.0, 1.0, n + 1)
    graded = lower + (upper - lower) * (s + 2.0 * s**2) / 3.0
    graded[-1] = upper
    uniform = AMRHierarchy((n,), ((lower, upper),), comm=MPI.COMM_SELF)
    for mesh in (Line(graded), uniform, uniform.line()):
        for x in (lower, upper):
            charge, value, field = on_the_wall(mesh, x)
            assert charge == pytest.approx(1.0, rel=1e-12)
            assert value == pytest.approx(1.0, rel=1e-12)
            assert field > 0.0
        # just outside there is none
        assert on_the_wall(mesh, upper + 1e-9)[0] == 0.0


@pytest.mark.parametrize("ndim", [2, 3])
def test_a_marker_on_a_wall_of_a_box_keeps_its_charge(ndim) -> None:
    """The kernel of 2D multiplies by ``1 / h``, which rounds otherwise than the division."""
    for lower, upper, n in [*WALL_CASES, (-1.0, -0.3, 3)]:
        box = AMRHierarchy((n,) * ndim, ((lower, upper),) * ndim, comm=MPI.COMM_SELF)
        nodes = CompositeNodes(box)
        middle = 0.5 * (lower + upper)
        # on each upper face, and on the corner
        points = np.full((ndim, ndim + 1), middle)
        points[np.arange(ndim), np.arange(ndim)] = upper
        points[:, -1] = upper
        for point in points.T:
            charge = nodes.deposit(point[:, None], np.ones(1)).sum()
            assert charge == pytest.approx(1.0, rel=1e-12), (lower, upper, n)
        values = nodes.evaluation(points) @ np.ones(nodes.num_nodes)
        np.testing.assert_allclose(values, 1.0, rtol=1e-12)


# The smallest lines ----------------------------------------------------------------- #


def test_one_cell() -> None:
    line = Line([1.0, 3.0])
    nodes, edges = CompositeNodes(line), CompositeEdges(CompositeNodes(line))
    np.testing.assert_allclose(
        nodes.deposit(np.array([[1.5]]), np.array([4.0])), [3.0, 1.0]
    )
    np.testing.assert_allclose(
        edges.deposit_paths(np.array([[1.5]]), np.array([[2.5]]), np.array([4.0])),
        [2.0],
    )
    potential = NodalPoisson(
        line, faces={"x_lower": Dirichlet(1.0), "x_upper": Neumann(3.0)}
    ).solve(np.zeros(2))
    np.testing.assert_allclose(potential, [1.0, 7.0], rtol=1e-13)
    # -u'' = 1 between grounded walls, one cell of size 2: 2 u / (h/2) = h
    np.testing.assert_allclose(CellOperator(line).solve(1.0), [1.0], rtol=1e-13)


def test_two_periodic_cells_are_the_fewest() -> None:
    """Both cells join the same two nodes; one periodic cell (one node) is refused."""
    line = Line([1.0, 1.5], period=2.0)
    nodes = CompositeNodes(line)
    edges = CompositeEdges(nodes)
    np.testing.assert_allclose(nodes.volumes, [1.0, 1.0])
    # in the last cell, from 1.5 to 3, a third of the way back to the first node
    np.testing.assert_allclose(
        nodes.deposit(np.array([[2.0]]), np.array([3.0])), [1.0, 2.0]
    )
    # all the way round: the charge crosses every cell once and comes back
    current = edges.deposit_paths(np.array([[1.2]]), np.array([[3.2]]), np.array([2.0]))
    np.testing.assert_allclose(np.abs(current), [2.0, 2.0])
    # the two edges in parallel, 1/0.5 + 1/1.5, with a unit charge on the free node
    potential = NodalPoisson(line, pinned=[0]).solve(charge=np.array([-1.0, 1.0]))
    np.testing.assert_allclose(potential, [0.0, 0.375], atol=1e-14)
    with pytest.raises(ValueError, match="at least 2 nodes"):
        Line([1.0], period=2.0)


# A hierarchy's line ----------------------------------------------------------------- #


@MESHES
def test_the_line_of_a_hierarchy_has_its_leaf_nodes(mesh) -> None:
    line = mesh.line()
    expected = np.sort(CompositeNodes(mesh).coordinates[:, 0])
    assert mesh.max_level == 2 and isinstance(line, Line)
    assert np.unique(np.diff(expected).round(12)).size >= 3
    np.testing.assert_allclose(line.nodes, expected, rtol=0, atol=1e-15)
    assert line.periodic == mesh.periodic and line.bounds == mesh.bounds


@MESHES
def test_deposit_and_evaluation_agree(mesh) -> None:
    a, b = CompositeNodes(mesh), CompositeNodes(mesh.line())
    order = order_of(a.coordinates)
    rng = np.random.default_rng(3)
    # inside, on every node, and on a periodic line beyond the ends
    x = np.concatenate([rng.uniform(-0.4, 1.6, 500), a.coordinates[:, 0]])
    if mesh.periodic[0]:
        x = np.concatenate([x, rng.uniform(-3.0, 4.0, 200)])
    points = x[None, :]
    charges = rng.normal(size=x.size)
    close(b.deposit(points, charges), a.deposit(points, charges)[order])
    values = rng.normal(size=a.num_nodes)
    close(b.evaluation(points) @ values[order], a.evaluation(points) @ values)
    close(b.volumes, a.volumes[order])
    close((b.mass() @ values[order]), (a.mass() @ values)[order])


@MESHES
def test_paths_edge_gather_and_edge_mass_agree(mesh) -> None:
    a, b = (CompositeEdges(CompositeNodes(m)) for m in (mesh, mesh.line()))
    assert a.num_edges == b.num_edges
    rng = np.random.default_rng(5)
    # the edges of the hierarchy from left to right, by their place in a linear field
    middle = 0.5 * (
        b.nodes.hierarchy.node_positions(0, 0)[1:]
        + b.nodes.hierarchy.node_positions(0, 0)[:-1]
    )
    order = np.asarray(a.evaluation(middle[None, :])[0].argmax(axis=1)).reshape(-1)
    assert np.unique(order).size == a.num_edges
    start = rng.uniform(-0.4, 1.6, (1, 400))
    # short paths, and some across many cells (and the periodic end)
    end = start + rng.normal(scale=0.4, size=start.shape)
    if not mesh.periodic[0]:
        end = np.clip(end, -0.4, 1.6)
    charges = rng.normal(size=400)
    current = b.deposit_paths(start, end, charges)
    close(current, a.deposit_paths(start, end, charges)[order])
    # the charge that moved is the divergence of the current, on the line itself
    change = b.nodes.deposit(end, charges) - b.nodes.deposit(start, charges)
    close(b.gradient.T @ current, change)
    values = rng.normal(size=a.num_edges)
    points = rng.uniform(-0.4, 1.6, (1, 300))
    close(b.gather(points, values[order]), a.gather(points, values))
    close(b.mass() @ values[order], (a.mass() @ values)[order])


CONDITIONS = {
    "grounded": None,
    "biased": {"x_lower": Dirichlet(2.0), "x_upper": Dirichlet(-1.0)},
    "flux": {"x_lower": Neumann(0.7), "x_upper": Dirichlet(-1.0)},
}


@pytest.mark.parametrize("faces", CONDITIONS.values(), ids=CONDITIONS)
@MESHES
def test_the_node_solves_agree(mesh, faces) -> None:
    line = mesh.line()
    order = order_of(CompositeNodes(mesh).coordinates)
    if mesh.periodic[0]:
        # nothing else fixes the constant: the same node held at zero on both
        a = NodalPoisson(mesh, pinned=[int(order[4])])
        b = NodalPoisson(line, pinned=[4])
    else:
        a, b = (NodalPoisson(m, faces=faces) for m in (mesh, line))
    source = np.random.default_rng(7).normal(size=a.nodes.num_nodes)
    if mesh.periodic[0]:
        source -= (a.nodes.volumes @ source) / a.nodes.volumes.sum()
    close(b.solve(source[order]), a.solve(source)[order])


@pytest.mark.parametrize("faces", CONDITIONS.values(), ids=CONDITIONS)
@MESHES
def test_the_cell_solves_agree(mesh, faces) -> None:
    """With the two-point flux at the level jumps, which is the flux of every face of a line."""
    options = {
        "faces": None if mesh.periodic[0] else faces,
        "reaction": 0.8,
        "diffusion": lambda x: 1.0 + 0.5 * np.sin(np.pi * x),
        "coarse_fine": "symmetric",
    }
    a, b = (CellOperator(m, **options) for m in (mesh, mesh.line()))
    order = order_of(a.cells.centers)
    source = np.random.default_rng(9).normal(size=a.cells.num_cells)
    close(b.solve(source[order]), a.solve(source)[order])


class Curved(IdentityMap):
    """A map that is not known to be the identity."""

    is_identity = False


def test_hierarchies_without_a_line() -> None:
    with pytest.raises(ValueError, match="not a 2D one"):
        AMRHierarchy((4, 4), comm=MPI.COMM_SELF).line()
    with pytest.raises(ValueError, match="not a 3D one"):
        AMRHierarchy((2, 2, 2), comm=MPI.COMM_SELF).line()
    with pytest.raises(ValueError, match="leave a gap"):
        AMRHierarchy((8,), base_boxes=[((0, 3),), ((5, 8),)], comm=MPI.COMM_SELF).line()
    with pytest.raises(ValueError, match="mapped hierarchy has no line"):
        AMRHierarchy((8,), map=Curved(1), comm=MPI.COMM_SELF).line()
    # boxes that touch leave none
    touching = AMRHierarchy((8,), base_boxes=[((3, 8),), ((0, 3),)], comm=MPI.COMM_SELF)
    np.testing.assert_allclose(touching.line().nodes, np.arange(9) / 8, atol=1e-16)


def test_the_line_is_that_of_the_patches_there_are() -> None:
    mesh = AMRHierarchy((4,), comm=MPI.COMM_SELF)
    before = mesh.line()
    mesh.add_patch(level=1, box=((2, 4),))
    assert before.nodes.size == 5 and mesh.line().nodes.size == 6


# Convergence ------------------------------------------------------------------------ #


def test_poisson_converges_at_second_order_on_a_graded_line() -> None:
    """``phi = sin(3 x) + x^2`` on cells that shrink smoothly to a fifth at the wall."""

    def exact(x):
        return np.sin(3.0 * x) + x**2

    errors = []
    for n in (20, 40, 80, 160):
        s = np.linspace(0.0, 1.0, n + 1)
        line = Line((s + 2.0 * s**2) / 3.0)
        assert np.diff(line.nodes).max() > 3.0 * np.diff(line.nodes).min()
        solver = NodalPoisson(line, faces={face: Dirichlet(exact) for face in WALLS})
        x = line.nodes
        error = solver.solve(9.0 * np.sin(3.0 * x) - 2.0) - exact(x)
        errors.append(np.abs(error).max())
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert errors[0] > 1e-6
    np.testing.assert_allclose(orders, 2.0, atol=0.1)


# Ranks ------------------------------------------------------------------------------ #


def test_every_rank_has_the_whole_line() -> None:
    world = MPI.COMM_WORLD
    size = world.Get_size()
    mesh = AMRHierarchy((16,), comm=world)
    mesh.add_patch(level=1, box=((0, 8),), ranks=size - 1)
    mesh.add_patch(level=1, box=((8, 16),), ranks=0)
    mesh.add_patch(level=2, box=((4, 12),))
    line = mesh.line()
    assert line.comm.Get_size() == 1
    expected = CompositeNodes(line)
    everywhere = world.allgather(line.nodes)
    for nodes in everywhere:
        np.testing.assert_array_equal(nodes, everywhere[0])
    assert expected.num_nodes == 17 + 8 + 4
    # each rank solves on its own: nothing waits for the ranks that do not
    if world.Get_rank() == 0:
        x = line.nodes
        potential = NodalPoisson(line).solve(np.full(x.size, 2.0))
        np.testing.assert_allclose(potential, x * (1.0 - x), atol=1e-13)
        assert CompositeCells(line).num_cells == x.size - 1
    # a deposit is that of the rank's own markers
    charge = expected.deposit(np.array([[0.4]]), np.array([1.0 + world.Get_rank()]))
    assert charge.sum() == pytest.approx(1.0 + world.Get_rank())
