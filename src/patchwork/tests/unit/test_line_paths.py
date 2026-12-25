"""The path deposit and the edge gather of a 1D mesh, on the line kernels."""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest
from methodcard import card

from patchwork import AMRHierarchy, CompositeEdges, CompositeNodes, Line
from patchwork.spaces import edges as edges_module
from patchwork.tests.unit.test_kernels import IMPLEMENTATIONS


def _three_levels(periodic: bool) -> AMRHierarchy:
    mesh = AMRHierarchy((16,), bounds=((-0.5, 1.5),), periodic=(periodic,))
    mesh.add_patch(level=1, box=((8, 24),))
    mesh.add_patch(level=2, box=((24, 40),))
    return mesh


MESHES = {
    "bounded": lambda: _three_levels(False),
    "periodic": lambda: _three_levels(True),
    "graded": lambda: Line([-0.5, -0.4, -0.1, 0.5, 0.6, 1.5]),
    "graded periodic": lambda: Line([-0.5, -0.4, -0.1, 0.5, 0.6], period=2.0),
    "one cell": lambda: AMRHierarchy((1,), bounds=((-0.5, 1.5),), periodic=(True,)),
}


@pytest.fixture(params=IMPLEMENTATIONS, autouse=True)
def implementation(request):
    with xp.kernels.use_host_kernel_implementation(request.param):
        yield request.param


@pytest.fixture(params=MESHES)
def space(request) -> CompositeEdges:
    return CompositeEdges(CompositeNodes(MESHES[request.param]()))


def _paths(space: CompositeEdges, count: int = 400):
    """Paths short and several periods long, with ends inside and outside the domain."""
    rng = np.random.default_rng(1)
    lower, upper = space.nodes.hierarchy.bounds[0]
    length = upper - lower
    start = rng.uniform(lower - 0.5 * length, upper + 0.5 * length, (1, count))
    step = rng.uniform(-0.2, 0.2, (1, count)) * length
    step[0, ::7] *= 20.0
    start[0, :3] = lower, upper, upper + length
    step[0, :3] = length, -length, 0.0
    return start, start + step, rng.normal(size=count)


def _by_patches(space: CompositeEdges, monkeypatch, method: str, *args):
    """The same method composed patch by patch."""
    with monkeypatch.context() as patch:
        patch.setattr(space, "_line_grid", lambda: None)
        return getattr(space, method)(*args)


def test_the_deposit_equals_the_patch_composition(space, monkeypatch) -> None:
    start, end, charges = _paths(space)
    assert space._line_grid() is not None
    current = space.deposit_paths(start, end, charges)
    assert current.shape == (space.num_edges,)
    assert np.abs(current).max() > 1.0
    by_patches = _by_patches(space, monkeypatch, "deposit_paths", start, end, charges)
    np.testing.assert_allclose(current, by_patches, atol=1e-11)
    np.testing.assert_allclose(
        current, space._deposit_pieces(start, end, charges), atol=1e-11
    )


def test_the_charge_is_conserved_and_the_work_is_the_field_along_the_paths(space):
    rng = np.random.default_rng(2)
    nodes = space.nodes
    lower, upper = nodes.hierarchy.bounds[0]
    start = rng.uniform(lower, upper, (1, 200))
    end = rng.uniform(lower, upper, (1, 200))
    charges = rng.normal(size=200)
    current = space.deposit_paths(start, end, charges)
    change = nodes.deposit(end, charges) - nodes.deposit(start, charges)
    np.testing.assert_allclose(
        (space.gradient @ nodes.reduction).T @ current,
        nodes.reduction.T @ change,
        atol=1e-12,
    )
    potential = nodes.reduction @ rng.normal(size=nodes.num_nodes)
    at = nodes.evaluation(end) @ potential - nodes.evaluation(start) @ potential
    assert current @ (space.gradient @ potential) == pytest.approx(
        charges @ at, abs=1e-11
    )


def test_the_gather_equals_the_evaluation(space, monkeypatch) -> None:
    rng = np.random.default_rng(3)
    lower, upper = space.nodes.hierarchy.bounds[0]
    points = rng.uniform(lower - 0.5, upper + 0.5, (1, 500))
    values = space.reduction @ rng.normal(size=space.num_edges)
    field = space.gather(points, values)
    assert field.shape == points.shape
    expected = space.evaluation(points)[0] @ values
    np.testing.assert_allclose(field[0], expected, atol=1e-11)
    by_patches = _by_patches(space, monkeypatch, "gather", points, values)
    np.testing.assert_allclose(field, by_patches, atol=1e-11)


def test_the_gather_at_the_nodes_the_walls_and_outside(space) -> None:
    line = space._line_grid()
    values = np.arange(1.0, space.num_edges + 1.0)
    fields = values / space.length
    lower, upper = space.nodes.hierarchy.bounds[0]
    nodes = space.nodes.coordinates[:, 0]
    # at a node the cell to its right, at the upper wall the last one
    at = np.append(nodes, upper)[None]
    expected = np.append(fields, fields[-1])[: nodes.size]
    expected = np.append(expected, fields[0] if line.periodic else fields[-1])
    np.testing.assert_array_equal(space.gather(at, values)[0], expected)
    outside = np.array([[np.nan, np.inf, -np.inf, lower - 0.1, upper + 0.1]])
    field = space.gather(outside, values)[0]
    np.testing.assert_array_equal(field[:3], 0.0)
    if not line.periodic:
        np.testing.assert_array_equal(field[3:], 0.0)
    else:
        assert np.all(field[3:] != 0.0)


def test_no_paths_no_points_and_other_arrays(space) -> None:
    nothing = np.zeros((1, 0))
    assert np.all(space.deposit_paths(nothing, nothing, nothing[0]) == 0.0)
    assert space.gather(nothing, np.zeros(space.num_edges)).shape == (1, 0)
    start, end, charges = (a.astype(np.float32) for a in _paths(space, 40))
    expected = space.deposit_paths(
        start.astype(float), end.astype(float), charges.astype(float)
    )
    np.testing.assert_array_equal(space.deposit_paths(start, end, charges), expected)
    wide = [np.repeat(a, 2, axis=-1)[..., ::2] for a in (start, end, charges)]
    assert not wide[0].flags.c_contiguous
    np.testing.assert_array_equal(space.deposit_paths(*wide), expected)
    values = np.arange(1.0, space.num_edges + 1.0)
    np.testing.assert_array_equal(
        space.gather(wide[0], values), space.gather(start.astype(float), values)
    )


def test_the_method_card_is_on_the_path_deposit() -> None:
    """The docs render it by this name."""
    assert card(CompositeEdges.deposit_paths).equations
    with pytest.raises(LookupError):
        card(CompositeEdges._line_grid)


def test_columns_picked_by_a_mask(space) -> None:
    """``start[:, mask]`` of ``(1, k)`` has strides (8, 8), flagged C-contiguous all the
    same: a compiled kernel given it corrupts memory."""
    start, end, charges = _paths(space, 400)
    mask = np.arange(400) % 3 == 0
    picked = start[:, mask], end[:, mask], charges[mask]
    assert picked[0].strides == (8, 8)
    copies = [np.array(a, order="C") for a in picked]
    np.testing.assert_array_equal(
        space.deposit_paths(*picked), space.deposit_paths(*copies)
    )
    values = np.arange(1.0, space.num_edges + 1.0)
    np.testing.assert_array_equal(
        space.gather(picked[0], values), space.gather(copies[0], values)
    )


def test_a_path_that_is_not_finite_deposits_nothing(space) -> None:
    lower, upper = space.nodes.hierarchy.bounds[0]
    middle = 0.5 * (lower + upper)
    start = np.array([[np.nan, middle, -np.inf]])
    end = np.array([[middle, np.inf, middle]])
    assert np.all(space.deposit_paths(start, end, np.ones(3)) == 0.0)


@pytest.mark.parametrize("far", [1e12, 1e300, np.finfo(float).max])
def test_a_far_end_of_a_bounded_line_is_cut_at_the_wall(far) -> None:
    space = CompositeEdges(CompositeNodes(_three_levels(False)))
    start = np.array([[0.2, 0.2, -far]])
    end = np.array([[-far, far, far]])
    charges = np.array([1.0, 2.0, 3.0])
    cut = space.deposit_paths(
        np.array([[0.2, 0.2, -0.5]]), np.array([[-0.5, 1.5, 1.5]]), charges
    )
    assert np.abs(cut).max() > 1.0
    np.testing.assert_array_equal(space.deposit_paths(start, end, charges), cut)


def test_wrong_shapes_are_refused(space) -> None:
    values = np.zeros(space.num_edges)
    with pytest.raises(ValueError, match="points of a 1D mesh"):
        space.gather(np.zeros((2, 3)), values)
    with pytest.raises(ValueError, match="edge values"):
        space.gather(np.zeros((1, 3)), np.zeros(space.num_edges + 1))


def test_the_walls_are_inside_to_the_last_bit() -> None:
    bounds = (-0.3, 0.4)  # 5 cells of it end one ulp below 0.4
    for cells in range(1, 40):
        mesh = AMRHierarchy((cells,), bounds=(bounds,))
        space = CompositeEdges(CompositeNodes(mesh))
        values = np.ones(space.num_edges)
        assert np.all(space.gather(np.array([bounds]), values) != 0.0), cells


@pytest.mark.parametrize("box", [((3, 16),), ((0, 13),)])
def test_a_gap_at_a_wall_goes_patch_by_patch(box) -> None:
    space = CompositeEdges(CompositeNodes(AMRHierarchy((16,), base_boxes=[box])))
    assert space._line_grid() is None
    # within rounding of the gap's wall: still in the cell at that wall
    wall = 3 / 16 if box[0][0] else 13 / 16
    points = np.array([[np.nextafter(wall, 0.0), np.nextafter(wall, 1.0)]])
    assert np.all(space.gather(points, np.ones(space.num_edges)) == 16.0)


@pytest.mark.parametrize("gap", [False, True])
@pytest.mark.parametrize("periodic", [False, True])
def test_a_gap_goes_patch_by_patch(gap, periodic, monkeypatch) -> None:
    calls = []
    for name in ("deposit_paths_line_1d", "gather_edges_line_1d"):
        kernel = getattr(edges_module, name)

        def counted(*args, kernel=kernel, name=name):
            calls.append(name)
            kernel(*args)

        monkeypatch.setattr(edges_module, name, counted)
    boxes = [((0, 6),), ((10, 16),)] if gap else [((0, 10),), ((10, 16),)]
    mesh = AMRHierarchy((16,), base_boxes=boxes, periodic=(periodic,))
    space = CompositeEdges(CompositeNodes(mesh))
    start = np.array([[0.1, 0.8]])
    end = np.array([[0.3, 0.9]])
    current = space.deposit_paths(start, end, np.ones(2))
    space.gather(start, np.ones(space.num_edges))
    np.testing.assert_allclose(
        current, space._deposit_pieces(start, end, np.ones(2)), atol=1e-12
    )
    assert len(calls) == (0 if gap else 2)
