"""The leaf cells and nodes found point by point (`LeafLattice`) against `CompositeNodes`."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import scipy.sparse as sparse

from patchwork import AMRHierarchy
from patchwork.solvers.multigrid import coarser_hierarchies, prolongation
from patchwork.spaces import leaf_lattice
from patchwork.spaces.boundaries import INNER, faces_of
from patchwork.spaces.leaf_lattice import LeafLattice, alike, unique_places
from patchwork.spaces.nodes import CompositeNodes


def _mesh(base, patches=(), **kwargs) -> AMRHierarchy:
    mesh = AMRHierarchy(base_shape=base, **kwargs)
    for level, box in patches:
        mesh.add_patch(level=level, box=box)
    return mesh


#: two levels, a jump of two levels at a corner, patches side by side and on the walls
NESTED = (
    (1, ((0, 12), (4, 16))),
    (1, ((12, 24), (4, 12))),
    (2, ((0, 16), (8, 24))),
    (2, ((20, 32), (8, 20))),
    (3, ((8, 24), (16, 32))),
)
MESHES = {
    "line": lambda: _mesh((16,), ((1, ((4, 20),)), (2, ((12, 24),)))),
    "nested": lambda: _mesh((16, 12), NESTED),
    "periodic": lambda: _mesh((16, 12), NESTED, periodic=(True, False)),
    "both periodic": lambda: _mesh(
        (8, 8), ((1, ((0, 4), (0, 16))), (1, ((12, 16), (4, 8)))), periodic=(True, True)
    ),
    "one cell wide": lambda: _mesh((1, 8), periodic=(True, False)),
    "ratio four": lambda: _mesh(
        (8, 8), ((1, ((8, 24), (8, 16))), (2, ((40, 80), (36, 60)))), refinement_ratio=4
    ),
    "graded": lambda: _mesh(
        (8, 8),
        ((1, ((4, 12), (0, 8))),),
        axis_nodes=[np.linspace(0, 1, 9) ** 1.5, None],
    ),
    "gap": lambda: _mesh(
        (12, 8),
        ((1, ((4, 8), (4, 16))),),
        base_boxes=[((0, 4), (0, 8)), ((4, 8), (0, 4)), ((8, 12), (0, 8))],
    ),
    "gap, periodic": lambda: _mesh(
        (12, 8), base_boxes=[((2, 12), (0, 8))], periodic=(True, False)
    ),
    "box": lambda: _mesh(
        (6, 6, 8),
        ((1, ((2, 10), (0, 8), (4, 12))), (2, ((8, 16), (4, 12), (12, 20)))),
        periodic=(False, False, True),
    ),
}


@pytest.fixture(params=MESHES)
def mesh(request) -> AMRHierarchy:
    return MESHES[request.param]()


def test_the_nodes_are_those_of_the_composite_nodes(mesh) -> None:
    nodes, leaf = CompositeNodes(mesh), LeafLattice(mesh)
    points, hangs = leaf.nodes()
    np.testing.assert_array_equal(points, nodes.lattice)
    np.testing.assert_array_equal(hangs, nodes.hanging)
    np.testing.assert_array_equal(leaf.hanging(points), nodes.hanging)
    for face in (*faces_of(mesh.ndim), INNER):
        on_face = np.zeros(nodes.num_nodes, dtype=bool)
        on_face[nodes.face_nodes(face)] = True
        found = leaf.on_face(points, face)
        np.testing.assert_array_equal(found[~hangs], on_face[~hangs], err_msg=face)


def test_the_nodes_of_boxes_add_up(mesh) -> None:
    leaf = LeafLattice(mesh)
    points, hangs = leaf.nodes()
    cut = int(leaf.cells[0]) // 3
    high = leaf.cells.copy()
    high[0] = cut
    low = np.zeros_like(high)
    low[0] = cut + 1
    parts = leaf.nodes(high=high), leaf.nodes(low=low)
    np.testing.assert_array_equal(np.concatenate([p for p, _ in parts]), points)
    np.testing.assert_array_equal(np.concatenate([h for _, h in parts]), hangs)
    nothing, _ = leaf.nodes(low=leaf.cells + 1, high=leaf.cells + 2)
    assert nothing.shape == (0, mesh.ndim)


def test_the_boundaries_near_a_box_hold_its_hanging_nodes(mesh) -> None:
    leaf = LeafLattice(mesh)
    points, hangs = leaf.nodes()
    third = np.maximum(leaf.cells // 3, 1)
    for start in np.ndindex(*(3,) * mesh.ndim):
        low = np.array(start) * third
        high = np.minimum(low + third, leaf.cells)
        near = leaf.refined_boundaries(low[None], high[None])
        inside = np.all((points >= low) & (points <= high), axis=1)
        assert np.isin(leaf.keys(points[inside & hangs]), near).all()
        assert np.isin(near, leaf.keys(points)).all()
        # a box one period further has the same nodes
        shift = np.where(leaf.periodic, leaf.cells, 0)
        beyond = leaf.refined_boundaries((low - shift)[None], (high - shift)[None])
        assert np.isin(leaf.keys(points[inside & hangs]), beyond).all()


def test_the_leaf_cells(mesh) -> None:
    nodes, leaf = CompositeNodes(mesh), LeafLattice(mesh)
    lattice = np.stack(
        np.meshgrid(*(np.arange(n) for n in leaf.cells), indexing="ij"), axis=-1
    ).reshape(-1, mesh.ndim)
    cell = nodes._leaf_cells().reshape(-1)
    expected = np.where(cell >= 0, nodes.cell_patch[cell], -1)
    np.testing.assert_array_equal(leaf.patches_at(lattice), expected)
    outside = np.where(leaf.periodic, 0, -1)[None, :]
    if not all(leaf.periodic):
        assert leaf.patches_at(outside)[0] == -1


def test_a_small_table_splits_the_points(mesh, monkeypatch) -> None:
    leaf = LeafLattice(mesh)
    points, hangs = leaf.nodes()
    monkeypatch.setattr(leaf_lattice, "MAX_TABLE", 27)
    np.testing.assert_array_equal(leaf.hanging(points), hangs)


def _dense(found: np.ndarray, rows: sparse.csr_matrix, nodes, leaf) -> np.ndarray:
    result = np.zeros((rows.shape[0], nodes.num_nodes))
    column = np.searchsorted(leaf.keys(nodes.lattice), found)
    np.testing.assert_array_equal(leaf.keys(nodes.lattice)[column], found)
    result[:, column] = rows.toarray()
    return result


def test_the_hanging_nodes_take_the_same_values(mesh) -> None:
    nodes, leaf = CompositeNodes(mesh), LeafLattice(mesh)
    found, rows = leaf.reduction(leaf.keys(nodes.lattice))
    np.testing.assert_allclose(
        _dense(found, rows, nodes, leaf), nodes.reduction.toarray(), atol=1e-15
    )


def test_the_interpolation_between_the_levels(mesh) -> None:
    fine, finer = CompositeNodes(mesh), LeafLattice(mesh)
    coarser = coarser_hierarchies(mesh, 4)
    for hierarchy in coarser:
        coarse, leaf = CompositeNodes(hierarchy), LeafLattice(hierarchy)
        everything = np.arange(coarse.num_nodes), np.arange(fine.num_nodes)
        expected = prolongation(coarse, everything[0], fine, everything[1])
        found, rows = leaf.interpolation(np.asarray(fine.lattice, np.int64), finer)
        np.testing.assert_allclose(
            _dense(found, rows, coarse, leaf), expected.toarray(), atol=1e-14
        )
        fine, finer = coarse, leaf
    if len(coarser) == 0:
        assert min(mesh.base_shape) < 4


def test_a_point_in_a_gap_has_no_value() -> None:
    fine = MESHES["gap"]()
    leaf = LeafLattice(fine)
    coarse = LeafLattice(coarser_hierarchies(fine, 4)[0])
    with pytest.raises(RuntimeError, match="outside the domain"):
        coarse.interpolation(np.array([[12, 14]]), leaf)


@pytest.mark.parametrize("width", [1, 7, 10**6])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_unique_places_is_a_unique_with_the_inverse(width: int, dtype: type) -> None:
    """With a table (dense keys) and with a sort; of one type, as ranks exchange it."""
    keys = np.random.default_rng(2).integers(-width, width, 50).astype(dtype)
    for some in (keys, keys[:0]):
        found, place = unique_places(some)
        expected, inverse = np.unique(some, return_inverse=True)
        assert found.dtype == np.int64
        np.testing.assert_array_equal(found, expected)
        np.testing.assert_array_equal(place, inverse.reshape(-1))


@pytest.mark.parametrize("name", MESHES)
def test_the_patches_that_touch_boxes(name: str) -> None:
    """Every patch and period by which a box touches it, against all pairs."""
    mesh = MESHES[name]()
    leaf = LeafLattice(mesh)
    rng = np.random.default_rng(3)
    lower = rng.integers(-2, leaf.cells + 1, (40, leaf.ndim))
    upper = lower + rng.integers(0, leaf.cells // 2 + 2, lower.shape)
    # the whole domain too, and a point at its corner
    lower = np.concatenate((lower, np.zeros((2, leaf.ndim), dtype=np.int64)))
    upper = np.concatenate((upper, [leaf.cells, 0 * leaf.cells]))
    for levels in ((0,), range(1, leaf.finest + 1), range(leaf.finest + 1)):
        periods = [
            (0, n, -n) if p else (0,)
            for n, p in zip(leaf.cells, leaf.periodic, strict=True)
        ]
        expected = {
            (box, patch, *shift)
            for box in range(len(lower))
            for patch in np.flatnonzero(np.isin(leaf.levels, list(levels)))
            for shift in itertools.product(*periods)
            if np.all(leaf.lower[patch] <= upper[box] + shift)
            and np.all(leaf.upper[patch] >= lower[box] + shift)
        }
        box, patch, shift = leaf.touching(lower, upper, levels)
        found = list(zip(box, patch, *shift.T, strict=True))
        assert len(found) == len(set(found))
        assert set(found) == expected
    nothing = np.zeros((0, leaf.ndim), dtype=np.int64)
    assert all(len(part) == 0 for part in leaf.touching(nothing, nothing, range(2)))


def test_equal_rows_are_found_together() -> None:
    rows = np.array([[2, 1], [0, 3], [2, 1], [0, 2], [0, 3], [2, 1]])
    assert [same.tolist() for same in alike(rows)] == [[3], [1, 4], [0, 2, 5]]
    assert alike(rows[:0]) == []
    assert [same.tolist() for same in alike(rows[:1])] == [[0]]
