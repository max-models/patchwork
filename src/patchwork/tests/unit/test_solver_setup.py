"""Cheaper construction and memory of the solver spaces and operators."""

from __future__ import annotations

import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    CellOperator,
    CompositeCells,
    CompositeNodes,
    Dirichlet,
    NodalPoisson,
)
from patchwork.solvers.multigrid import MultigridBackend
from patchwork.spaces.boundaries import INNER, faces_of

FACES = ("x_lower", "x_upper", "y_lower", "y_upper")


def _nested(n: int = 16) -> AMRHierarchy:
    mesh = AMRHierarchy(base_shape=(n, n))
    mesh.add_patch(level=1, box=((n // 2, 3 * n // 2),) * 2)
    mesh.add_patch(level=2, box=((3 * n // 2, 5 * n // 2),) * 2)
    return mesh


def test_the_geometry_and_ranks_are_made_when_asked_for() -> None:
    mesh = AMRHierarchy(base_shape=(12, 10))
    mesh.add_patch(level=1, box=((6, 18), (4, 16)))
    nodes = CompositeNodes(mesh)
    assert nodes._cell_size is None and nodes._cell_centers is None
    assert nodes._cell_ranks is None and nodes._node_ranks is None
    assert nodes._keys is None
    spacing = mesh.spacing(mesh.max_level)
    lower = np.asarray(mesh.lower_bound) + nodes.cell_lower * spacing
    size = nodes.cell_span[:, None] * spacing
    np.testing.assert_allclose(nodes.cell_size, size)
    np.testing.assert_allclose(nodes.cell_centers, lower + 0.5 * size)
    assert np.array_equal(nodes.cell_ranks, np.zeros(nodes.cell_span.size, int))
    assert np.array_equal(nodes.node_ranks, np.zeros(nodes.num_nodes, int))
    # a lookup after the build rebuilds the sorted keys from the lattice
    node = nodes._lookup(np.array([6]), np.array([4]))
    assert node[0] >= 0
    np.testing.assert_allclose(
        nodes.coordinates[node[0]],
        np.asarray(mesh.lower_bound) + spacing * np.array([6.0, 4.0]),
    )


def test_a_coarse_node_space_has_the_same_nodes_and_boundary_nodes() -> None:
    mesh = _nested(8)
    full = CompositeNodes(mesh)
    coarse = CompositeNodes(mesh, coarse=True)
    assert coarse.num_nodes == full.num_nodes
    assert np.array_equal(coarse.hanging, full.hanging)
    assert np.array_equal(coarse.cell_corners, full.cell_corners)
    assert (coarse.reduction != full.reduction).nnz == 0
    for face in (*faces_of(2), INNER):
        assert np.array_equal(coarse.face_nodes(face), full.face_nodes(face))
    assert coarse.volumes.size == 0
    # the interpolation of a coarse function works on the lightweight space
    points = coarse.coordinates[:20].T
    assert np.allclose(coarse.evaluation(points).sum(axis=1), 1.0)


def test_the_multigrid_setup_leaves_the_optional_arrays_unbuilt() -> None:
    mesh = _nested(12)
    backend = MultigridBackend(matrix_free=False)
    solver = NodalPoisson(mesh, backend=backend)
    nodes = solver.nodes
    assert nodes._cell_size is None and nodes._cell_centers is None
    assert nodes._cell_ranks is None and nodes._node_ranks is None
    assert nodes._keys is None
    assert solver._load is None
    assert solver.solver._node_transfer is None
    source = np.ones(nodes.num_nodes)
    solver.solve(source)
    # a lumped source multiplies the volume instead of building a second load
    assert solver._load is None
    np.testing.assert_allclose(
        solver.load.toarray(),
        np.asarray(solver.integral_load @ np.diag(nodes.volumes)),
    )


@pytest.mark.parametrize("coarse_fine", ["conservative", "symmetric"])
def test_cell_operator_in_3d_uses_its_iterative_backends(coarse_fine: str) -> None:
    mesh = AMRHierarchy(base_shape=(8, 8, 8))
    mesh.add_patch(level=1, box=((4, 12),) * 3)

    def exact(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.sin(np.pi * x) * np.cos(1.3 * y) * np.cos(0.7 * z)

    def source(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return (np.pi**2 + 1.69 + 0.49 + 1.0) * exact(x, y, z)

    faces = {face: Dirichlet(exact) for face in faces_of(3)}
    options = {
        "diffusion": 1.0,
        "reaction": 1.0,
        "faces": faces,
        "coarse_fine": coarse_fine,
    }
    cells = CompositeCells(mesh)
    x, y, z = cells.centers.T
    exact_direct = CellOperator(mesh, cells=cells, backend="lu", **options).solve(
        source(x, y, z)
    )
    for backend in ("multigrid", "auto"):
        solver = CellOperator(mesh, cells=cells, backend=backend, **options)
        found = solver.solve(source(x, y, z))
        assert np.allclose(found, exact_direct, atol=1.0e-9)
        assert np.abs(found - exact(x, y, z)).max() < 2.0e-2
        if backend == "multigrid":
            assert solver.iterations <= 20
