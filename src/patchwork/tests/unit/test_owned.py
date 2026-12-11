"""The owned nodes, the node fetch, the owned deposit and the owned solve on one rank.

The same under ``mpirun`` on 2 to 4 ranks: ``test_distributed.py`` (``_mpi_owned_job.py``).
"""

from __future__ import annotations

import numpy as np
import pytest

from patchwork import AMRHierarchy, CompositeNodes, Dirichlet, Neumann, NodalPoisson

PATCHES = {
    1: [(1, ((6, 20),)), (2, ((14, 30),))],
    2: [(1, ((0, 12), (8, 24))), (1, ((16, 28), (4, 14))), (2, ((36, 52), (10, 26)))],
    3: [(1, ((4, 14), (6, 16), (2, 12))), (2, ((10, 22), (14, 26), (6, 18)))],
}
BASE = {1: (16,), 2: (16, 16), 3: (8, 8, 8)}


def _mesh(ndim: int, periodic: bool = False) -> AMRHierarchy:
    mesh = AMRHierarchy(
        base_shape=BASE[ndim], periodic=(periodic,) + (False,) * (ndim - 1)
    )
    for level, box in PATCHES[ndim]:
        mesh.add_patch(level=level, box=box)
    return mesh


def _faces(ndim: int) -> dict:
    faces = {"x_lower": Dirichlet(1.0), "x_upper": Neumann(0.5)}
    if ndim > 1:
        faces["y_upper"] = Dirichlet(0.3)
    return faces


def _markers(ndim: int, count: int = 2000):
    rng = np.random.default_rng(ndim)
    return rng.uniform(-0.05, 1.05, (ndim, count)), rng.normal(0.5, 1.0, count)


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_owned_nodes_are_the_non_hanging_nodes_of_the_rank(ndim: int) -> None:
    nodes = NodalPoisson(_mesh(ndim)).nodes

    assert np.array_equal(nodes.owned, np.nonzero(~nodes.hanging)[0])
    assert np.array_equal(nodes.owned_index[nodes.owned], np.arange(nodes.owned.size))
    assert (nodes.owned_index[nodes.hanging] == -1).all()
    assert (ndim == 1) or nodes.hanging.any()


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_fetch_interpolates_hanging_nodes(ndim: int) -> None:
    nodes = NodalPoisson(_mesh(ndim)).nodes
    values = np.random.default_rng(0).normal(size=nodes.num_nodes)
    values = nodes.reduction @ values  # continuous: the hanging nodes interpolated
    wanted = np.concatenate((np.nonzero(nodes.hanging)[0], [0, 0, nodes.num_nodes - 1]))

    found = nodes.fetch(wanted)(values[nodes.owned])

    assert np.allclose(found, values[wanted], rtol=1e-14, atol=1e-14)


def test_a_fetch_takes_any_node_once_or_more_and_float32_values() -> None:
    nodes = NodalPoisson(_mesh(2)).nodes
    values = np.linspace(0.0, 1.0, nodes.owned.size, dtype=np.float32)
    whole = np.zeros(nodes.num_nodes)
    whole[nodes.owned] = values
    whole = nodes.reduction @ whole

    assert nodes.fetch([])(values).shape == (0,)
    found = nodes.fetch([3, 3, 5])(values)
    assert found.dtype == np.float64
    assert np.allclose(found, whole[[3, 3, 5]])
    with pytest.raises(IndexError, match=str(nodes.num_nodes)):
        nodes.fetch([nodes.num_nodes])
    with pytest.raises(IndexError, match="-1"):
        nodes.fetch([-1])
    with pytest.raises(ValueError, match="owned nodes"):
        nodes.fetch([1])(values[:-1])


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_deposit_owned_is_the_reduced_deposit(ndim: int, periodic: bool) -> None:
    if periodic and ndim == 3:
        pytest.skip("periodic: 1D and 2D")
    nodes = CompositeNodes(_mesh(ndim, periodic))
    points, charges = _markers(ndim)

    owned = nodes.deposit_owned(points, charges)

    reduced = nodes.reduction.T @ nodes.deposit(points, charges)
    assert np.allclose(owned, reduced[nodes.owned], rtol=1e-13, atol=1e-13)
    assert not reduced[nodes.hanging].any()


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_deposit_owned_keeps_the_total_charge(ndim: int) -> None:
    nodes = NodalPoisson(_mesh(ndim)).nodes
    points, charges = _markers(ndim)
    inside = (points >= 0.0).all(axis=0) & (points <= 1.0).all(axis=0)
    patches = np.empty(charges.size, dtype=np.int64)

    owned = nodes.deposit_owned(points, charges, patches=patches)

    assert owned.sum() == pytest.approx(charges[inside].sum(), rel=1e-12)
    assert (patches[~inside] == -1).all()
    assert not nodes.deposit_owned(np.zeros((ndim, 0)), np.zeros(0)).any()


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_owned_solve_gives_the_solve(ndim: int) -> None:
    mesh = _mesh(ndim)
    solver = NodalPoisson(mesh, faces=_faces(ndim))
    nodes = solver.nodes
    points, charges = _markers(ndim)
    expected = solver.solve(charge=nodes.deposit(points, charges))

    potential = solver.solve_owned(nodes.deposit_owned(points, charges))

    assert np.allclose(potential, expected[nodes.owned], rtol=1e-12, atol=1e-12)
    found = nodes.fetch(np.arange(nodes.num_nodes))(potential)
    assert np.allclose(found, expected, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="owned nodes"):
        solver.solve_owned(np.zeros(nodes.owned.size + 1))


def test_the_owned_solve_of_a_mesh_without_unknowns_gives_the_prescribed_values() -> (
    None
):
    mesh = AMRHierarchy(base_shape=(1,))
    solver = NodalPoisson(
        mesh, faces={"x_lower": Dirichlet(2.0), "x_upper": Dirichlet(3.0)}
    )

    assert solver.solver is None
    assert np.array_equal(solver.solve_owned(np.zeros(2)), [2.0, 3.0])
