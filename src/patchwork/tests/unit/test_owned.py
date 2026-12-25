"""The owned nodes, the node fetch, the owned deposit and the owned solve on one rank.

The same under ``mpirun`` on 2 to 4 ranks: ``test_distributed.py`` (``_mpi_owned_job.py``).
"""

from __future__ import annotations

import numpy as np
import pytest
from cunumpy import kernel_testing

from patchwork import (
    AMGBackend,
    AMRHierarchy,
    CompositeNodes,
    Dirichlet,
    Neumann,
    NodalPoisson,
    PetscBackend,
)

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


BACKENDS = ["lu", "auto", "amg", "multigrid", "petsc"]


def _backend(name: str):
    module = {"amg": "pyamg", "petsc": "petsc4py"}.get(name)
    if module is not None:
        pytest.importorskip(module)
    if name == "multigrid":
        from patchwork.solvers.multigrid import MultigridBackend

        return MultigridBackend(rtol=1e-13)
    return {"amg": AMGBackend(rtol=1e-13), "petsc": PetscBackend(rtol=1e-13)}.get(
        name, name
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_every_backend_solves_the_owned_rows_on_one_rank(
    ndim: int, backend: str
) -> None:
    """On maybempi's serial communicator every backend takes the owned solve."""
    mesh = _mesh(ndim)
    reference = NodalPoisson(mesh, faces=_faces(ndim))
    nodes = reference.nodes
    points, charges = _markers(ndim)
    expected = reference.solve(charge=nodes.deposit(points, charges))
    solver = NodalPoisson(
        mesh, faces=_faces(ndim), nodes=nodes, backend=_backend(backend)
    )

    potential = solver.solve_owned(nodes.deposit_owned(points, charges))

    found = nodes.fetch(np.arange(nodes.num_nodes))(potential)
    assert np.abs(found - expected).max() <= 1e-8 * np.abs(expected).max()


@pytest.mark.parametrize("ndim", [1, 2])
def test_the_fft_solves_the_owned_rows_of_a_periodic_box(ndim: int) -> None:
    """The singular operator too: the solution of zero mean, as `solve` gives it."""
    mesh = AMRHierarchy(base_shape=(16,) * ndim, periodic=(True,) * ndim)
    solver = NodalPoisson(mesh, backend="fft")
    nodes = solver.nodes
    points, charges = _markers(ndim)
    charges = charges - charges.mean()  # a neutral box
    expected = solver.solve(charge=nodes.deposit(points, charges))

    potential = solver.solve_owned(nodes.deposit_owned(points, charges))

    assert np.allclose(potential, expected[nodes.owned], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_deposit_owned_of_markers_on_the_nodes_keeps_their_charge(ndim: int) -> None:
    """Markers on every node: on the coarse–fine edges and on the hanging nodes."""
    nodes = CompositeNodes(_mesh(ndim))
    points = nodes.coordinates.T
    charges = np.random.default_rng(ndim).normal(size=nodes.num_nodes)

    owned = nodes.deposit_owned(points, charges)

    reduced = nodes.reduction.T @ nodes.deposit(points, charges)
    assert np.allclose(owned, reduced[nodes.owned], rtol=1e-13, atol=1e-13)
    assert owned.sum() == pytest.approx(charges.sum(), rel=1e-12)
    assert (ndim == 1) or nodes.hanging.any()


def test_the_owned_solve_of_a_mesh_without_unknowns_gives_the_prescribed_values() -> (
    None
):
    mesh = AMRHierarchy(base_shape=(1,))
    solver = NodalPoisson(
        mesh, faces={"x_lower": Dirichlet(2.0), "x_upper": Dirichlet(3.0)}
    )

    assert solver.solver is None
    assert np.array_equal(solver.solve_owned(np.zeros(2)), [2.0, 3.0])


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_a_node_sum_on_one_rank_keeps_the_values_and_reduces_them_to_the_owners(
    ndim: int,
) -> None:
    """Every node, hanging ones included: the raw sum, and ``T^T`` on the owned nodes."""
    nodes = CompositeNodes(_mesh(ndim))
    points, charges = _markers(ndim)
    raw = nodes.deposit(points, charges)
    support = np.nonzero(raw)[0][::-1]  # any order

    plan = nodes.node_sum(support)

    assert np.array_equal(plan(raw[support]), raw[support])
    reduced = nodes.reduction.T @ raw
    assert np.allclose(
        plan.to_owned(raw[support]), reduced[nodes.owned], rtol=1e-13, atol=1e-13
    )
    assert nodes.hanging[support].any() == (ndim > 1)
    assert nodes.node_sum([])(np.zeros(0)).shape == (0,)
    assert not nodes.node_sum([]).to_owned(np.zeros(0)).any()


def test_a_node_sum_refuses_a_repeated_node_and_values_of_another_length() -> None:
    nodes = CompositeNodes(_mesh(2))

    with pytest.raises(ValueError, match="twice"):
        nodes.node_sum([3, 4, 3])
    with pytest.raises(IndexError, match=str(nodes.num_nodes)):
        nodes.node_sum([nodes.num_nodes])
    plan = nodes.node_sum([1, 2])
    with pytest.raises(ValueError, match="2 support nodes"):
        plan(np.zeros(3))
    with pytest.raises(ValueError, match="2 support nodes"):
        plan.to_owned(np.zeros(1))


@pytest.mark.parametrize("backend", ["lu", "petsc"])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_a_pinned_node_anchors_a_doubly_periodic_box(ndim: int, backend: str) -> None:
    """Node 0 held at zero: the stiffness solved on the other free nodes."""
    mesh = AMRHierarchy(base_shape=BASE[ndim], periodic=(True,) * ndim)
    for level, box in PATCHES[ndim]:
        mesh.add_patch(level=level, box=box)
    nodes = CompositeNodes(mesh)
    solver = NodalPoisson(mesh, nodes=nodes, pinned=[0], backend=_backend(backend))
    points, charges = _markers(ndim)
    charge = nodes.reduction.T @ nodes.deposit(points, charges - charges.mean())
    free = np.nonzero(~nodes.hanging)[0][1:]

    potential = solver.solve_owned(charge[nodes.owned])

    assert solver.fixed[0] and np.array_equal(solver.free, free)
    matrix = solver.matrix.toarray()
    expected = np.linalg.solve(matrix, charge[free])
    assert potential[0] == 0.0
    scale = np.abs(expected).max()
    assert np.abs(potential[1:] - expected).max() <= 1e-9 * scale
    assert nodes.hanging.any() == (ndim > 1)


def test_pinned_nodes_must_be_integers_of_nodes_that_do_not_hang() -> None:
    mesh = _mesh(2)
    nodes = CompositeNodes(mesh)
    hanging = int(np.nonzero(nodes.hanging)[0][0])

    with pytest.raises(TypeError, match="bool"):
        NodalPoisson(mesh, nodes=nodes, pinned=np.ones(nodes.num_nodes, dtype=bool))
    with pytest.raises(TypeError, match="float"):
        NodalPoisson(mesh, nodes=nodes, pinned=[1.5])
    with pytest.raises(IndexError, match="-1"):
        NodalPoisson(mesh, nodes=nodes, pinned=[-1])
    with pytest.raises(ValueError, match="hangs"):
        NodalPoisson(mesh, nodes=nodes, pinned=[hanging])
    repeated = NodalPoisson(mesh, nodes=nodes, pinned=np.array([5, 5], dtype=np.int32))
    assert repeated.fixed[5] and 5 not in repeated.free


# Edges and faces -------------------------------------------------------------------#
@pytest.mark.parametrize("ndim", [2, 3])
def test_one_rank_owns_every_free_edge_and_face(ndim) -> None:
    from patchwork import CompositeEdges, CompositeFaces

    nodes = CompositeNodes(_mesh(ndim))
    edges = CompositeEdges(nodes)
    faces = CompositeFaces(edges)
    for space, count in ((edges, edges.num_edges), (faces, faces.num_faces)):
        assert np.array_equal(space.owned, np.flatnonzero(~space.hanging))
        index = space.owned_index
        assert np.array_equal(index[space.owned], np.arange(space.owned.size))
        assert np.all(index[space.hanging] == -1)
        values = space.reduction @ np.sin(np.arange(count, dtype=float))
        every = np.arange(count)
        assert np.allclose(space.fetch(every)(values[space.owned]), values)
    rng = np.random.default_rng(7)
    local = rng.random(edges.num_edges)
    summed = edges.edge_sum(np.arange(edges.num_edges))
    assert np.allclose(summed(local), local)
    assert np.allclose(summed.to_owned(local), (edges.reduction.T @ local)[edges.owned])
    support = np.arange(faces.num_faces)
    assert np.allclose(faces.face_sum(support)(np.ones(faces.num_faces)), 1.0)


def test_edge_and_face_transports_check_their_inputs() -> None:
    from patchwork import CompositeEdges, CompositeFaces
    from patchwork.spaces.owned import view

    edges = CompositeEdges(CompositeNodes(_mesh(2)))
    faces = CompositeFaces(edges)
    with pytest.raises(IndexError, match="edge"):
        edges.fetch([edges.num_edges])
    with pytest.raises(ValueError, match="twice"):
        faces.face_sum([0, 0])
    with pytest.raises(ValueError, match="owned faces"):
        faces.fetch([0])(np.zeros(1))
    with pytest.raises(ValueError, match="support edges"):
        edges.edge_sum([0, 1])(np.zeros(3))
    with pytest.raises(TypeError, match="CompositeNodes"):
        view(edges.nodes.hierarchy)


def test_a_sum_of_nothing_is_a_float_zero() -> None:
    nodes = CompositeNodes(_mesh(2))

    owned = nodes.node_sum([]).to_owned([])

    assert owned.dtype == np.float64
    assert owned.shape == nodes.owned.shape
    assert not owned.any()


DEVICE_CHECK = """
import cunumpy as xp
import numpy as np

from patchwork import CompositeEdges, CompositeFaces, CompositeNodes
from patchwork.tests.unit.test_owned import _markers, _mesh

assert xp.get_backend() == "cupy"
nodes = CompositeNodes(_mesh(2))
rng = np.random.default_rng(0)
points, charges = _markers(2)
reduced = nodes.reduction.T @ xp.to_numpy(nodes.deposit(points, charges))
assert np.allclose(nodes.deposit_owned(points, charges), reduced[nodes.owned])
edges = CompositeEdges(nodes)
faces = CompositeFaces(edges)
for space, total in (
    (nodes, nodes.node_sum), (edges, edges.edge_sum), (faces, faces.face_sum)
):
    count = space.reduction.shape[0]
    values = rng.normal(size=space.owned.size)
    whole = np.zeros(count)
    whole[space.owned] = values
    whole = space.reduction @ whole
    # a device array as well as a host one
    for given in (values, xp.asarray(values)):
        found = space.fetch(np.arange(count))(given)
        assert isinstance(found, np.ndarray)
        assert np.allclose(found, whole)
    support = rng.permutation(count)
    summed = total(support)
    assert np.allclose(summed(whole[support]), whole[support])
    expected = (space.reduction.T @ whole)[space.owned]
    assert np.allclose(summed.to_owned(whole[support]), expected)
"""


def test_the_transports_with_cupy_as_the_active_backend() -> None:
    """The values stay on the host, whatever arrays the plans pack."""
    kernel_testing.run_in_fake_cupy_subprocess(
        DEVICE_CHECK, env={"CUNUMPY_BACKEND": "cupy"}, timeout=300
    )
