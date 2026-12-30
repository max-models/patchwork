"""Solves that start from the last solutions (``warm_start`` of the multigrid backends)."""

from __future__ import annotations

import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    AnnulusMap,
    CellOperator,
    DistributedMultigridBackend,
    EmbeddedDirichlet,
    MultigridBackend,
    Neumann,
    NodalPoisson,
)
from patchwork.solvers.cell_operator import CellMultigridBackend
from patchwork.solvers.warm_start import SolutionHistory

NODAL = {
    "multigrid": MultigridBackend,
    "distributed": DistributedMultigridBackend,
}


def _mesh(n: int = 32, **options) -> AMRHierarchy:
    mesh = AMRHierarchy(base_shape=(n, n), **options)
    mesh.add_patch(level=1, box=((n // 2, 3 * n // 2), (n // 2, 3 * n // 2)))
    return mesh


def _blob(points: np.ndarray, step: int) -> np.ndarray:
    """A smooth source that crosses a fifth of a cell of a 32 x 32 grid per step."""
    x, y = points.T
    return np.exp(-((x - 0.4 - 0.2 * step / 32) ** 2 + (y - 0.5) ** 2) / 0.02)


def _march(solve, iterations, points, steps: int = 8) -> tuple[list[int], np.ndarray]:
    counts, solution = [], np.zeros(0)
    for step in range(steps):
        solution = solve(_blob(points, step))
        counts.append(iterations())
    return counts, solution


def _nodal(kind: str, warm_start: int, mesh=None, **options) -> NodalPoisson:
    return NodalPoisson(
        mesh or _mesh(), backend=NODAL[kind](warm_start=warm_start), **options
    )


def _relative_residual(solver: NodalPoisson, source: np.ndarray) -> float:
    b = solver.load @ source + solver.constant
    phi = solver.solve(source)[solver.unknowns]
    return float(np.linalg.norm(b - solver.matrix @ phi) / np.linalg.norm(b))


@pytest.mark.parametrize("kind", NODAL)
def test_a_moving_source_takes_fewer_iterations(kind: str) -> None:
    results = {}
    for warm_start in (0, 4):
        solver = _nodal(kind, warm_start)
        results[warm_start] = _march(
            solver.solve, lambda s=solver: s.solver.iterations, solver.nodes.coordinates
        )
    (cold, expected), (warm, found) = results[0], results[4]
    assert warm[0] == cold[0]  # nothing is kept yet
    assert max(warm[4:]) <= min(cold[4:]) - 2
    assert np.abs(found - expected).max() < 1e-8 * np.abs(expected).max()


@pytest.mark.parametrize("n", [32, 128])  # the general and the compiled solver
def test_cells_take_fewer_iterations_too(n: int) -> None:
    results = {}
    for warm_start in (0, 4):
        mesh = _mesh(n)
        operator = CellOperator(
            mesh, backend=CellMultigridBackend(warm_start=warm_start)
        )
        results[warm_start] = _march(
            operator.solve,
            lambda one=operator: one.iterations,
            operator.cells.centers,
        )
        assert operator._fast_mode == (n == 128)
    (cold, expected), (warm, found) = results[0], results[4]
    assert sum(warm[4:]) <= sum(cold[4:]) - 4
    assert np.abs(found - expected).max() < 1e-8 * np.abs(expected).max()


@pytest.mark.parametrize("n", [32, 128])
def test_the_same_cell_source_twice(n: int) -> None:
    operator = CellOperator(_mesh(n), backend=CellMultigridBackend(warm_start=2))
    source = _blob(operator.cells.centers, 0)
    first = operator.solve(source)
    again = operator.solve(source)
    assert operator.iterations <= 1
    assert np.abs(again - first).max() < 1e-9 * np.abs(first).max()
    assert not np.any(operator.solve(np.zeros_like(source)))
    operator.set_reaction(3.0)
    assert not len(operator.solver.history)


@pytest.mark.parametrize("kind", NODAL)
def test_the_same_source_twice_and_a_zero_one(kind: str) -> None:
    solver = _nodal(kind, 2)
    source = _blob(solver.nodes.coordinates, 0)
    first = solver.solve(source)
    again = solver.solve(source)
    assert solver.solver.iterations <= 1
    assert np.abs(again - first).max() < 1e-9 * np.abs(first).max()
    assert not np.any(solver.solve(np.zeros_like(source)))
    assert np.all(np.isfinite(solver.solve(source)))


@pytest.mark.parametrize("kind", NODAL)
def test_a_new_operator_keeps_the_solutions(kind: str) -> None:
    solver = _nodal(kind, 3)
    source = _blob(solver.nodes.coordinates, 0)
    solver.solve(source)
    assert len(solver.solver.history) == 1
    solver.set_coefficient(np.full(solver.nodes.cell_centers.shape[0], 7.0))
    assert len(solver.solver.history) == 1
    assert _relative_residual(solver, source) < 1e-9
    solver.set_reaction(np.full(solver.nodes.num_nodes, 5.0))
    assert len(solver.solver.history) == 2
    assert _relative_residual(solver, source) < 1e-9


def test_a_stencil_solver_keeps_the_solutions() -> None:
    mesh = _mesh()
    solver = NodalPoisson(
        mesh, backend=MultigridBackend(warm_start=3, matrix_free=True)
    )
    source = _blob(solver.nodes.coordinates, 0)
    solver.solve(source)
    assert len(solver.solver.history) == 1
    solver.set_reaction(5.0)
    assert len(solver.solver.history) == 1
    assert _relative_residual(solver, source) < 1e-9


def test_a_changed_operator_takes_fewer_iterations() -> None:
    mesh = AMRHierarchy((32, 64), map=AnnulusMap(2))
    bounds = mesh.bounds
    x0 = 0.5 * (bounds[0][0] + bounds[0][1])
    y0 = 0.5 * (bounds[1][0] + bounds[1][1])
    counts = {}
    for warm_start in (0, 4):
        solver = NodalPoisson(mesh, backend=MultigridBackend(warm_start=warm_start))
        x, y = solver.nodes.coordinates.T
        iterations = []
        for step in range(10):
            solver.set_reaction(0.2 + 0.1 * step)
            source = np.exp(-((x - x0 - 0.05 * step) ** 2 + (y - y0) ** 2) / 0.02)
            found = solver.solve(source)
            iterations.append(solver.solver.iterations)
        counts[warm_start] = iterations
        assert _relative_residual(solver, source) < 1e-9
        assert np.all(np.isfinite(found))
    assert sum(counts[4][2:]) <= sum(counts[0][2:]) - 8


@pytest.mark.parametrize("kind", NODAL)
def test_singular_and_unsymmetric_operators(kind: str) -> None:
    faces = dict.fromkeys(("x_lower", "x_upper", "y_lower", "y_upper"), Neumann(0.0))
    disc = EmbeddedDirichlet(
        inside=lambda p: np.sum((p - 0.52) ** 2, axis=0) < 0.11**2, value=1.0
    )
    for options in ({"faces": faces}, {"embedded": [disc]}):
        warm, cold = (_nodal(kind, k, **options) for k in (3, 0))
        found, expected = (
            _march(s.solve, lambda s=s: s.solver.iterations, s.nodes.coordinates)
            for s in (warm, cold)
        )
        assert sum(found[0]) < sum(expected[0])
        difference = np.abs(found[1] - expected[1]).max()
        assert difference < 1e-7 * np.abs(expected[1]).max()


@pytest.mark.parametrize("kind", NODAL)
def test_a_copied_solver_has_a_history_of_its_own(kind: str) -> None:
    solver = _nodal(kind, 3)
    source = _blob(solver.nodes.coordinates, 0)
    solver.solve(source)
    other = solver.rebuild(_mesh())
    other.solve(_blob(solver.nodes.coordinates, 1))
    assert (len(solver.solver.history), len(other.solver.history)) == (1, 2)


def test_retargeting_takes_the_images_of_the_new_operator() -> None:
    rng = np.random.default_rng(4)
    square = rng.normal(size=(20, 20))
    first = square @ square.T + 20.0 * np.eye(20)
    second = first + np.diag(rng.uniform(0.1, 2.0, 20))
    history = SolutionHistory(3)
    x, y = rng.normal(size=20), rng.normal(size=20)
    history.add(x, first @ x)
    history.add(y, first @ y)
    history.retarget(lambda v: second @ v)
    wanted = second @ (2.0 * x - 0.5 * y)
    guess = history.start(wanted)
    assert guess is not None
    assert np.linalg.norm(second @ guess - wanted) < 1e-10 * np.linalg.norm(wanted)
    history.retarget(lambda v: v[:5])  # wrong shape: the history is forgotten
    assert not len(history)


def test_dependent_solutions_do_no_harm() -> None:
    rng = np.random.default_rng(3)
    square = rng.normal(size=(20, 20))
    matrix = square @ square.T + 20.0 * np.eye(20)
    history = SolutionHistory(5)
    x = rng.normal(size=20)
    tiny = 1e-14 * rng.normal(size=20)
    for one in (x, 2.0 * x, x + tiny, rng.normal(size=20)):
        history.add(one, matrix @ one)
    wanted = matrix @ (3.0 * x)
    guess = history.start(wanted)
    assert guess is not None
    assert np.linalg.norm(matrix @ guess - wanted) < 1e-10 * np.linalg.norm(wanted)


@pytest.mark.parametrize("size", [-1, 1.5])
def test_the_number_of_solutions_is_checked(size: float) -> None:
    with pytest.raises(ValueError, match="warm_start"):
        SolutionHistory(size)  # type: ignore[arg-type]


def test_a_history_of_none_keeps_nothing() -> None:
    history = SolutionHistory(0)
    assert history.start(np.ones(3)) is None
    calls = []
    b = np.ones(3)
    history.solve(b, 1.0, 1e-10, lambda x: x, lambda r, size: calls.append(size) or r)
    assert calls == [1.0]
    assert not len(history)
