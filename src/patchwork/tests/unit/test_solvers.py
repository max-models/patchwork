"""Boundary cases of the `CellOperator` backend option."""

from __future__ import annotations

import numpy as np
import pytest

import patchwork.solvers.cell_operator as cell_operator
from patchwork import AMRHierarchy, CellOperator, Dirichlet, Neumann
from patchwork.solvers.backends import LUBackend
from patchwork.solvers.cell_operator import CellMultigrid, CellMultigridBackend

FACES = ("x_lower", "x_upper", "y_lower", "y_upper")


def _mesh(n: int = 16) -> AMRHierarchy:
    mesh = AMRHierarchy(base_shape=(n, n))
    mesh.add_patch(level=1, box=((n // 2, 3 * n // 2),) * 2)
    return mesh


def test_an_unknown_cell_backend_is_refused() -> None:
    mesh = AMRHierarchy(base_shape=(4, 4))
    with pytest.raises(ValueError, match="backend must be one of"):
        CellOperator(mesh, reaction=1.0, backend="other")


def test_the_auto_threshold_is_inclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    mesh = AMRHierarchy(base_shape=(4, 4))
    unknowns = 16
    monkeypatch.setattr(cell_operator, "AUTO_LU_UNKNOWNS", unknowns)
    at = CellOperator(mesh, reaction=1.0, backend="auto")
    assert at._chosen_backend.name == "lu"
    assert at._factorization is not None
    below = CellOperator(mesh, reaction=1.0, backend="auto")
    monkeypatch.setattr(cell_operator, "AUTO_LU_UNKNOWNS", unknowns - 1)
    above = CellOperator(mesh, reaction=1.0, backend="auto")
    assert below._chosen_backend.name == "lu"
    assert above._chosen_backend.name == "multigrid"
    assert isinstance(above.solver, CellMultigrid)
    assert above._factorization is None


def _close(found: np.ndarray, expected: np.ndarray, tolerance: float = 1.0e-8) -> None:
    scale = max(float(np.abs(expected).max()), 1.0)
    assert np.abs(found - expected).max() < tolerance * scale


def test_backend_objects_and_their_options_are_taken() -> None:
    mesh = _mesh(12)
    options = {
        "faces": {face: Dirichlet(0.0) for face in FACES},
        "reaction": 1.0,
        "rtol": 1.0e-11,
    }
    direct = CellOperator(mesh, backend=LUBackend(), **options)
    found = CellOperator(mesh, backend=CellMultigridBackend(rtol=1.0e-11), **options)
    assert isinstance(direct.solver, type(None))
    assert direct._factorization is not None
    assert isinstance(found.solver, CellMultigrid)
    assert found._factorization is None
    source = lambda x, y: np.exp(-((x - 0.4) ** 2 + (y - 0.55) ** 2) / 0.02)  # noqa: E731
    expected = direct.solve(source)
    _close(found.solve(source), expected)


def test_iterative_solver_waits_for_the_first_solve_when_factorize_is_false() -> None:
    mesh = _mesh(12)
    operator = CellOperator(
        mesh,
        faces={face: Dirichlet(0.0) for face in FACES},
        reaction=1.0,
        backend="multigrid",
        factorize=False,
    )
    assert operator.solver is None
    operator.solve(1.0)
    assert isinstance(operator.solver, CellMultigrid)


def test_petsc_backend_of_cell_operator_matches_the_lu() -> None:
    pytest.importorskip("petsc4py")
    mesh = _mesh(12)
    options = {
        "faces": {face: Dirichlet(0.0) for face in FACES},
        "reaction": 1.0,
        "rtol": 1.0e-11,
    }
    direct = CellOperator(mesh, backend="lu", **options)
    found = CellOperator(mesh, backend="petsc", **options)
    source = lambda x, y: np.exp(-((x - 0.4) ** 2 + (y - 0.55) ** 2) / 0.02)  # noqa: E731
    expected = direct.solve(source)
    _close(found.solve(source), expected)


def test_symmetric_and_conservative_cell_operators_pick_their_krylov_method() -> None:
    mesh = _mesh(64)
    faces = {face: Dirichlet(0.0) for face in FACES}
    symmetric = CellOperator(mesh, faces=faces, reaction=1.0, coarse_fine="symmetric")
    conservative = CellOperator(
        mesh, faces=faces, reaction=1.0, coarse_fine="conservative"
    )
    assert symmetric._chosen_backend.name == "multigrid"
    assert conservative._chosen_backend.name == "multigrid"
    assert symmetric.solver.symmetric is True
    assert conservative.solver.symmetric is False
    # one level: no coarse-fine face makes the conservative variant unsymmetric
    uniform = AMRHierarchy(base_shape=(8, 8))
    single = CellOperator(uniform, reaction=1.0, coarse_fine="conservative")
    assert single._factorization is not None or single.solver is not None


def test_3d_cell_operator_takes_the_multigrid() -> None:
    mesh = AMRHierarchy(base_shape=(8, 8, 8))
    mesh.add_patch(level=1, box=((4, 12),) * 3)
    faces = {
        face: Dirichlet(0.0)
        for face in ("x_lower", "x_upper", "y_lower", "y_upper", "z_lower", "z_upper")
    }
    options = {
        "diffusion": lambda x, y, z: 1.0 + 0.2 * x,
        "reaction": 0.5,
        "faces": faces,
        "coarse_fine": "conservative",
        "rtol": 1.0e-11,
    }
    source = lambda x, y, z: np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z)  # noqa: E731
    direct = CellOperator(mesh, backend="lu", **options).solve(source)
    iterative = CellOperator(mesh, backend="multigrid", **options)
    assert isinstance(iterative.solver, CellMultigrid)
    _close(iterative.solve(source), direct, 1.0e-7)


def test_gauss_seidel_multigrid_matches_chebyshev() -> None:
    mesh = _mesh(12)
    faces = {
        "x_lower": Dirichlet(0.0),
        "x_upper": Neumann(0.0),
        "y_lower": Neumann(0.0),
        "y_upper": Neumann(0.0),
    }
    options = {
        "faces": faces,
        "reaction": 1.0,
        "coarse_fine": "symmetric",
        "rtol": 1.0e-11,
    }
    source = lambda x, y: np.cos(np.pi * x) * np.cos(0.5 * np.pi * y)  # noqa: E731
    direct = CellOperator(mesh, backend="lu", **options).solve(source)
    found = CellOperator(
        mesh,
        backend=CellMultigridBackend(rtol=1.0e-11, smoother="gauss-seidel"),
        **options,
    ).solve(source)
    _close(found, direct, 1.0e-7)
