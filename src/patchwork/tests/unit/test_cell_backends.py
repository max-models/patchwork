"""The iterative backends of `CellOperator`: multigrid, AMG and the auto rule."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse.linalg

import patchwork.solvers.cell_operator as cell_operator
from patchwork import (
    AMRHierarchy,
    CellOperator,
    CompositeCells,
    Dirichlet,
    EmbeddedDirichlet,
    EmbeddedFloating,
    Neumann,
    cell_body,
)
from patchwork.solvers.cell_operator import CellMultigrid, CellMultigridBackend

FACES = ("x_lower", "x_upper", "y_lower", "y_upper")


def _mesh(n: int = 16, **kwargs) -> AMRHierarchy:
    mesh = AMRHierarchy(base_shape=(n, n), **kwargs)
    mesh.add_patch(level=1, box=((n // 2, 3 * n // 2),) * 2)
    return mesh


def _diffusion(x, y):
    return 1.0 + 0.5 * np.sin(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y)


def _source(x, y):
    return np.exp(-((x - 0.45) ** 2 + (y - 0.55) ** 2) / 0.02)


def _close(found: np.ndarray, expected: np.ndarray, tolerance: float = 1.0e-8) -> None:
    scale = max(float(np.abs(expected).max()), 1.0)
    assert np.abs(found - expected).max() < tolerance * scale


@pytest.mark.parametrize("backend", ["multigrid", "amg"])
@pytest.mark.parametrize("coarse_fine", ["symmetric", "conservative"])
@pytest.mark.parametrize(
    "faces",
    [
        {face: Dirichlet(0.0) for face in FACES},
        {"x_lower": Dirichlet(0.5), "x_upper": Neumann(0.0), "y_lower": Neumann(0.0)},
        {"x_lower": Dirichlet(1.0), "x_upper": Neumann(0.0)},
    ],
)
def test_iterative_backends_match_the_lu(backend: str, coarse_fine: str, faces):
    if backend == "amg":
        pytest.importorskip("pyamg")
    mesh = _mesh(12)
    options = {
        "diffusion": _diffusion,
        "reaction": 1.5,
        "faces": faces,
        "coarse_fine": coarse_fine,
        "rtol": 1.0e-12,
    }
    direct = CellOperator(mesh, backend="lu", **options)
    iterative = CellOperator(mesh, backend=backend, **options)
    expected = direct.solve(_source)
    found = iterative.solve(_source)
    assert iterative.last_solve == "iterative"
    assert iterative._factorization is None and iterative.solver is not None
    _close(found, expected)


def test_multigrid_and_amg_match_on_a_periodic_axis() -> None:
    pytest.importorskip("pyamg")
    mesh = AMRHierarchy(base_shape=(16, 16), periodic=(False, True))
    mesh.add_patch(level=1, box=((0, 16), (0, 32)))
    options = {
        "reaction": 1.0,
        "faces": {"x_lower": Neumann(0.0), "x_upper": Dirichlet(1.0)},
        "coarse_fine": "conservative",
        "rtol": 1.0e-12,
    }
    direct = CellOperator(mesh, backend="lu", **options)
    source = lambda x, y: np.cos(2.0 * np.pi * y) * (1.0 + x)  # noqa: E731
    expected = direct.solve(source)
    for backend in ("multigrid", "amg"):
        found = CellOperator(mesh, backend=backend, **options).solve(source)
        _close(found, expected)


@pytest.mark.parametrize("coarse_fine", ["symmetric", "conservative"])
def test_complex_reaction_falls_back_to_the_lu(coarse_fine: str) -> None:
    mesh = _mesh(12)
    options = {
        "reaction": 1.0 + 2.0j,
        "coarse_fine": coarse_fine,
        "faces": {face: Dirichlet(0.0) for face in FACES},
    }
    direct = CellOperator(mesh, backend="lu", **options)
    iterative = CellOperator(mesh, backend="multigrid", **options)
    assert iterative._chosen_backend.name == "lu"
    assert iterative._factorization is not None
    assert iterative.solver is None
    found = iterative.solve(_source)
    assert np.iscomplexobj(found)
    _close(found, direct.solve(_source))


def test_the_lu_path_is_kept_bit_for_bit(monkeypatch: pytest.MonkeyPatch) -> None:
    mesh = _mesh(4)
    options = {
        "diffusion": lambda x, y: 1.0 + 0.25 * x + 0.125 * y,
        "reaction": 1.0,
        "faces": {face: Dirichlet(0.0) for face in FACES},
        "coarse_fine": "conservative",
    }
    source = lambda x, y: 1.0 + x - 0.5 * y  # noqa: E731
    reference = np.load(Path(__file__).with_name("_cell_lu_reference.npz"))
    calls = []
    real_splu = scipy.sparse.linalg.splu

    def spy(matrix, *args, **kwargs):
        calls.append((args, dict(kwargs)))
        return real_splu(matrix, *args, **kwargs)

    monkeypatch.setattr(scipy.sparse.linalg, "splu", spy)
    direct = CellOperator(mesh, backend="lu", **options)
    assert calls == [((), {"permc_spec": "MMD_AT_PLUS_A"})]
    assert isinstance(direct._factorization, scipy.sparse.linalg.SuperLU)
    assert direct.solver is None
    assert direct.last_solve == "direct"
    # bit-for-bit against the checked-in matrix and factor ordering of the LU
    # path before the iterative backends
    np.testing.assert_array_equal(direct.matrix.toarray(), reference["matrix"])
    factorization = direct._factorization
    np.testing.assert_array_equal(factorization.perm_c, reference["perm_c"])
    np.testing.assert_array_equal(factorization.perm_r, reference["perm_r"])
    assert factorization.nnz == int(reference["lu_nnz"])
    solution = direct.solve(source)
    np.testing.assert_allclose(
        solution, reference["solution"], rtol=1.0e-12, atol=1.0e-12
    )


def test_auto_takes_the_lu_below_the_threshold_and_multigrid_above(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cell_operator, "AUTO_LU_UNKNOWNS", 100)
    small = CellOperator(AMRHierarchy(base_shape=(4, 4)), reaction=1.0)
    assert small._chosen_backend.name == "lu"
    assert small._factorization is not None and small.solver is None
    large = CellOperator(_mesh(12), reaction=1.0)
    assert large._chosen_backend.name == "multigrid"
    assert isinstance(large.solver, CellMultigrid)
    assert large._factorization is None
    assert large.matrix.shape[0] > 100


@pytest.mark.parametrize(
    ("ndim", "limit"),
    [(1, "AUTO_LU_UNKNOWNS"), (2, "AUTO_LU_UNKNOWNS"), (3, "AUTO_LU_UNKNOWNS_3D")],
)
def test_the_limit_of_the_lu_depends_on_the_dimension(
    ndim: int, limit: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh = AMRHierarchy(base_shape=(6,) * ndim)
    for name in ("AUTO_LU_UNKNOWNS", "AUTO_LU_UNKNOWNS_3D"):
        monkeypatch.setattr(cell_operator, name, 0)
    for value, name in ((6**ndim, "lu"), (6**ndim - 1, "multigrid")):
        monkeypatch.setattr(cell_operator, limit, value)
        assert CellOperator(mesh, reaction=1.0)._chosen_backend.name == name


def _matches(operator: CellOperator, source, **options) -> None:
    """The solution of a fresh LU operator, twice."""
    mesh = operator.cells.hierarchy
    expected = CellOperator(mesh, backend="lu", **options).solve(source)
    for _ in range(2):
        found = operator.solve(source)
        scale = np.abs(expected).max()
        np.testing.assert_allclose(found, expected, rtol=0, atol=1e-8 * scale)


def test_auto_takes_the_lu_only_where_the_compiled_solver_does_not_fit() -> None:
    mesh = AMRHierarchy(base_shape=(80, 80))
    source = np.random.default_rng(1).random(80 * 80)
    assert CellOperator(mesh, reaction=1.0)._fast_mode
    options = {"reaction": lambda x, y: 1.0 + x}
    operator = CellOperator(mesh, **options)
    assert operator._chosen_backend.name == "lu" and operator.solver is None
    # factorized by the first host solve: a CuPy source would not need it
    assert operator._factorization is None and operator.solver_setups == 0
    _matches(operator, source, **options)
    assert operator._factorization is not None and operator.solver_setups == 1
    assert operator.last_solve == "direct"
    operator.set_diffusion(2.0)
    assert operator._factorization is None
    _matches(operator, source, diffusion=2.0, **options)
    # what does not solve is refused at once, not by the first solve
    diffusion = np.ones(80 * 80)
    diffusion[:240] = 0.0
    with pytest.raises(ValueError, match="singular"):
        CellOperator(mesh, diffusion=diffusion, reaction=lambda x, y: 0.0 * x)


@pytest.mark.parametrize("imaginary", [0.0, 2.0])
def test_the_lu_solves_once_for_a_real_source(imaginary: float) -> None:
    operator = CellOperator(_mesh(12), reaction=1.0, backend="lu")
    source = np.random.default_rng(1).random(operator.cells.num_cells)
    real = operator.solve(source)
    factorization, calls = operator._factorization, []

    class Counted:
        def solve(self, b: np.ndarray) -> np.ndarray:
            calls.append(b)
            return factorization.solve(b)

    operator._factorization = Counted()
    given = source.astype(complex)
    given.imag = imaginary * source
    found = operator.solve(given)
    assert len(calls) == (1 if imaginary == 0.0 else 2)
    np.testing.assert_array_equal(found.real, real)
    np.testing.assert_allclose(found.imag, imaginary * real, rtol=1e-12)


def test_multigrid_updates_coefficients_reaction_and_conditions() -> None:
    mesh = _mesh(12)
    body = EmbeddedDirichlet(
        lambda p: (p[0] - 0.3) ** 2 + (p[1] - 0.6) ** 2 < 0.01, value=1.0
    )
    faces = {
        "x_lower": Dirichlet(0.0),
        "x_upper": Neumann(0.0),
        "y_lower": Dirichlet(0.0),
        "y_upper": Neumann(0.0),
    }
    options = {"embedded": [body], "coarse_fine": "symmetric", "backend": "multigrid"}
    operator = CellOperator(mesh, diffusion=1.0, reaction=1.0, faces=faces, **options)
    operator.solve(_source)
    operator.set_diffusion(_diffusion)
    operator.set_reaction(2.0)
    found = operator.solve(_source)
    fresh_options = {
        "embedded": [body],
        "diffusion": _diffusion,
        "reaction": 2.0,
        "faces": faces,
        "coarse_fine": "symmetric",
    }
    expected = CellOperator(mesh, backend="lu", **fresh_options).solve(_source)
    _close(found, expected)
    # changing only the prescribed values keeps the matrix and the solver
    solver_before = operator.solver
    operator.set_conditions(faces={"x_lower": Dirichlet(0.25)})
    assert operator.solver is solver_before
    changed_faces = dict(faces) | {"x_lower": Dirichlet(0.25)}
    expected_changed = CellOperator(
        mesh, backend="lu", **{**fresh_options, "faces": changed_faces}
    ).solve(_source)
    _close(operator.solve(_source), expected_changed)


@pytest.mark.parametrize("coarse_fine", ["symmetric", "conservative"])
def test_embedded_bodies_with_iterative_backends(coarse_fine: str) -> None:
    mesh = _mesh(16)
    fixed = EmbeddedDirichlet(
        lambda p: (p[0] - 0.3) ** 2 + (p[1] - 0.6) ** 2 < 0.01, value=1.0
    )
    floating = EmbeddedFloating(
        lambda p: np.abs(p[0] - 0.32) < 0.04
    )  # a slab crossing the x axis
    options = {
        "embedded": [fixed, floating],
        "reaction": 1.0,
        "faces": {
            "x_lower": Dirichlet(0.0),
            "x_upper": Dirichlet(1.0),
            "y_lower": Neumann(0.0),
            "y_upper": Neumann(0.0),
        },
        "coarse_fine": coarse_fine,
    }
    direct = CellOperator(mesh, backend="lu", **options)
    iterative = CellOperator(
        mesh, backend=CellMultigridBackend(rtol=1.0e-10), **options
    )
    expected = direct.solve(0.0)
    found = iterative.solve(0.0)
    _close(found, expected, 1.0e-7)
    assert iterative.floating_values(found).shape == (1,)
    np.testing.assert_allclose(
        iterative.floating_values(found), direct.floating_values(expected), atol=1e-7
    )


def test_a_body_of_cells_with_the_iterative_backend() -> None:
    mesh = _mesh(12)
    operator = CellOperator(
        mesh, faces={f: Dirichlet(0.0) for f in FACES}, factorize=False
    )
    cells = operator.cells
    mask = (cells.centers[:, 0] > 0.7) & (cells.centers[:, 0] < 0.8)
    body = cell_body(cells, mask, 0.5)
    options = {
        "faces": {f: Dirichlet(0.0) for f in FACES},
        "embedded": [body],
        "coarse_fine": "symmetric",
    }
    direct = CellOperator(mesh, backend="lu", **options).solve(_source)
    found = CellOperator(mesh, backend="multigrid", **options).solve(_source)
    _close(found, direct, 1.0e-7)


def test_manufactured_solution_with_sinusoidal_diffusion_is_second_order() -> None:
    def exact(x, y):
        return np.sin(np.pi * x) * np.sin(np.pi * y)

    def diffusion(x, y):
        return 1.0 + 0.5 * np.sin(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y)

    def source(x, y):
        u = exact(x, y)
        ux = np.pi * np.cos(np.pi * x) * np.sin(np.pi * y)
        uy = np.pi * np.sin(np.pi * x) * np.cos(np.pi * y)
        ax = np.pi * np.cos(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y)
        ay = np.pi * np.sin(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y)
        return -ax * ux - ay * uy + 2.0 * np.pi**2 * diffusion(x, y) * u

    errors = []
    for n in (8, 16, 32):
        mesh = _mesh(n)
        options = {
            "diffusion": diffusion,
            "faces": {face: Dirichlet(exact) for face in FACES},
            "coarse_fine": "conservative",
            "backend": "multigrid",
        }
        solver = CellOperator(mesh, **options)
        x, y = solver.cells.centers.T
        difference = solver.solve(source) - exact(x, y)
        errors.append(float(np.sqrt(np.sum(difference**2 * solver.cells.volumes))))
    orders = np.log2(np.array(errors[:-1]) / errors[1:])
    assert orders.min() > 1.9, (errors, orders)
    # the conservative coarse-fine error is the LU path's
    mesh = _mesh(32)
    options = {
        "diffusion": diffusion,
        "faces": {face: Dirichlet(exact) for face in FACES},
        "coarse_fine": "conservative",
    }
    direct = CellOperator(mesh, backend="lu", **options)
    x, y = direct.cells.centers.T
    error_lu = np.abs(direct.solve(source) - exact(x, y)).max()
    error_mg = np.abs(
        CellOperator(mesh, backend="multigrid", **options).solve(source) - exact(x, y)
    ).max()
    assert abs(error_mg - error_lu) < 1.0e-7 * max(error_lu, 1.0)


@pytest.mark.parametrize("backend", ["multigrid", "amg"])
def test_singular_systems_are_refused_like_the_lu(backend: str) -> None:
    if backend == "amg":
        pytest.importorskip("pyamg")
    mesh = AMRHierarchy(base_shape=(8, 8))
    faces = {face: Neumann(0.0) for face in FACES}
    with pytest.raises(ValueError, match="singular"):
        CellOperator(mesh, faces=faces, backend="lu")
    with pytest.raises(ValueError, match="singular"):
        CellOperator(mesh, faces=faces, backend=backend)
    periodic = AMRHierarchy(base_shape=(8, 8), periodic=(True, True))
    with pytest.raises(ValueError, match="singular"):
        CellOperator(periodic, backend=backend)


@pytest.mark.parametrize("backend", ["multigrid", "amg"])
def test_zero_diffusion_parts_match_the_lu(backend: str) -> None:
    if backend == "amg":
        pytest.importorskip("pyamg")
    mesh = _mesh(12)

    # diffusion zero in a whole rectangle, positive elsewhere; reaction keeps it nonsingular
    def diffusion(px, py):
        return np.where((px > 0.35) & (px < 0.65) & (py > 0.35) & (py < 0.65), 0.0, 1.0)

    options = {
        "diffusion": diffusion,
        "reaction": 1.0,
        "faces": {face: Dirichlet(0.0) for face in FACES},
        "coarse_fine": "symmetric",
    }
    direct = CellOperator(mesh, backend="lu", **options).solve(_source)
    found = CellOperator(mesh, backend=backend, **options).solve(_source)
    _close(found, direct, 1.0e-7)
    with pytest.raises(ValueError, match="singular"):
        CellOperator(
            mesh,
            diffusion=0.0,
            faces={f: Dirichlet(0.0) for f in FACES},
            backend=backend,
        )


@pytest.mark.parametrize("backend", ["multigrid", "amg"])
def test_discontinuous_diffusion_matches_the_lu(backend: str) -> None:
    if backend == "amg":
        pytest.importorskip("pyamg")
    mesh = _mesh(16)

    def diffusion(x, y):
        return np.where(x < 0.5, 1.0, 1.0e3)

    options = {
        "diffusion": diffusion,
        "reaction": 1.0,
        "faces": {face: Dirichlet(0.0) for face in FACES},
        "coarse_fine": "conservative",
    }
    direct = CellOperator(mesh, backend="lu", **options).solve(_source)
    found = CellOperator(mesh, backend=backend, **options).solve(_source)
    _close(found, direct, 1.0e-7)


def test_1d_and_cylindrical_cell_operators_take_the_multigrid() -> None:
    line = AMRHierarchy(base_shape=(24,))
    line.add_patch(level=1, box=((12, 36),))
    options = {
        "diffusion": lambda x: 1.0 + 0.5 * np.sin(2.0 * np.pi * x),
        "reaction": 1.0,
        "faces": {"x_lower": Dirichlet(0.0), "x_upper": Dirichlet(1.0)},
        "coarse_fine": "conservative",
        "rtol": 1.0e-12,
    }
    source = lambda x: np.sin(np.pi * x)  # noqa: E731
    direct = CellOperator(line, backend="lu", **options).solve(source)
    found = CellOperator(line, backend="multigrid", **options).solve(source)
    _close(found, direct)

    ring = AMRHierarchy(
        base_shape=(16, 16),
        bounds=((0.0, 1.0), (0.0, 1.0)),
        geometry="cylindrical",
    )
    ring.add_patch(level=1, box=((8, 24), (8, 24)))
    options = {
        "reaction": 1.0,
        "faces": {
            "x_upper": Dirichlet(0.0),
            "y_lower": Neumann(0.0),
            "y_upper": Neumann(0.0),
        },
        "coarse_fine": "conservative",
        "rtol": 1.0e-12,
    }
    source = lambda r, z: r * (1.0 - r)  # noqa: E731
    direct = CellOperator(ring, backend="lu", **options).solve(source)
    found = CellOperator(ring, backend="multigrid", **options).solve(source)
    _close(found, direct)

    azimuthal = {
        "component": "azimuthal",
        "faces": {
            "x_upper": Dirichlet(1.0),
            "y_lower": Neumann(0.0),
            "y_upper": Neumann(0.0),
        },
        "rtol": 1.0e-12,
    }
    direct = CellOperator(ring, backend="lu", **azimuthal).solve(0.0)
    found = CellOperator(ring, backend="multigrid", **azimuthal).solve(0.0)
    _close(found, direct)


def test_a_mapped_hierarchy_takes_the_lu_below_the_limit_and_multigrid_above(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mesh = AMRHierarchy(
        (4, 8),
        ((1.0, 2.0), (0.0, 2.0 * np.pi)),
        periodic=(False, True),
        map="annulus",
    )
    options = {
        "reaction": 1.0,
        "faces": {"x_lower": Dirichlet(0.0), "x_upper": Dirichlet(1.0)},
    }
    automatic = CellOperator(mesh, **options)
    assert automatic._chosen_backend.name == "lu"
    assert automatic._factorization is not None
    expected = automatic.solve(_source)
    iterative = CellOperator(mesh, backend="multigrid", **options)
    assert iterative._chosen_backend.name == "multigrid"
    assert isinstance(iterative.solver, CellMultigrid)
    _close(iterative.solve(_source), expected)
    with pytest.raises(ValueError, match="mapped"):
        CellOperator(mesh, backend="amg", **options)
    monkeypatch.setattr(cell_operator, "AUTO_LU_UNKNOWNS", 0)
    chosen = CellOperator(mesh, **options)
    assert chosen._chosen_backend.name == "multigrid"
    assert isinstance(chosen.solver, CellMultigrid)
    _close(chosen.solve(_source), expected)


def test_no_convergence_raises_instead_of_falling_back() -> None:
    mesh = _mesh(16)
    backend = CellMultigridBackend(rtol=1.0e-14, max_iterations=1)
    operator = CellOperator(
        mesh,
        reaction=1.0,
        coarse_fine="symmetric",
        backend=backend,
    )
    with pytest.raises(RuntimeError, match="did not converge") as caught:
        operator.solve(_source)
    assert "relative residual" in str(caught.value)
    assert operator._factorization is None
    assert operator.solver is not None
    assert operator.iterations == operator.solver.iterations > 0
    assert operator.last_solve == "iterative"
    assert operator.solver.last_residual > backend.rtol


def test_zero_unknowns_and_one_cell_return_before_the_backend() -> None:
    body = EmbeddedDirichlet(lambda p: np.ones(p.shape[1], dtype=bool), value=2.0)
    filled = CellOperator(
        AMRHierarchy(base_shape=(4, 4)),
        embedded=[body],
        reaction=1.0,
        backend="multigrid",
    )
    assert filled._num_unknowns == 0
    assert filled.solver is None
    np.testing.assert_array_equal(filled.solve(0.0), 2.0)

    faces = {face: Dirichlet(0.0) for face in FACES}
    one = CellOperator(
        AMRHierarchy(base_shape=(1, 1)),
        faces=faces,
        reaction=1.0,
        backend="multigrid",
    )
    np.testing.assert_allclose(one.solve(1.0), [1.0 / 9.0])
    assert one.iterations == 1


MPIRUN = shutil.which("mpirun")
JOB = Path(__file__).with_name("_mpi_cell_backend_job.py")


@pytest.mark.skipif(
    MPIRUN is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)
@pytest.mark.parametrize("ranks", [2, 3])
def test_first_rank_solves_for_the_others(ranks: int) -> None:
    env = os.environ.copy()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    result = subprocess.run(
        [MPIRUN, "-n", str(ranks), "--oversubscribe", sys.executable, str(JOB)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
    )
    assert "MPI_JOB_OK" in result.stdout, result.stdout[-2000:] + result.stderr[-2000:]


class _TwoRanks:
    """Rank 0 of two in one process: what it sends is kept for `_SecondRank`."""

    def __init__(self) -> None:
        self.sent: list = []

    def Get_size(self) -> int:
        return 2

    def Get_rank(self) -> int:
        return 0

    def bcast(self, value, root=0):
        self.sent.append(value)
        return value

    def Bcast(self, values, root=0) -> None:
        self.sent.append(values.copy())


class _SecondRank(_TwoRanks):
    def Get_rank(self) -> int:
        return 1

    def bcast(self, value, root=0):
        assert value is None
        return self.sent.pop(0)

    def Bcast(self, values, root=0) -> None:
        values[...] = self.sent.pop(0)


def _on_two_ranks(comm) -> CellOperator:
    mesh = AMRHierarchy(base_shape=(48, 48))
    for level in (1, 2):
        low = 24 * (2**level - 1)
        mesh.add_patch(level=level, box=((low, low + 48),) * 2)
    mesh.comm = comm
    with pytest.MonkeyPatch.context() as patch:
        # the stand-ins have no node to split; the MPI job asks real ranks
        patch.setattr(cell_operator, "threads_per_rank", lambda comm: 2)
        return CellOperator(mesh, reaction=1.0, backend="multigrid")


@pytest.mark.parametrize("source", [1.0, 1.0 + 2.0j])
def test_the_second_rank_takes_the_solution_of_the_first(source) -> None:
    first, second = _TwoRanks(), _SecondRank()
    operator, other = _on_two_ranks(first), _on_two_ranks(second)
    alone = _on_two_ranks(None)
    found = operator.solve(source)
    np.testing.assert_array_equal(found, alone.solve(source))
    second.sent = first.sent
    np.testing.assert_array_equal(other.solve(source), found)
    assert other.iterations == operator.iterations == alone.iterations > 0
    assert other.solver.last_residual == alone.solver.last_residual


def test_the_second_rank_raises_the_error_of_the_first() -> None:
    first, second = _TwoRanks(), _SecondRank()
    operator, other = _on_two_ranks(first), _on_two_ranks(second)
    with pytest.raises(ValueError, match="got"):
        operator.solve(integrated=np.ones(3))
    second.sent = first.sent
    with pytest.raises(ValueError, match="rank 0: .*got"):
        other.solve(integrated=np.ones(3))


def test_several_ranks_solve_a_device_source_on_the_host() -> None:
    # the operator beside the compiled one has the multigrid that refuses several ranks
    assert _on_two_ranks(_TwoRanks())._device_operator() is None
    assert _on_two_ranks(None)._device_operator() is not None


def test_the_compiled_solver_keeps_to_its_threads() -> None:
    """Its own team during the setup, the solve and the product, and OpenMP's own after them."""
    from threadpoolctl import threadpool_info

    from patchwork.solvers import cell_fast

    def teams() -> list[int]:
        return [
            p["num_threads"] for p in threadpool_info() if p["user_api"] == "openmp"
        ]

    cell_fast.solve_kernel.selected()
    before = teams()
    if not before:
        pytest.skip("the kernels run without OpenMP")
    seen: list[list[int]] = []

    class Watched(cell_fast.CompiledCellSolver):
        def _build(self, diffusion):
            seen.append(teams())
            super()._build(diffusion)

        def _solve_prepared(self):
            seen.append(teams())
            return super()._solve_prepared()

        def _apply_outer(self, x, out):
            seen.append(teams())
            super()._apply_outer(x, out)

    plain = _on_two_ranks(None)
    cells = plain.cells
    solver = Watched(
        cells.hierarchy, cells, plain.diffusion, 1.0, plain._faces,
        "conservative", "harmonic", num_threads=3,
    )  # fmt: skip
    solver.update(diffusion=plain.diffusion)
    found = solver.solve_leaf(cells.volumes)
    solver.apply_leaf(found)
    assert len(seen) == 4
    assert all(team == [3] * len(before) for team in seen)
    assert teams() == before
    np.testing.assert_allclose(found, plain.solve(1.0), rtol=1e-10)
    assert plain.solver.num_threads is None
    assert _on_two_ranks(_TwoRanks()).solver.num_threads == 2


@pytest.mark.parametrize("change", [False, True])
def test_a_reaction_lost_in_single_precision_is_solved(change) -> None:
    """No flux and a tiny reaction: the float32 matrix of the coarsest level is singular."""
    mesh = AMRHierarchy(base_shape=(96, 96))
    faces = {face: Neumann(0.0) for face in FACES}
    source = np.random.default_rng(1).random(96 * 96)
    operator = CellOperator(mesh, faces=faces, reaction=1.0 if change else 1e-6)
    assert type(operator.solver) is not CellMultigrid
    if change:
        operator.set_reaction(1e-6)
    exact = CellOperator(mesh, faces=faces, reaction=1e-6, backend="lu").solve(source)
    np.testing.assert_allclose(operator.solve(source), exact, rtol=1e-5)


@pytest.mark.parametrize(("n", "reaction"), [(100, -1000.0), (148, -5000.0)])
def test_auto_solves_a_strongly_indefinite_operator_with_the_lu(n, reaction) -> None:
    mesh = AMRHierarchy(base_shape=(n, n))
    source = np.random.default_rng(1).random(n * n)
    operator = CellOperator(mesh, reaction=reaction)
    assert operator._fast_mode
    operator.solve(source)
    assert operator.last_solve == "direct"  # the solve that changes over, too
    _matches(operator, source, reaction=reaction)
    assert operator._chosen_backend.name == "lu"
    assert operator.last_solve == "direct" and operator.solver is None
    given = CellOperator(mesh, reaction=reaction, backend="multigrid")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="broke down"):
            given.solve(source)
    assert given._factorization is None and type(given.solver) is CellMultigrid


#: No flux on one side: the reaction -4 n^2 cancels the diagonal but is no eigenvalue.
OPEN = {"y_upper": Neumann(0.0)}


def _solves_its_matrix(operator: CellOperator, source: np.ndarray) -> np.ndarray:
    """The solution, after a check with the assembled matrix and another ordering."""
    found = operator.solve(source)
    other = CellOperator(
        operator.cells.hierarchy,
        diffusion=operator.diffusion,
        reaction=operator.reaction,
        faces=operator._faces,
        coarse_fine=operator.coarse_fine,
        backend="lu",
        factorize=False,
    )
    load = source * operator.cells.volumes + np.real(other.constant)
    residual = other.matrix @ found - load
    assert np.linalg.norm(residual) < 1e-9 * np.linalg.norm(load)
    expected = scipy.sparse.linalg.spsolve(other.matrix, load, permc_spec="NATURAL")
    np.testing.assert_allclose(
        found, expected, rtol=0, atol=1e-8 * np.abs(expected).max()
    )
    return found


@pytest.mark.parametrize("n", [100, 148])
@pytest.mark.parametrize("share", [0.975, 1.0 - 1e-7, 1.0, 1.0 + 1e-7])
def test_auto_solves_where_the_reaction_cancels_the_diagonal(n, share) -> None:
    mesh = AMRHierarchy(base_shape=(n, n))
    source = np.random.default_rng(1).random(n * n)
    reaction = -4.0 * n**2 * share
    operator = CellOperator(mesh, reaction=reaction, faces=OPEN)
    _solves_its_matrix(operator, source)
    assert operator._chosen_backend.name == "lu" and operator.last_solve == "direct"
    # few entries: with the ordering for a definite operator there are 30 million at 100
    assert operator._factorization.nnz < 3e6


@pytest.mark.parametrize("coarse_fine", ["symmetric", "conservative"])
def test_auto_solves_a_cancelled_diagonal_on_a_refined_mesh(coarse_fine) -> None:
    """Of the patch, where the reaction is 16 n^2, and of the base."""
    mesh = _mesh(80)
    source = np.random.default_rng(1).random(CompositeCells(mesh).num_cells)
    for reaction in (-4.0 * 80**2, -16.0 * 80**2):
        operator = CellOperator(
            mesh, reaction=reaction, faces=OPEN, coarse_fine=coarse_fine
        )
        assert not operator._fast_mode
        _solves_its_matrix(operator, source)


@pytest.mark.parametrize("change", ["reaction", "diffusion", "conditions", "closed"])
def test_a_change_that_cancels_the_diagonal_gives_a_fresh_operator(change) -> None:
    mesh = AMRHierarchy(base_shape=(100, 100))
    source = np.random.default_rng(1).random(100 * 100)
    given = {"reaction": -40000.0, "diffusion": 1.0, "faces": OPEN}
    fresh = CellOperator(mesh, **given).solve(source)
    if change == "diffusion":
        operator = CellOperator(mesh, **given | {"diffusion": 1.5})
        operator.solve(source)
        operator.set_diffusion(1.0)
    elif change == "conditions":
        # the three couplings of a cell at a side without flux
        given["reaction"] = -30000.0
        fresh = CellOperator(mesh, **given).solve(source)
        operator = CellOperator(mesh, **given | {"faces": {}})
        assert operator._fast_mode
        operator.set_conditions(OPEN)
    else:
        operator = CellOperator(mesh, **given | {"reaction": 1.0})
        assert operator._fast_mode
        if change == "closed":
            operator.close()
        operator.set_reaction(-40000.0)
    assert not operator._fast_mode
    np.testing.assert_allclose(operator.solve(source), fresh, rtol=1e-10, atol=1e-14)
    operator.set_reaction(1.0)
    options = given | {"reaction": 1.0}
    _matches(operator, source, **options)


@pytest.mark.parametrize("backend", ["auto", "lu"])
@pytest.mark.parametrize(
    ("n", "share"), [(20, 1.0), (100, 1.0), (100, 1.5), (100, 2.0)]
)
def test_a_reaction_that_is_minus_an_eigenvalue_is_refused(backend, n, share) -> None:
    """Between given potentials 4 n^2, 6 n^2 and 8 n^2 are eigenvalues of the diffusion."""
    mesh = AMRHierarchy(base_shape=(n, n))
    source = np.random.default_rng(1).random(n * n)
    reaction = -4.0 * n**2 * share
    with pytest.raises(ValueError, match="singular: the negative reaction"):
        CellOperator(mesh, reaction=reaction, backend=backend).solve(source)
    operator = CellOperator(mesh, reaction=1.0, backend=backend)
    expected = operator.solve(source)
    with pytest.raises(ValueError, match="singular: the negative reaction"):
        operator.set_reaction(reaction)
        operator.solve(source)
    if share == 1.0:  # found by the change, which is taken back
        np.testing.assert_allclose(operator.solve(source), expected, rtol=1e-8)


def test_a_zero_pivot_is_refused_with_the_same_reason() -> None:
    """On 2 x 2 cells the elimination is exact, and SuperLU itself finds the zero."""
    options = {"reaction": -24.0, "backend": "lu"}
    mesh = AMRHierarchy(base_shape=(2, 2))
    matrix = CellOperator(mesh, factorize=False, **options).matrix
    with pytest.raises(RuntimeError, match="exactly singular"):
        scipy.sparse.linalg.splu(matrix, permc_spec="COLAMD")
    with pytest.raises(ValueError, match="singular: the negative reaction"):
        CellOperator(mesh, **options)


def test_a_large_jump_with_a_negative_reaction_is_not_singular() -> None:
    mesh = AMRHierarchy(base_shape=(24, 24))
    source = np.random.default_rng(1).random(24 * 24)
    x = CompositeCells(mesh).centers[:, 0]
    diffusion = np.where(x < 0.5, 1.0, 1e14)
    operator = CellOperator(mesh, diffusion=diffusion, reaction=-1.0, backend="lu")
    residual = operator.matrix @ operator.solve(source) - source / 24**2
    assert np.abs(residual).max() < 1e-10 * np.abs(source).max()


@pytest.mark.parametrize("compiled", [False, True])
def test_the_multigrid_refuses_a_cancelled_diagonal(compiled) -> None:
    n = 100 if compiled else 20
    mesh = AMRHierarchy(base_shape=(n, n))
    with pytest.raises(ValueError, match="cancels that of"):
        CellOperator(mesh, reaction=-4.0 * n**2, faces=OPEN, backend="multigrid")
    operator = CellOperator(mesh, reaction=1.0, faces=OPEN, backend="multigrid")
    expected = operator.solve(1.0)
    with pytest.raises(ValueError, match="cancels that of"):
        operator.set_reaction(-4.0 * n**2)
    np.testing.assert_allclose(operator.solve(1.0), expected, rtol=1e-8)
    # next to it the solve fails, and gives no wrong solution
    operator.set_reaction(-4.0 * n**2 * (1.0 + 1e-7))
    with np.errstate(all="ignore"), pytest.raises(RuntimeError, match="multigrid"):
        operator.solve(np.random.default_rng(1).random(n * n))


def test_the_multigrid_refuses_a_diagonal_that_is_all_rounding() -> None:
    """Without sides every diagonal is cancelled, here to 1e-16 of the couplings."""
    n = 43
    mesh = AMRHierarchy(base_shape=(n, n), periodic=(True, True))
    operator = CellOperator(mesh, reaction=-4.0 * n**2, backend="lu")
    assert np.abs(operator.matrix.diagonal()).min() > 0.0
    with pytest.raises(ValueError, match=f"cancels that of {n * n} unknowns"):
        CellOperator(mesh, reaction=-4.0 * n**2, backend="multigrid")
    _solves_its_matrix(operator, np.random.default_rng(1).random(n * n))


@pytest.mark.parametrize("share", [1.0, 1.0 + 1e-7])
def test_auto_leaves_the_general_multigrid_at_a_cancelled_diagonal(
    share, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cell_operator, "AUTO_LU_UNKNOWNS", 100)
    mesh = AMRHierarchy(base_shape=(40, 40))
    source = np.random.default_rng(1).random(40 * 40)
    operator = CellOperator(mesh, reaction=-6400.0 * share, faces=OPEN)
    assert (type(operator.solver) is CellMultigrid) == (share != 1.0)
    _solves_its_matrix(operator, source)
    assert operator.last_solve == "direct"
    broken = source.copy()
    broken[3] = np.nan
    assert np.isnan(operator.solve(broken)).any()


@pytest.mark.parametrize("reaction", [-5.0, -60.0, -200.0])
def test_auto_keeps_the_compiled_solver_on_mildly_indefinite_operators(
    reaction,
) -> None:
    mesh = AMRHierarchy(base_shape=(100, 100))
    source = np.random.default_rng(1).random(100 * 100)
    operator = CellOperator(mesh, reaction=reaction)
    _matches(operator, source, reaction=reaction)
    given = CellOperator(mesh, reaction=reaction, backend="multigrid")
    np.testing.assert_array_equal(operator.solve(source), given.solve(source))
    assert operator._fast_mode and given._fast_mode
    assert operator.iterations == given.iterations > 0


@pytest.mark.parametrize("coarse_fine", ["symmetric", "conservative"])
@pytest.mark.parametrize("bodies", [False, True])
def test_auto_stays_with_the_lu_after_the_general_multigrid_failed(
    coarse_fine: str, bodies: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With CG and GMRES, a complex source, and every change of the operator after it."""
    monkeypatch.setattr(cell_operator, "AUTO_LU_UNKNOWNS", 100)
    embedded = ()
    if bodies:
        disc = lambda p: ((p - 0.3) ** 2).sum(axis=0) < 0.1**2  # noqa: E731
        embedded = (EmbeddedFloating(disc, 0.4),)
    options = {
        "reaction": lambda x, y: 1.0 + x,
        "diffusion": _diffusion,
        "coarse_fine": coarse_fine,
        "embedded": embedded,
    }
    operator = CellOperator(_mesh(16), **options)
    assert type(operator.solver) is CellMultigrid
    operator.solver.max_iterations = 1
    _matches(operator, lambda x, y: x + 2.0j * y, **options)
    assert operator.last_solve == "direct" and operator.solver is None

    options["reaction"] = 3.0
    operator.set_reaction(3.0)
    _matches(operator, _source, **options)
    options["diffusion"] = 2.0
    operator.set_diffusion(2.0)
    _matches(operator, _source, **options)
    options["faces"] = {"x_lower": Dirichlet(0.5), "y_upper": Neumann(0.2)}
    operator.set_conditions(options["faces"])
    _matches(operator, _source, **options)
    operator.close()
    _matches(operator, _source, **options)
    copied = operator.rebuild(operator.cells.hierarchy)
    _matches(copied, _source, **options)
    assert copied._chosen_backend.name == operator._chosen_backend.name == "lu"
    # another mesh is a new operator, which tries the multigrid again
    assert type(operator.rebuild(_mesh(20)).solver) is CellMultigrid


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("wrong", [np.nan, np.inf])
def test_a_source_that_is_not_finite_keeps_the_solver(
    compiled, wrong, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cell_operator, "AUTO_LU_UNKNOWNS", 100)
    mesh = AMRHierarchy(base_shape=(96, 96))
    operator = CellOperator(mesh, reaction=1.0 if compiled else lambda x, y: 1.0 + x)
    kind = type(operator.solver)
    assert (kind is not CellMultigrid) == compiled
    source = np.random.default_rng(1).random(96 * 96)
    expected = operator.solve(source)
    broken = source.copy()
    broken[7] = wrong
    with np.errstate(invalid="ignore"), pytest.raises(RuntimeError, match="multigrid"):
        operator.solve(broken)
    assert type(operator.solver) is kind
    np.testing.assert_array_equal(operator.solve(source), expected)


def _disc(x, y):
    """A jump of 100 in the coefficient: 25 to 30 iterations of the compiled solver."""
    return np.where((x - 0.31) ** 2 + (y - 0.37) ** 2 < 0.15**2, 100.0, 1.0)


def _solves_until_the_lu(operator: CellOperator, source: np.ndarray) -> int:
    """The solves of the compiled solver before ``operator`` takes the LU."""
    for count in range(60):
        operator.solve(source)
        if operator.last_solve == "direct":
            return count
    raise AssertionError("never the LU")


@pytest.fixture
def slow(monkeypatch: pytest.MonkeyPatch) -> tuple[CellOperator, np.ndarray]:
    """An operator that is slow for the multigrid, and a source."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    operator = CellOperator(AMRHierarchy(base_shape=(96, 96)), diffusion=_disc)
    assert operator._fast_mode
    return operator, np.random.default_rng(1).random(96 * 96)


def test_auto_takes_the_lu_once_the_solves_have_paid_for_it(slow) -> None:
    operator, source = slow
    first = operator.solve(source)
    iterations = operator.iterations
    gain = iterations / cell_operator.AUTO_LU_SOLVE - 1.0
    assert iterations > cell_operator.AUTO_FAST_ITERATIONS
    expected = int(np.ceil(cell_operator.AUTO_LU_SETUP / gain))
    assert 1 + _solves_until_the_lu(operator, source) == expected
    lu = CellOperator(operator.cells.hierarchy, diffusion=_disc, backend="lu")
    np.testing.assert_array_equal(operator.solve(source), lu.solve(source))
    np.testing.assert_allclose(first, lu.solve(source), rtol=1e-7)


def test_the_count_of_the_lu_knows_the_threads(monkeypatch) -> None:
    operator = CellOperator(AMRHierarchy(base_shape=(96, 96)), diffusion=_disc)
    operator.iterations = 24
    gains = []
    for threads, most in (("1", 65000), ("4", 65000), ("4", 9000), ("1", 9000)):
        monkeypatch.setenv("OMP_NUM_THREADS", threads)
        monkeypatch.setattr(cell_operator, "AUTO_THREADED_CELLS", most)
        operator._count_solve()
        gains.append(operator._lu_gain)
    assert gains == [3.0, 3.0, 0.5, 3.0]
    operator.iterations = cell_operator.AUTO_FAST_ITERATIONS
    operator._count_solve()
    assert operator._lu_gain == 0.0 and operator._lu_saving == 9.5


@pytest.mark.parametrize("backend", ["auto", "multigrid"])
def test_auto_keeps_the_multigrid_where_the_lu_never_pays(backend, slow) -> None:
    jump, source = slow
    if (
        backend == "auto"
    ):  # a smooth coefficient, then a new one before every fourth solve
        smooth = CellOperator(jump.cells.hierarchy, diffusion=_diffusion)
        for _ in range(60):
            smooth.solve(source)
        assert smooth._fast_mode and smooth._lu_saving == 0.0
    else:
        jump = CellOperator(jump.cells.hierarchy, diffusion=_disc, backend=backend)
    for step in range(60):
        if backend == "auto" and step % 4 == 0:
            jump.set_diffusion(jump.diffusion * 1.01)
        jump.solve(source)
        assert jump._fast_mode and jump.last_solve == "iterative"


@pytest.mark.parametrize("change", ["diffusion", "reaction", "conditions"])
@pytest.mark.parametrize("paid", [False, True])
def test_a_new_coefficient_leaves_an_lu_that_did_not_pay(change, paid, slow) -> None:
    operator, source = slow

    def renew() -> dict:
        given = {"diffusion": _disc, "reaction": 0.0, "faces": {}}
        if change == "diffusion":
            given["diffusion"] = 2.0 * operator.diffusion
            operator.set_diffusion(given["diffusion"])
        elif change == "reaction":
            given["reaction"] = float(np.max(operator.reaction)) + 1.0
            operator.set_reaction(given["reaction"])
        else:
            kind = operator._faces["x_lower"]
            new = Neumann(0.5) if isinstance(kind, Dirichlet) else Dirichlet(0.0)
            given["faces"] = {"x_lower": new}
            operator.set_conditions(given["faces"])
        return given

    _solves_until_the_lu(operator, source)
    general = set(operator.__dict__)
    renew()  # as many solves as the LU needs: it stays
    assert not operator._fast_mode
    for _ in range(40 if paid else 3):
        operator.solve(source)
        assert operator.last_solve == "direct"
    setups = operator.solver_setups
    given = renew()
    assert operator._fast_mode == (not paid)
    lu = CellOperator(operator.cells.hierarchy, backend="lu", **given)
    np.testing.assert_allclose(operator.solve(source), lu.solve(source), rtol=1e-7)
    if not paid:
        fresh = CellOperator(operator.cells.hierarchy, **given)
        np.testing.assert_array_equal(operator.solve(source), fresh.solve(source))
        assert operator.solver_setups == setups + 1
        assert "matrix" in general and not hasattr(operator, "matrix")
        assert set(operator.__dict__) == set(fresh.__dict__)
        assert _solves_until_the_lu(operator, source) > 3  # and counts again


def test_two_changes_without_a_solve_are_one_new_coefficient(slow) -> None:
    operator, source = slow
    _solves_until_the_lu(operator, source)
    for _ in range(2):
        operator.set_diffusion(1.1 * operator.diffusion)
        operator.set_reaction(1.0)
        assert not operator._fast_mode


@pytest.mark.parametrize("error", [ValueError, RuntimeError, MemoryError])
def test_an_lu_that_refuses_leaves_the_multigrid(error, slow, monkeypatch) -> None:
    operator, source = slow
    expected = operator.solve(source)

    def refuse(self) -> None:
        raise error("the operator is singular")

    monkeypatch.setattr(CellOperator, "_factorize_matrix", refuse)
    for _ in range(40):
        np.testing.assert_array_equal(operator.solve(source), expected)
    assert operator._fast_mode and operator._lu_only is None
    monkeypatch.undo()
    operator.set_reaction(1.0)
    assert 3 < _solves_until_the_lu(operator, source) < 40


def test_the_lu_of_the_count_keeps_to_its_size_and_survives(slow, monkeypatch) -> None:
    operator, source = slow
    monkeypatch.setattr(cell_operator, "AUTO_LU_UNKNOWNS", 9000)
    for _ in range(40):
        operator.solve(source)
    assert operator._fast_mode
    monkeypatch.setattr(cell_operator, "AUTO_LU_UNKNOWNS", 10000)
    expected = operator.solve(source)
    assert operator.last_solve == "direct"
    with pytest.raises(ValueError, match="singular"):
        operator.set_conditions({face: Neumann(0.0) for face in FACES})
    np.testing.assert_array_equal(operator.solve(source), expected)
    operator.close()
    np.testing.assert_array_equal(operator.solve(source), expected)
    rebuilt = operator.rebuild(AMRHierarchy(base_shape=(96, 96)))
    np.testing.assert_array_equal(rebuilt.solve(source), expected)
    operator.set_reaction(lambda x, y: 1.0 + x)  # nothing for the compiled solver
    assert not operator._fast_mode
    options = {"diffusion": _disc, "reaction": lambda x, y: 1.0 + x}
    _matches(operator, source, **options)


def test_the_default_coarsest_level_in_3d_is_small() -> None:
    """The base level is coarsened too: its LU would take most of a 3D solve."""
    mesh = AMRHierarchy(base_shape=(12, 12, 12))
    mesh.add_patch(level=1, box=((6, 18),) * 3)
    source = np.random.default_rng(3).normal(size=CompositeCells(mesh).num_cells)
    direct = CellOperator(mesh, reaction=1.0, backend="lu")
    iterative = CellOperator(mesh, reaction=1.0, backend="multigrid", rtol=1.0e-12)
    _close(iterative.solve(source), direct.solve(source))
    solver = iterative.solver
    assert isinstance(solver, CellMultigrid)
    assert solver.iterations < 25
    sizes = [np.shape(level.matrix)[0] for level in solver.vcycle.levels]
    assert sizes == [12**3 + 12**3 - 6**3, 12**3]
    assert np.shape(solver.vcycle._coarsest_operator)[0] == 6**3
