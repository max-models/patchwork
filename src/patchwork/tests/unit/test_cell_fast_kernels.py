"""The compiled structured-cell kernels and the compiled cell solver."""

from __future__ import annotations

import importlib

import cunumpy as xp
import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    CellOperator,
    CompositeCells,
    Dirichlet,
    EmbeddedDirichlet,
    Neumann,
)
from patchwork.kernels.cell_hierarchy_coeff import kernel as hierarchy_kernel
from patchwork.kernels.cell_level_apply import kernel as apply_kernel
from patchwork.kernels.cell_level_setup import kernel as setup_kernel
from patchwork.kernels.cell_transfer import kernel as transfer_kernel
from patchwork.kernels.cell_vector import kernel as vector_kernel
from patchwork.solvers import cell_fast, cell_operator
from patchwork.solvers.cell_fast import NotConvergedError
from patchwork.solvers.cell_operator import CellMultigridBackend


def _numpy(name: str):
    return importlib.import_module(f"patchwork.kernels.{name}.{name}_numpy")


def _mesh(n: int) -> AMRHierarchy:
    mesh = AMRHierarchy(base_shape=(n, n))
    mesh.add_patch(level=1, box=((n // 2, 3 * n // 2),) * 2)
    mesh.add_patch(level=2, box=((3 * n // 2, 5 * n // 2),) * 2)
    return mesh


def _compact_cf(coeff: np.ndarray, n: int, p: int) -> np.ndarray:
    view = coeff[: p * n * n].reshape((p, n, n))
    lo, hi = n // 4, 3 * n // 4
    t = np.arange(n)
    m = t // 2
    cj, ci = lo + m, lo + m
    out = np.empty((p - 1, n, 4, 2), dtype=coeff.dtype)
    for layer in range(p - 1):
        fine, coarse = view[layer + 1], view[layer]
        out[layer, :, 0, 0] = fine[0, :]
        out[layer, :, 0, 1] = coarse[lo - 1, cj]
        out[layer, :, 1, 0] = fine[n - 1, :]
        out[layer, :, 1, 1] = coarse[hi, cj]
        out[layer, :, 2, 0] = fine[:, 0]
        out[layer, :, 2, 1] = coarse[ci, lo - 1]
        out[layer, :, 3, 0] = fine[:, n - 1]
        out[layer, :, 3, 1] = coarse[ci, hi]
    return np.ascontiguousarray(out).ravel()


@pytest.mark.parametrize("arithmetic", [0, 1])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_compiled_cell_kernels_match_the_numpy_versions(
    dtype: type, arithmetic: int
) -> None:
    rng = np.random.default_rng(3)
    n, p = 12, 3
    nc = n * n
    dense = p * nc
    coeff = (rng.random(dense) + 0.1).astype(dtype)

    for mode in range(6):
        if mode in (0, 4):
            first = rng.random((p - 1) * nc).astype(dtype)
            second = np.zeros(p * nc, dtype=dtype)
        elif mode == 1:
            first = rng.random(p * nc).astype(dtype)
            second = np.zeros((p - 1) * nc, dtype=dtype)
        elif mode in (2, 5):
            first = rng.random((n // 2) ** 2).astype(dtype)
            second = np.zeros(nc, dtype=dtype)
        else:
            first = rng.random(nc).astype(dtype)
            second = np.zeros((n // 2) ** 2, dtype=dtype)
        compiled_a, compiled_b = first.copy(), second.copy()
        numpy_a, numpy_b = first.copy(), second.copy()
        with xp.kernels.use_host_kernel_implementation("cpp"):
            transfer_kernel(compiled_a, compiled_b, n, p, mode, 15)
        with xp.kernels.use_host_kernel_implementation("numpy"):
            _numpy("cell_transfer").cell_transfer(numpy_a, numpy_b, n, p, mode, 15)
        np.testing.assert_allclose(compiled_b, numpy_b, rtol=1e-5, atol=1e-6)

    for symmetric in (0, 1):
        sx = np.zeros(dense, dtype=dtype)
        sy = np.zeros(dense, dtype=dtype)
        diag = np.zeros(dense, dtype=dtype)
        inv = np.zeros(dense, dtype=dtype)
        sx2, sy2, diag2, inv2 = sx.copy(), sy.copy(), diag.copy(), inv.copy()
        with xp.kernels.use_host_kernel_implementation("cpp"):
            setup_kernel(
                coeff,
                sx,
                sy,
                diag,
                inv,
                n,
                p,
                1.0 / nc,
                1.0,
                arithmetic,
                symmetric,
                15,
                1,
            )
        with xp.kernels.use_host_kernel_implementation("numpy"):
            _numpy("cell_level_setup").cell_level_setup(
                coeff,
                sx2,
                sy2,
                diag2,
                inv2,
                n,
                p,
                1.0 / nc,
                1.0,
                arithmetic,
                symmetric,
                15,
                1,
            )
        for got, expected in ((sx, sx2), (sy, sy2), (diag, diag2), (inv, inv2)):
            np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)
        cf = _compact_cf(coeff, n, p)
        x = rng.random(dense).astype(dtype)
        b = rng.random(dense).astype(dtype)
        for mode in range(4):
            out = np.zeros(dense, dtype=dtype)
            expected = np.zeros(dense, dtype=dtype)
            with xp.kernels.use_host_kernel_implementation("cpp"):
                apply_kernel(
                    cf,
                    sx,
                    sy,
                    diag,
                    inv,
                    x,
                    b,
                    out,
                    n,
                    p,
                    arithmetic,
                    symmetric,
                    mode,
                    0.8,
                )
            with xp.kernels.use_host_kernel_implementation("numpy"):
                _numpy("cell_level_apply").cell_level_apply(
                    cf,
                    sx2,
                    sy2,
                    diag2,
                    inv2,
                    x,
                    b,
                    expected,
                    n,
                    p,
                    arithmetic,
                    symmetric,
                    mode,
                    0.8,
                )
            np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)

    # vector kernel
    a = rng.random(dense).astype(dtype)
    b = rng.random(dense).astype(dtype)
    c = rng.random(dense).astype(dtype)
    for mode in (0, 1):
        out = np.zeros_like(a)
        expected = np.zeros_like(a)
        with xp.kernels.use_host_kernel_implementation("cpp"):
            vector_kernel(a, b, c, out, 0.75, -0.25, 0.0, dense, mode)
        with xp.kernels.use_host_kernel_implementation("numpy"):
            _numpy("cell_vector").cell_vector(
                a, b, c, expected, 0.75, -0.25, 0.0, dense, mode
            )
        np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)

    # hierarchy coefficient fill (float32 and float64)
    counts = [nc - (n // 2) ** 2, nc - (n // 2) ** 2, nc]
    offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    diffusion = rng.random(int(offsets[-1])).astype(dtype)
    filled = np.zeros(dense, dtype=dtype)
    expected = np.zeros(dense, dtype=dtype)
    with xp.kernels.use_host_kernel_implementation("cpp"):
        hierarchy_kernel(diffusion, filled, n, p, offsets)
    with xp.kernels.use_host_kernel_implementation("numpy"):
        _numpy("cell_hierarchy_coeff").cell_hierarchy_coeff(
            diffusion, expected, n, p, offsets
        )
    np.testing.assert_allclose(filled, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("coarse_fine", ["symmetric", "conservative"])
def test_the_compiled_cell_solver_matches_its_numpy_fallback(coarse_fine: str) -> None:
    mesh = _mesh(64)  # smaller ones take the general multigrid
    cells = CompositeCells(mesh)
    x, y = cells.centers.T
    diffusion = 1.0 + 0.5 * np.sin(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y)
    source = np.exp(-((x - 0.45) ** 2 + (y - 0.55) ** 2) / 0.02)
    found, iterations = {}, {}
    for implementation in ("cpp", "numpy"):
        with xp.kernels.use_host_kernel_implementation(implementation):
            operator = CellOperator(
                mesh,
                diffusion=diffusion,
                reaction=1.0,
                cells=cells,
                coarse_fine=coarse_fine,
                backend="multigrid",
            )
            found[implementation] = operator.solve(source)
            assert operator._fast_mode
            iterations[implementation] = operator.iterations
    # a wrong smoother or transfer shows in the iterations, not in the solution
    assert abs(iterations["cpp"] - iterations["numpy"]) <= 1
    assert iterations["cpp"] <= 10
    scale = max(float(np.abs(found["cpp"]).max()), 1.0)
    assert np.abs(found["cpp"] - found["numpy"]).max() < 1.0e-8 * scale


def _hard_cases() -> dict[str, tuple[float, float, float]]:
    """The coefficient on the two halves of the box and the scale of the source."""
    return {
        "jump up": (1.0, 1.0e4, 1.0),
        "large jump": (1.0, 1.0e8, 1.0),
        "jump down": (1.0, 1.0e-6, 1.0),
        "partly zero": (1.0, 0.0, 1.0),
        "tiny source": (1.0, 2.0, 1.0e-60),
        "huge source": (1.0, 2.0, 1.0e40),
        "source with a norm of 0": (1.0, 2.0, 1.0e-200),
        "source with an infinite norm": (1.0, 2.0, 1.0e200),
        "tiny coefficient": (1.0e-40, 2.0e-40, 1.0),
        "huge coefficient": (1.0e30, 2.0e30, 1.0),
    }


@pytest.mark.parametrize("backend", ["multigrid", "auto"])
@pytest.mark.parametrize("case", _hard_cases())
def test_what_the_compiled_solver_cannot_solve_goes_to_the_general_one(
    case: str, backend: str
) -> None:
    left, right, scale = _hard_cases()[case]
    mesh = _mesh(64)
    cells = CompositeCells(mesh)
    x, y = cells.centers.T
    options = {
        "diffusion": np.where(x < 0.5, left, right),
        "reaction": min(left, 1.0) if scale == 1.0 else 1.0,
    }
    source = scale * np.exp(-((x - 0.45) ** 2 + (y - 0.55) ** 2) / 0.02)
    operator = CellOperator(mesh, backend=backend, **options)
    assert operator._fast_mode  # the compiled one starts
    found = operator.solve(source)
    assert not operator._fast_mode
    if backend == "auto":  # the LU, on this small mesh
        assert operator.last_solve == "direct"
    else:
        assert operator.last_solve == "iterative"
        assert 0 < operator.iterations < (100 if case == "large jump" else 40)
    expected = CellOperator(mesh, backend="lu", **options).solve(source)
    atol = 1.0e-12 * np.abs(expected / scale).max()
    np.testing.assert_allclose(found / scale, expected / scale, rtol=1.0e-9, atol=atol)
    # it stays with the general one, also for another coefficient and a new source
    operator.set_diffusion(options["diffusion"] * 2.0)
    again = operator.solve(integrated=source * cells.volumes)
    options["diffusion"] = options["diffusion"] * 2.0
    expected = CellOperator(mesh, backend="lu", **options).solve(source)
    np.testing.assert_allclose(again / scale, expected / scale, rtol=1.0e-9, atol=atol)


def test_a_mild_jump_stays_with_the_compiled_solver() -> None:
    mesh = _mesh(64)
    x = CompositeCells(mesh).centers[:, 0]
    operator = CellOperator(
        mesh, diffusion=np.where(x < 0.5, 1.0, 10.0), reaction=1.0, backend="multigrid"
    )
    operator.solve(np.cos(3.0 * x))
    assert operator._fast_mode


@pytest.mark.slow
@pytest.mark.parametrize("coarse_fine", ["conservative", "symmetric"])
@pytest.mark.parametrize("right", [0.0, 1.0e3])
def test_jumps_on_a_large_mesh_are_solved_to_rounding(
    right: float, coarse_fine: str
) -> None:
    """The residual of the LU is above the tolerance as well: ``A x`` cancels to ``b``."""
    mesh = _mesh(256)
    cells = CompositeCells(mesh)
    x, y = cells.centers.T
    options = {
        "diffusion": np.where(x < 0.5, 1.0, right),
        "reaction": 1.0,
        "coarse_fine": coarse_fine,
    }
    source = np.exp(-((x - 0.45) ** 2 + (y - 0.55) ** 2) / 0.02)
    operator = CellOperator(mesh, **options)
    found = operator.solve(source)
    assert operator.iterations < 100
    expected = CellOperator(mesh, backend="lu", **options).solve(source)
    assert np.abs(found - expected).max() < 1.0e-10 * np.abs(expected).max()


def test_a_solve_that_stops_early_is_no_solution() -> None:
    """Only rounding is accepted above the tolerance, not a slow convergence."""
    mesh = _mesh(64)
    x = CompositeCells(mesh).centers[:, 0]
    operator = CellOperator(
        mesh,
        diffusion=np.where(x < 0.5, 1.0, 1.0e6),
        reaction=1.0,
        backend=CellMultigridBackend(max_iterations=8),
    )
    with pytest.raises(RuntimeError, match="did not converge in 8 iterations"):
        operator.solve(np.cos(3.0 * x))


def test_a_solve_above_the_tolerance_ends_at_the_rounding_of_an_lu() -> None:
    """However few iterations it gets: it raises, or its residual is a direct solve's."""
    mesh = _mesh(64)
    x = CompositeCells(mesh).centers[:, 0]
    options = {"diffusion": np.where(x < 0.5, 1.0, 1.0e6), "reaction": 1.0}
    direct = CellOperator(mesh, backend="lu", **options)
    matrix, load = direct.matrix, np.cos(3.0 * x) * direct.cells.volumes

    def backward_error(u: np.ndarray) -> float:
        terms = abs(matrix) @ np.abs(u) + np.abs(load)
        return np.linalg.norm(load - matrix @ u) / np.linalg.norm(terms)

    limit = 20.0 * backward_error(direct.solve(integrated=load))
    refused = accepted = 0
    for iterations in range(5, 80, 5):
        backend = CellMultigridBackend(max_iterations=iterations)
        operator = CellOperator(mesh, backend=backend, **options)
        operator._assemble_general()
        try:
            found = operator.solve(integrated=load)
        except RuntimeError:
            refused += 1
            continue
        accepted += 1
        assert backward_error(found) < limit
    assert refused >= 3
    assert accepted >= 3


@pytest.mark.parametrize("right", [2.0, 1.0e4])
@pytest.mark.parametrize("form", ["array", "callable", "integrated", "field"])
def test_a_complex_source_keeps_its_imaginary_part(form: str, right: float) -> None:
    """The walls' values are real: they add to the real part only."""
    mesh = _mesh(64)
    cells = CompositeCells(mesh)

    def source(x, y):
        return np.cos(3.0 * x) + 1j * np.sin(2.0 * y)

    values = source(*cells.centers.T)
    options = {
        "diffusion": np.where(cells.centers[:, 0] < 0.5, 1.0, right),
        "reaction": 1.0,
        "faces": {"x_lower": Dirichlet(2.0), "y_upper": Neumann(0.5)},
    }
    given = {
        "array": {"source": values},
        "callable": {"source": source},
        "integrated": {"integrated": values * cells.volumes},
        "field": {"source": "f"},
    }[form]
    if form == "field":
        mesh.allocate_field("f", dtype=complex)
        cells.to_patches(values, "f")
    operator = CellOperator(mesh, backend="multigrid", **options)
    assert operator._fast_mode
    found = operator.solve(**given, potential="u")
    expected = CellOperator(mesh, backend="lu", **options).solve(values)
    assert found.dtype == expected.dtype == complex
    np.testing.assert_allclose(found, expected, rtol=1.0e-8)
    np.testing.assert_allclose(cells.from_patches("u"), found, rtol=1.0e-14)
    np.testing.assert_allclose(
        CellOperator(mesh, backend="multigrid", **options).apply(found),
        CellOperator(mesh, backend="lu", **options).apply(found),
        rtol=1.0e-6,
        atol=1.0e-9 * np.abs(values * cells.volumes).max(),
    )


def _set(name: str):
    """A change that the compiled solver cannot take, and what a new operator is given."""
    if name == "complex reaction":
        return {"reaction": 1.0 + 2.0j}
    if name == "reaction array":
        return {"reaction": lambda x, y: 1.0 + x}
    if name == "varying wall":
        return {"faces": {"x_lower": Dirichlet(lambda x, y: 1.0 + y)}}
    if name == "complex wall":
        return {"faces": {"x_lower": Neumann(1.0j)}}
    return {"embedded": [EmbeddedDirichlet(lambda p: p[0] < 0.2, 3.0)]}


@pytest.mark.parametrize(
    "name",
    ["complex reaction", "reaction array", "varying wall", "complex wall", "body"],
)
def test_a_setter_hands_over_what_the_compiled_solver_cannot_take(name: str) -> None:
    mesh = _mesh(64)
    x, y = CompositeCells(mesh).centers.T
    source = np.cos(3.0 * x) * y
    change = _set(name)
    operator = CellOperator(mesh, reaction=1.0, backend="multigrid")
    operator.solve(source)
    assert operator._fast_mode
    if "reaction" in change:
        operator.set_reaction(change["reaction"])
    else:
        operator.set_conditions(**change)
    assert not operator._fast_mode
    found = operator.solve(source)
    options = {"reaction": 1.0, "backend": "lu", **change}
    expected = CellOperator(mesh, **options).solve(source)
    # against the largest value: the solution with a varying wall crosses zero
    atol = 1.0e-10 * np.abs(expected).max()
    np.testing.assert_allclose(found, expected, rtol=0, atol=atol)


def test_the_operator_beside_the_compiled_solver_is_assembled() -> None:
    """It solves the sources on the device, which the compiled solver does not take."""
    mesh = _mesh(64)
    x, y = CompositeCells(mesh).centers.T
    source = np.cos(3.0 * x) * y
    operator = CellOperator(mesh, reaction=1.0, backend="multigrid")
    general = operator._general_operator()
    assert operator._fast_mode
    assert not general._fast_mode
    found, expected = general.solve(source), operator.solve(source)
    atol = 1.0e-9 * np.abs(expected).max()
    np.testing.assert_allclose(found, expected, rtol=0, atol=atol)


@pytest.mark.parametrize("right", [2.0, 1.0e4])
@pytest.mark.parametrize("backend", ["multigrid", "lu"])
def test_a_refused_change_leaves_the_operator_as_it_was(
    backend: str, right: float
) -> None:
    """Also for a solve that the general multigrid takes over afterwards."""
    mesh = _mesh(64)
    x, y = CompositeCells(mesh).centers.T
    source = np.cos(3.0 * x) * y
    faces = {
        "x_lower": Dirichlet(1.0),
        "x_upper": Neumann(0.0),
        "y_lower": Neumann(0.0),
        "y_upper": Neumann(0.0),
    }
    options = {"diffusion": np.where(x < 0.5, 1.0, right), "faces": faces}
    expected = CellOperator(mesh, backend="lu", **options).solve(source)
    operator = CellOperator(mesh, backend=backend, **options)
    varying = Dirichlet(lambda x, y: 5.0 + y)
    with pytest.raises(ValueError, match="takes no condition"):
        operator.set_conditions({"x_lower": varying, "z_lower": varying})
    with pytest.raises(ValueError, match="one value per embedded body"):
        operator.set_conditions({"x_lower": varying}, body_values=[1.0])
    with pytest.raises(ValueError, match="singular"):
        operator.set_conditions({"x_lower": Neumann(0.0)})
    with pytest.raises(ValueError, match="must not be negative"):
        operator.set_diffusion(-1.0)
    with pytest.raises(ValueError):
        operator.set_reaction(np.ones(3))
    np.testing.assert_allclose(operator.solve(source), expected, rtol=1.0e-8)
    again = operator.rebuild(_mesh(64), backend="lu")
    np.testing.assert_allclose(again.solve(source), expected, rtol=1.0e-8)
    operator.set_conditions({"x_upper": Dirichlet(0.0)})
    with pytest.raises(ValueError, match="singular"):
        operator.set_conditions({"x_lower": Neumann(0.0), "x_upper": Neumann(0.0)})


def _raising(p):
    raise ArithmeticError("no value here")


def _refused_halfway(operator: CellOperator, name: str) -> None:
    """A change that is found out only while the new operator is assembled."""
    off_the_mesh = EmbeddedDirichlet(lambda p: p[0] > 9.0, 1.0)
    if name == "body off the mesh":
        with pytest.raises(ValueError, match="singular"):
            operator.set_conditions({"x_lower": Neumann(0.0)}, embedded=[off_the_mesh])
    elif name == "wall of a wrong shape":
        with pytest.raises(ValueError):
            operator.set_conditions({"x_lower": Dirichlet(lambda x, y: np.ones(3))})
    elif name == "wall that raises":
        with pytest.raises(ArithmeticError):
            operator.set_conditions({"x_lower": Dirichlet(lambda x, y: _raising(x))})
    else:
        with pytest.raises(ArithmeticError):
            operator.set_conditions(
                {"x_lower": Dirichlet(7.0)}, embedded=[EmbeddedDirichlet(_raising, 1.0)]
            )


@pytest.mark.parametrize("solved", [False, True])
@pytest.mark.parametrize("backend", ["multigrid", "lu"])
@pytest.mark.parametrize("right", [2.0, 1.0e4])
@pytest.mark.parametrize(
    "name",
    [
        "body off the mesh",
        "wall of a wrong shape",
        "wall that raises",
        "body that raises",
    ],
)
def test_a_change_refused_halfway_leaves_the_operator_as_it_was(
    name: str, right: float, backend: str, solved: bool
) -> None:
    """Neither the next solve nor the next change sees any of it."""
    mesh = _mesh(64)
    x, y = CompositeCells(mesh).centers.T
    source = np.cos(3.0 * x) * y
    faces = {face: Neumann(0.0) for face in ("x_upper", "y_lower", "y_upper")}
    options = {
        "diffusion": np.where(x < 0.5, 1.0, right),
        "faces": {"x_lower": Dirichlet(1.0), **faces},
    }
    operator = CellOperator(mesh, backend=backend, **options)
    if solved:
        operator.solve(source)
    _refused_halfway(operator, name)
    expected = CellOperator(mesh, backend="lu", **options)
    atol = 1.0e-9
    np.testing.assert_allclose(
        operator.solve(source), expected.solve(source), rtol=1.0e-8, atol=atol
    )
    _refused_halfway(operator, name)
    for one in (operator, expected):
        one.set_reaction(1.0)
    np.testing.assert_allclose(
        operator.solve(source), expected.solve(source), rtol=1.0e-8, atol=atol
    )


def test_a_reaction_that_would_leave_the_operator_singular_is_refused() -> None:
    mesh = _mesh(64)
    walls = ("x_lower", "x_upper", "y_lower", "y_upper")
    faces = {face: Neumann(0.0) for face in walls}
    x = CompositeCells(mesh).centers[:, 0]
    for backend in ("multigrid", "lu"):
        operator = CellOperator(mesh, reaction=2.0, faces=faces, backend=backend)
        for zero in (0.0, np.zeros(x.size)):
            with pytest.raises(ValueError, match="singular"):
                operator.set_reaction(zero)
        found = operator.solve(np.cos(3.0 * x))
        expected = CellOperator(mesh, reaction=2.0, faces=faces, backend="lu")
        np.testing.assert_allclose(
            found, expected.solve(np.cos(3.0 * x)), rtol=1.0e-8, atol=1.0e-10
        )


def test_a_hole_in_the_domain_holds_the_constant() -> None:
    """The edges of a hole are Dirichlet unless something else is given for them."""
    mesh = AMRHierarchy(
        base_shape=(16, 16), base_boxes=[((0, 16), (0, 8)), ((0, 8), (8, 16))]
    )
    walls = ("x_lower", "x_upper", "y_lower", "y_upper")
    faces = {face: Neumann(0.0) for face in walls}
    operator = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
    operator.set_reaction(0.0)
    assert np.isfinite(operator.solve(1.0)).all()
    with pytest.raises(ValueError, match="singular"):
        operator.set_conditions({"inner": Neumann(0.0)})
    assert np.isfinite(operator.solve(1.0)).all()


@pytest.mark.parametrize("backend", ["multigrid", "lu"])
def test_unknowns_without_a_coefficient_are_refused_and_forgotten(backend: str) -> None:
    mesh = _mesh(64)
    x = CompositeCells(mesh).centers[:, 0]
    source, part = np.cos(3.0 * x), np.where(x < 0.5, 1.0, 0.0)
    operator = CellOperator(mesh, diffusion=part, reaction=1.0, backend=backend)
    expected = operator.solve(source)
    with pytest.raises(ValueError, match="neither diffusion nor reaction"):
        operator.set_reaction(0.0)
    np.testing.assert_allclose(operator.solve(source), expected, rtol=1.0e-8)
    operator.set_diffusion(1.0)
    operator.set_reaction(0.0)
    expected = operator.solve(source)
    with pytest.raises(ValueError, match="neither diffusion nor reaction"):
        operator.set_diffusion(part)
    np.testing.assert_allclose(operator.solve(source), expected, rtol=1.0e-8)


@pytest.mark.parametrize("backend", ["multigrid", "lu"])
def test_a_refused_body_leaves_nothing_for_the_next_one(backend: str) -> None:
    """The first one is refused after the geometry around it was found."""
    mesh = _mesh(64)
    x, y = CompositeCells(mesh).centers.T
    source = np.cos(3.0 * x) * y

    def disc(centre: float) -> EmbeddedDirichlet:
        return EmbeddedDirichlet(lambda p: (p[0] - centre) ** 2 + p[1] ** 2 < 0.04, 1.0)

    operator = CellOperator(mesh, reaction=1.0, backend=backend)
    with pytest.raises(ValueError):
        operator.set_conditions(
            {"y_upper": Dirichlet(lambda x, y: np.ones(3))}, embedded=[disc(0.3)]
        )
    operator.set_conditions(embedded=[disc(0.7)])
    expected = CellOperator(mesh, reaction=1.0, embedded=[disc(0.7)], backend="lu")
    np.testing.assert_allclose(
        operator.solve(source), expected.solve(source), rtol=1.0e-8, atol=1.0e-12
    )


@pytest.mark.parametrize("right", [2.0, 1.0e4])
def test_a_solver_whose_update_fails_is_set_up_again(right: float) -> None:
    """It is updated in place, so it may hold half of the refused change."""
    mesh = _mesh(64)
    x = CompositeCells(mesh).centers[:, 0]
    source, values = np.cos(3.0 * x), np.where(x < 0.5, 1.0, right)
    operator = CellOperator(
        mesh, diffusion=values, reaction=1.0, backend="multigrid", rtol=1.0e-12
    )
    expected = operator.solve(source)
    assert operator._fast_mode == (right == 2.0)
    solver = operator.solver
    update = solver.update

    def failing(*args, **kwargs):
        update(*args, **kwargs)
        raise MemoryError

    solver.update = failing
    with pytest.raises(MemoryError):
        operator.set_diffusion(5.0)
    np.testing.assert_allclose(operator.solve(source), expected, rtol=1.0e-8)


def _smooth_operator(n: int = 64) -> tuple[CellOperator, np.ndarray]:
    mesh = _mesh(n)
    cells = CompositeCells(mesh)
    x, y = cells.centers.T
    source = np.exp(-((x - 0.45) ** 2 + (y - 0.55) ** 2) / 0.02)
    return CellOperator(
        mesh, diffusion=1.0 + x * y, reaction=1.0, cells=cells, backend="multigrid"
    ), source


def test_the_fallback_after_a_breakdown_takes_over_the_work_arrays() -> None:
    """GMRES runs over the cells under finer patches too, which must be zero."""
    operator, source = _smooth_operator()
    expected = operator.solve(source)
    solver = operator._fast
    assert solver is not None
    solver.prepare_leaf_rhs(source)
    solver._x *= 0.5  # the state of a breakdown: part of the solution, used work arrays
    result = solver._dense_to_leaf(solver._gmres_right(solver._b, 60))
    np.testing.assert_allclose(result, expected, atol=1e-9 * np.abs(expected).max())


def test_a_valid_source_after_a_nan_is_solved_as_before() -> None:
    operator, source = _smooth_operator()
    solver = operator._ensure_fast_solver()
    solver.prepare_leaf_rhs(source)
    expected = solver.solve_prepared()
    wrong = source.copy()
    wrong[7] = np.nan
    solver.prepare_leaf_rhs(wrong)
    with pytest.raises(NotConvergedError):
        solver.solve_prepared()
    solver.prepare_leaf_rhs(source)
    np.testing.assert_array_equal(solver.solve_prepared(), expected)


SIDES = ("x_lower", "x_upper", "y_lower", "y_upper")


def _sides(mask: int, other: float = 0.0) -> dict[str, Dirichlet | Neumann]:
    """A fixed value on the sides of ``mask``, the flux ``other`` on the rest."""
    return {
        side: Dirichlet(0.3) if mask >> bit & 1 else Neumann(other)
        for bit, side in enumerate(SIDES)
    }


@pytest.mark.parametrize("version", ["cpp", "numpy"])
@pytest.mark.parametrize("mask", range(16))
def test_the_transfers_between_uniform_levels_know_the_sides(
    mask: int, version: str
) -> None:
    """Bilinear with the correction mirrored at each side; the restriction transposes it."""
    n, half = 16, 8
    run = _numpy("cell_transfer").cell_transfer if version == "numpy" else None

    def transfer(values: np.ndarray, size: int, mode: int, start: float = 0.0):
        out = np.full(size, start)
        if run is not None:
            run(values.copy(), out, n, 1, mode, mask)
        else:
            with xp.kernels.use_host_kernel_implementation("cpp"):
                transfer_kernel(values.copy(), out, n, 1, mode, mask)
        return out

    coarse = np.random.default_rng(mask).random((half, half))
    padded = np.pad(coarse, 1, mode="edge")  # the corners are products of both signs
    signs = [-1.0 if mask >> bit & 1 else 1.0 for bit in range(4)]
    padded[0] *= signs[0]
    padded[-1] *= signs[1]
    padded[:, 0] *= signs[2]
    padded[:, -1] *= signs[3]
    near = np.arange(n) // 2 + 1
    far = near + np.where(np.arange(n) % 2, 1, -1)
    rows = 0.75 * padded[near] + 0.25 * padded[far]
    expected = 0.75 * rows[:, near] + 0.25 * rows[:, far]
    fine = transfer(coarse.ravel(), n * n, 2)
    np.testing.assert_allclose(fine, expected.ravel(), rtol=1e-14)
    added = transfer(coarse.ravel(), n * n, 5, start=2.0)
    np.testing.assert_allclose(added, 2.0 + fine, rtol=1e-14)
    test = np.random.default_rng(99).random(n * n)
    down = transfer(test, half * half, 3)
    np.testing.assert_allclose(down @ coarse.ravel(), test @ fine, rtol=1e-13)


def _wavy(n: int) -> tuple[AMRHierarchy, CompositeCells, np.ndarray, np.ndarray]:
    """A mesh with a coefficient that varies, and a source off its centre."""
    mesh = _mesh(n)
    cells = CompositeCells(mesh)
    x, y = cells.centers.T
    diffusion = 1.0 + 0.5 * np.sin(2.0 * np.pi * x) * np.sin(3.0 * np.pi * y)
    source = np.exp(-((x - 0.45) ** 2 + (y - 0.55) ** 2) / 0.02)
    return mesh, cells, diffusion, source


@pytest.mark.parametrize("mask", range(16))
def test_sides_without_flux_need_no_more_iterations(mask: int) -> None:
    mesh, cells, diffusion, source = _wavy(160)
    options = {"diffusion": diffusion, "reaction": 1.0, "cells": cells}
    options["faces"] = _sides(mask)
    rough = np.random.default_rng(mask).random(cells.num_cells) - 0.3
    for coarse_fine in ("symmetric", "conservative"):
        operator = CellOperator(
            mesh, coarse_fine=coarse_fine, backend="multigrid", **options
        )
        for values in (source, rough, np.ones(cells.num_cells)):
            found = operator.solve(values)
            assert operator._fast_mode, "handed over to the general multigrid"
            assert operator.iterations <= 12
        if coarse_fine == "symmetric":
            direct = CellOperator(
                mesh, coarse_fine=coarse_fine, backend="lu", **options
            )
            expected = direct.solve(values)
            np.testing.assert_allclose(found, expected, rtol=1e-9)


def test_the_cycle_follows_a_change_of_the_sides() -> None:
    mesh, cells, diffusion, source = _wavy(64)
    options = {"diffusion": diffusion, "reaction": 1.0, "cells": cells}
    operator = CellOperator(mesh, backend="multigrid", faces=_sides(15), **options)
    operator.solve(source)
    for mask, flux in ((2, 0.0), (4, 0.7), (0, -0.4), (15, 0.0), (9, 0.0)):
        operator.set_conditions(faces=_sides(mask, flux))
        found = operator.solve(source)
        fresh = CellOperator(
            mesh, backend="multigrid", faces=_sides(mask, flux), **options
        )
        np.testing.assert_array_equal(found, fresh.solve(source))
        assert operator._fast_mode
        assert operator.iterations == fresh.iterations <= 12
        direct = CellOperator(mesh, backend="lu", faces=_sides(mask, flux), **options)
        expected = direct.solve(source)
        np.testing.assert_allclose(
            found, expected, rtol=1e-9, atol=1e-9 * np.abs(expected).max()
        )


@pytest.mark.parametrize("reaction", [1.0, 1.0e-2, 1.0e-4])
def test_a_solve_ends_where_rounding_stops_it(reaction: float) -> None:
    """Without a fixed side the residual cannot reach the tolerance on a large mesh."""
    mesh, cells, diffusion, _ = _wavy(160)
    operator = CellOperator(
        mesh, diffusion=diffusion, reaction=reaction, cells=cells,
        faces=_sides(0), backend="multigrid",
    )  # fmt: skip
    found = operator.solve(np.ones(cells.num_cells)) * reaction
    assert operator._fast_mode
    assert operator.iterations <= 20
    # the solution is 1 / reaction; rounding of the couplings counts 1 / reaction times
    assert np.abs(found - 1.0).max() < 1.0e-11 / reaction**1.25


def test_the_compiled_solver_measures_rounding_as_the_general_one_does() -> None:
    mesh, cells, diffusion, source = _wavy(64)
    options = {"diffusion": diffusion, "reaction": 1.0, "cells": cells}
    operator = CellOperator(mesh, backend="multigrid", faces=_sides(1), **options)
    found = operator.solve(source)
    matrix = CellOperator(mesh, backend="lu", faces=_sides(1), **options).matrix
    solver = operator._ensure_fast_solver()
    load = solver._dense_to_leaf(solver._b)
    terms = np.linalg.norm(abs(matrix) @ np.abs(found) + np.abs(load))
    expected = 4.0 * np.finfo(float).eps * terms / np.linalg.norm(load)
    assert solver._attainable() == pytest.approx(expected, rel=0.02, abs=0.0)


@pytest.mark.parametrize("version", ["cpp", "numpy"])
def test_a_solve_that_stalls_above_rounding_is_refused(
    version: str, monkeypatch
) -> None:
    mesh, cells, diffusion, _ = _wavy(64)
    operator = CellOperator(
        mesh, diffusion=diffusion, reaction=1.0e-2, cells=cells,
        faces=_sides(0), backend="multigrid",
    )  # fmt: skip
    solver = operator._ensure_fast_solver()
    solver.rtol = 1.0e-14  # below what rounding allows
    solver.prepare_leaf_rhs(np.ones(cells.num_cells))
    with xp.kernels.use_host_kernel_implementation(version):
        accepted = solver.solve_prepared()
        assert solver._stats[3] == 2.0  # it stopped by itself
        assert solver.iterations < 30
        assert solver.rtol < solver.last_residual <= solver._attainable()
        np.testing.assert_allclose(accepted, 100.0, rtol=1e-8)
        monkeypatch.setattr(solver, "_attainable", lambda: 0.0)
        with pytest.raises(NotConvergedError):
            solver.solve_prepared()


def _wavy_diffusion(mesh: AMRHierarchy) -> np.ndarray:
    x, y = CompositeCells(mesh).centers.T
    return 1.0 + 0.5 * np.sin(2.0 * np.pi * x) * np.sin(3.0 * np.pi * y)


@pytest.mark.parametrize("implementation", ["cpp", "numpy"])
@pytest.mark.parametrize("reaction", [1.0, -60.0])
@pytest.mark.parametrize("n", [16, 20])
def test_the_coarsest_solve_is_exact(
    monkeypatch: pytest.MonkeyPatch, n: int, reaction: float, implementation: str
) -> None:
    """With no level but the coarsest one, a single iteration solves to single precision."""
    monkeypatch.setattr(cell_fast, "uniform_sizes", lambda n: [])
    monkeypatch.setattr(cell_operator, "FAST_MULTIGRID_MIN_CELLS", 0)
    monkeypatch.setattr(cell_fast, "DENSE_INDEFINITE_CELLS", 16)
    mesh = AMRHierarchy(base_shape=(n, n))
    options = {"diffusion": _wavy_diffusion(mesh), "reaction": reaction}
    source = np.random.default_rng(n).random(n * n)
    with xp.kernels.use_host_kernel_implementation(implementation):
        operator = CellOperator(
            mesh,
            backend=CellMultigridBackend(rtol=1.0e-4, max_iterations=1),
            **options,
        )
        found = operator.solve(source)
        assert cell_fast.solve_kernel.selected() == implementation
    (level,) = operator.solver.levels
    assert level["band"] == (20 if n == 20 else 0)
    assert operator.iterations == 1
    exact = CellOperator(mesh, backend="lu", **options)
    np.testing.assert_allclose(found, exact.solve(source), rtol=0, atol=1e-5)
    # the Python cycle too; the operator is the matrix of the LU
    load = np.random.default_rng(1).random(n * n)
    alone = operator.solver._vcycle(0, load).astype(float)
    # without pivoting the factor of an indefinite matrix loses up to two digits
    atol = 1e-4 if reaction > 0 else 1e-3
    np.testing.assert_allclose(exact.matrix @ alone, load, rtol=0, atol=atol)


def test_a_band_factor_goes_on_after_a_pivot_of_zero() -> None:
    """Two cells per row that only see each other: the matrix is singular."""
    n = 4
    sx, sy = np.zeros((2, n * n), dtype=np.float32)
    sy[0::2] = 1.0
    sy[3::4] = 5.0  # beyond the last cell of a row: not part of the matrix
    factor = cell_fast.band_factor(np.ones(n * n, dtype=np.float32), sx, sy, n)
    assert np.isfinite(factor).all()
    np.testing.assert_array_equal(factor[0::2, 0], 1.0)
    np.testing.assert_allclose(factor[1::2, 0], 1.0 / np.finfo(np.float32).eps)


@pytest.mark.parametrize(
    ("n", "coarsest", "band"), [(228, 57, 57), (240, 15, 0), (256, 4, 0)]
)
def test_auto_keeps_the_compiled_solver_with_a_large_coarsest_level(
    n: int, coarsest: int, band: int
) -> None:
    mesh = AMRHierarchy(base_shape=(n, n))
    options = {"diffusion": _wavy_diffusion(mesh), "reaction": 1.0}
    operator = CellOperator(mesh, **options)
    assert operator._fast_mode
    last = operator.solver.levels[-1]
    assert (last["n"], last["band"]) == (coarsest, band)
    assert last["coarse_inv"].size == coarsest**2 * (band + 1 if band else coarsest**2)
    source = np.random.default_rng(1).random(n * n)
    found = operator.solve(source)
    assert operator.iterations <= 9
    exact = CellOperator(mesh, backend="lu", **options).solve(source)
    np.testing.assert_allclose(found, exact, rtol=0, atol=1e-9 * np.abs(exact).max())


def test_a_change_of_the_operator_factorizes_the_coarsest_level_again() -> None:
    mesh = _mesh(100)
    operator = CellOperator(mesh)
    first = operator.solver.levels[-1]["coarse_inv"].copy()
    for change, options in (
        (lambda: operator.set_reaction(50.0), {"reaction": 50.0}),
        (
            lambda: operator.set_diffusion(_wavy_diffusion(mesh)),
            {"reaction": 50.0, "diffusion": _wavy_diffusion(mesh)},
        ),
    ):
        change()
        assert operator._fast_mode
        factor = operator.solver.levels[-1]["coarse_inv"]
        assert np.abs(factor - first).max() > 1e-3
        fresh = CellOperator(mesh, **options)
        np.testing.assert_array_equal(factor, fresh.solver.levels[-1]["coarse_inv"])
        np.testing.assert_array_equal(operator.solve(1.0), fresh.solve(1.0))
        first = factor.copy()


@pytest.mark.parametrize(
    ("n", "reaction", "band"),
    [(180, -1000.0, 0), (260, -60.0, 65), (100, 1e-2, 25), (100, 1e-6, 25)],
)
def test_hard_reactions_with_a_large_coarsest_level(
    n: int, reaction: float, band: int
) -> None:
    """Indefinite operators, and no flux with a reaction that single precision loses."""
    mesh = AMRHierarchy(base_shape=(n, n))
    faces = {}
    if reaction > 0:
        faces = {f: Neumann(0.0) for f in ("x_lower", "x_upper", "y_lower", "y_upper")}
    source = np.random.default_rng(1).random(n * n)
    operator = CellOperator(mesh, faces=faces, reaction=reaction)
    assert operator._fast_mode
    assert operator.solver.levels[-1]["band"] == band
    exact = CellOperator(mesh, faces=faces, reaction=reaction, backend="lu")
    expected = exact.solve(source)
    atol = 1e-5 * np.abs(expected).max()
    np.testing.assert_allclose(operator.solve(source), expected, rtol=0, atol=atol)
