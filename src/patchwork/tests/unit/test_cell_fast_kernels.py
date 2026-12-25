"""The compiled structured-cell kernels and the compiled cell solver."""

from __future__ import annotations

import importlib

import cunumpy as xp
import numpy as np
import pytest

from patchwork import AMRHierarchy, CellOperator, CompositeCells
from patchwork.kernels.cell_hierarchy_coeff import kernel as hierarchy_kernel
from patchwork.kernels.cell_level_apply import kernel as apply_kernel
from patchwork.kernels.cell_level_setup import kernel as setup_kernel
from patchwork.kernels.cell_transfer import kernel as transfer_kernel
from patchwork.kernels.cell_vector import kernel as vector_kernel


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
            transfer_kernel(compiled_a, compiled_b, n, p, mode)
        with xp.kernels.use_host_kernel_implementation("numpy"):
            _numpy("cell_transfer").cell_transfer(numpy_a, numpy_b, n, p, mode)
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
        "jump down": (1.0, 1.0e-6, 1.0),
        "partly zero": (1.0, 0.0, 1.0),
        "tiny source": (1.0, 2.0, 1.0e-60),
        "huge source": (1.0, 2.0, 1.0e40),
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
    assert operator.last_solve == "iterative"
    assert 0 < operator.iterations < 40
    expected = CellOperator(mesh, backend="lu", **options).solve(source)
    np.testing.assert_allclose(found / scale, expected / scale, rtol=1.0e-9)
    # it stays with the general one, also for another coefficient and a new source
    operator.set_diffusion(options["diffusion"] * 2.0)
    again = operator.solve(integrated=source * cells.volumes)
    options["diffusion"] = options["diffusion"] * 2.0
    expected = CellOperator(mesh, backend="lu", **options).solve(source)
    np.testing.assert_allclose(again / scale, expected / scale, rtol=1.0e-9)


def test_a_mild_jump_stays_with_the_compiled_solver() -> None:
    mesh = _mesh(64)
    x = CompositeCells(mesh).centers[:, 0]
    operator = CellOperator(
        mesh, diffusion=np.where(x < 0.5, 1.0, 10.0), reaction=1.0, backend="multigrid"
    )
    operator.solve(np.cos(3.0 * x))
    assert operator._fast_mode
