"""The linear deposits and gathers on float32 markers, against the float64 ones.

The Pyccel versions read float32 markers as double and compute in double: their result
is that of the float64 markers rounded to float32. The CUDA versions are templates whose
float instance computes in float; they run here on the CPU through cunumpy's emulator
(the gathers and the 1D deposit; the 2D and 3D deposits use warp shuffles, checked in
``test_cuda_emulated.py``, shared-memory block sums and the warp-summed fallback both).
`Weighting.scatter_block` and `Weighting.gather_block` give float32 markers to these
kernels as they are.
"""

from __future__ import annotations

import numpy as np
import pytest
from cunumpy.kernel_testing import emulate_cuda_kernel, emulation_compiler

from patchwork import LINEAR, QUADRATIC, BlockGrid
from patchwork.kernels.catalog import KERNELS

EMULATOR = pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")

LOWER = (0.0, -1.0, 2.0)
SPACING = (0.25, 0.5, 0.1)
SHAPES = {1: (11,), 2: (9, 7), 3: (7, 6, 5)}
PERIODIC = {
    1: [(0,), (1,)],
    2: [(0, 0), (1, 0), (1, 1)],
    3: [(0, 0, 0), (0, 1, 1), (1, 1, 1)],
}
CASES = [(ndim, periodic) for ndim in (1, 2, 3) for periodic in PERIODIC[ndim]]
NCOMP = 2


def _grid(ndim, periodic):
    return BlockGrid.from_geometry(LOWER[:ndim], SPACING[:ndim], SHAPES[ndim], periodic)


def _markers(ndim, periodic, n=3000, seed=0):
    """Positions ``(ndim, n)`` (some outside the grid) and values ``(NCOMP, n)``, float64."""
    rng = np.random.default_rng(seed)
    lower, spacing = np.array(LOWER[:ndim]), np.array(SPACING[:ndim])
    cells = np.array(SHAPES[ndim]) - 1 + np.array(periodic)
    upper = lower + spacing * cells
    positions = rng.uniform(lower - 0.3 * spacing * cells, upper + 0.3, (n, ndim)).T
    values = rng.normal(size=(NCOMP, n))
    values[:, ::7] = 0.0
    return np.ascontiguousarray(positions), values


def _field(ndim, seed=1):
    return np.random.default_rng(seed).normal(size=(*SHAPES[ndim], NCOMP))


def _scatter(positions, values, ndim, periodic, initial=0.5):
    field = np.full((*SHAPES[ndim], NCOMP), initial)
    LINEAR.scatter_block(positions, values, field, _grid(ndim, periodic))
    return field


def _gather(positions, field, ndim, periodic, dtype):
    result = np.zeros((NCOMP, positions.shape[1]), dtype=dtype)
    LINEAR.gather_block(positions, field, result, _grid(ndim, periodic))
    return result


def _assert_close(actual, expected, rtol):
    """Agree to ``rtol`` of the largest value of ``expected``."""
    scale = np.abs(expected).max()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=rtol * scale)


@pytest.mark.parametrize("n", [3000, 30000])  # serial, and threaded where OpenMP is
@pytest.mark.parametrize(("ndim", "periodic"), CASES)
def test_the_float32_deposit_is_the_float64_one_to_float32_rounding(n, ndim, periodic):
    positions, values = _markers(ndim, periodic, n=n)
    single = _scatter(
        positions.astype(np.float32), values.astype(np.float32), ndim, periodic
    )
    # double arithmetic: the float64 deposit of the rounded markers, to round-off
    rounded = _scatter(
        positions.astype(np.float32).astype(float),
        values.astype(np.float32).astype(float),
        ndim,
        periodic,
    )
    _assert_close(single, rounded, 1e-13)
    _assert_close(single, _scatter(positions, values, ndim, periodic), 1e-5)


@pytest.mark.parametrize(("ndim", "periodic"), CASES)
def test_the_one_component_deposit_on_float32_markers(ndim, periodic):
    """One component goes to the rows kernels (2D, 3D) where their C++ version is built."""
    positions, values = _markers(ndim, periodic, n=30000)
    single = np.zeros((*SHAPES[ndim], 1))
    LINEAR.scatter_block(
        positions.astype(np.float32),
        values[:1].astype(np.float32),
        single,
        _grid(ndim, periodic),
    )
    expected = np.zeros((*SHAPES[ndim], 1))
    LINEAR.scatter_block(positions, values[:1], expected, _grid(ndim, periodic))
    _assert_close(single, expected, 1e-5)


@pytest.mark.parametrize(("ndim", "periodic"), CASES)
def test_the_float32_gather_is_the_float64_one_to_float32_rounding(ndim, periodic):
    positions, _ = _markers(ndim, periodic)
    field = _field(ndim)
    single = _gather(positions.astype(np.float32), field, ndim, periodic, np.float32)
    assert single.dtype == np.float32
    rounded = _gather(
        positions.astype(np.float32).astype(float), field, ndim, periodic, float
    )
    _assert_close(single, rounded, 1e-7)  # the result rounded to float32
    _assert_close(single, _gather(positions, field, ndim, periodic, float), 1e-5)


def test_the_float64_kernels_are_unchanged():
    """The float64 deposit and gather against the NumPy versions, to round-off."""
    import cunumpy as xp

    for ndim, periodic in CASES:
        positions, values = _markers(ndim, periodic)
        field = _field(ndim)
        deposit = _scatter(positions, values, ndim, periodic)
        gathered = _gather(positions, field, ndim, periodic, float)
        with xp.kernels.use_host_kernel_implementation("numpy"):
            reference = _scatter(positions, values, ndim, periodic)
            gathered_reference = _gather(positions, field, ndim, periodic, float)
        np.testing.assert_allclose(deposit, reference, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(gathered, gathered_reference, rtol=1e-12, atol=1e-12)


def _spy(monkeypatch, kernel):
    """Record the arguments of every call of ``kernel`` (a `cunumpy.kernels.Kernel`)."""
    calls = []
    cls = type(kernel)
    original = cls.__call__

    def spy(self, *args, **kwargs):
        if self is kernel:
            calls.append(args)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(cls, "__call__", spy)
    return calls


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_gather_block_writes_a_float32_result_without_a_copy(monkeypatch, ndim):
    periodic = PERIODIC[ndim][-1]
    calls = _spy(monkeypatch, KERNELS[f"gather_linear_{ndim}d"])
    positions, _ = _markers(ndim, periodic)
    positions = positions.astype(np.float32)
    result = np.zeros((NCOMP, positions.shape[1]), dtype=np.float32)
    LINEAR.gather_block(positions, _field(ndim), result, _grid(ndim, periodic))
    ((given, _, out, *_),) = calls
    assert given is positions
    assert out is result
    assert result.dtype == np.float32
    assert np.abs(result).max() > 0


def test_gather_block_with_a_float64_result_takes_float64_positions(monkeypatch):
    """Markers of two element types: a float64 copy of the positions."""
    calls = _spy(monkeypatch, KERNELS["gather_linear_2d"])
    positions, _ = _markers(2, (1, 1))
    result = np.zeros((NCOMP, positions.shape[1]))
    LINEAR.gather_block(
        positions.astype(np.float32), _field(2), result, _grid(2, (1, 1))
    )
    ((given, _, out, *_),) = calls
    assert given.dtype == np.float64
    assert out is result


@pytest.mark.parametrize("ndim", [2, 3])
def test_scatter_block_keeps_float32_markers(monkeypatch, ndim):
    periodic = PERIODIC[ndim][-1]
    calls = _spy(monkeypatch, KERNELS[f"scatter_linear_{ndim}d"])
    positions, values = _markers(ndim, periodic)
    positions, values = positions.astype(np.float32), values.astype(np.float32)
    field = np.zeros((*SHAPES[ndim], NCOMP))
    LINEAR.scatter_block(positions, values, field, _grid(ndim, periodic))
    ((given, given_values, *_),) = calls
    assert given is positions
    assert given_values.dtype == np.float32
    assert np.shares_memory(given_values, values)
    # a deposit with float64 values copies the float32 positions to float64
    quadratic = np.zeros((*SHAPES[ndim], NCOMP))
    QUADRATIC.scatter_block(positions, values, quadratic, _grid(ndim, periodic))
    np.testing.assert_allclose(quadratic.sum(), values.astype(float).sum())


def test_markers_of_two_element_types_are_deposited_as_float64():
    positions, values = _markers(3, (1, 1, 1))
    mixed = _scatter(positions.astype(np.float32), values, 3, (1, 1, 1))
    expected = _scatter(
        positions.astype(np.float32).astype(float), values, 3, (1, 1, 1)
    )
    _assert_close(mixed, expected, 1e-13)


@EMULATOR
@pytest.mark.parametrize(("ndim", "periodic"), CASES)
def test_the_cuda_float32_gather_agrees_with_the_pyccel_one(ndim, periodic):
    positions, _ = _markers(ndim, periodic, n=500)
    positions = positions.astype(np.float32)
    field = _field(ndim)
    expected = _gather(positions, field, ndim, periodic, np.float32)
    grid_values = field.reshape(-1, NCOMP) if ndim == 3 else field
    result = np.zeros_like(expected)
    args = (positions, grid_values, result, *_grid(ndim, periodic).geometry)
    instance = KERNELS[f"gather_linear_{ndim}d"].cuda_kernel.kernel_for(*args)
    assert "float" in instance.expression
    emulate_cuda_kernel(instance, *args, n_threads=positions.shape[1])
    _assert_close(result, expected, 1e-5)
    # and the double instance, the same as before
    expected64 = _gather(positions.astype(float), field, ndim, periodic, float)
    result64 = np.zeros_like(expected64)
    args = (
        positions.astype(float),
        grid_values,
        result64,
        *_grid(ndim, periodic).geometry,
    )
    instance = KERNELS[f"gather_linear_{ndim}d"].cuda_kernel.kernel_for(*args)
    emulate_cuda_kernel(instance, *args, n_threads=positions.shape[1])
    np.testing.assert_allclose(result64, expected64, rtol=1e-12, atol=1e-14)


@EMULATOR
@pytest.mark.parametrize("periodic", [0, 1])
def test_the_cuda_float32_1d_deposit_agrees_with_the_pyccel_one(periodic):
    positions, values = _markers(1, (periodic,), n=500)
    positions, values = positions[0].astype(np.float32), values[0].astype(np.float32)
    num = SHAPES[1][0]
    geometry = (LOWER[0], SPACING[0], num, periodic)
    expected = np.full(num, 0.5)
    KERNELS["scatter_linear_1d"].host_kernel.kernel.get("pyccel")(
        positions, values, expected, *geometry
    )
    field = np.full(num, 0.5)
    args = (positions, values, field, *geometry)
    instance = KERNELS["scatter_linear_1d"].cuda_kernel.kernel_for(*args)
    emulate_cuda_kernel(instance, *args, n_threads=125, block=32, shared_mem=8 * num)
    _assert_close(field, expected, 1e-5)


#: 48 KiB of float values: the default dynamic shared memory per CUDA block.
SHARED_FLOAT_VALUES = 48 * 1024 // 4


@pytest.mark.parametrize(
    ("ndim", "shape", "fits"),
    [
        (2, (96, 64), True),
        (2, (97, 64), False),
        (3, (16, 16, 24), True),
        (3, (16, 16, 25), False),
    ],
)
def test_scatter_block_requests_cuda_shared_memory_up_to_48_kib(
    monkeypatch, ndim, shape, fits
):
    """Float32 grids at 12288 values request 4 * values bytes, one above none."""
    import patchwork.fields.weighting as weighting

    assert weighting.SHARED_FLOAT_VALUES == SHARED_FLOAT_VALUES
    periodic = (1,) * ndim
    positions, values = _markers(ndim, periodic, n=200)
    positions, values = positions.astype(np.float32), values.astype(np.float32)
    field = np.zeros((*shape, NCOMP))
    assert (field.size == SHARED_FLOAT_VALUES) == fits
    grid = BlockGrid.from_geometry(LOWER[:ndim], SPACING[:ndim], shape, periodic)
    calls = []
    kernel = getattr(weighting, f"scatter_linear_{ndim}d")

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return kernel(*args, **kwargs)

    monkeypatch.setattr(weighting, f"scatter_linear_{ndim}d", spy)
    LINEAR.scatter_block(positions, values, field, grid)
    expected = 4 * field.size if fits else 0
    assert [call["shared_mem"] for call in calls] == [expected]


@pytest.mark.parametrize("ndim", [2, 3])
def test_scatter_block_does_not_request_shared_memory_for_float64(monkeypatch, ndim):
    import patchwork.fields.weighting as weighting

    periodic = (1,) * ndim
    positions, values = _markers(ndim, periodic, n=200)
    field = np.zeros((*SHAPES[ndim], NCOMP))
    calls = []
    kernel = getattr(weighting, f"scatter_linear_{ndim}d")

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return kernel(*args, **kwargs)

    monkeypatch.setattr(weighting, f"scatter_linear_{ndim}d", spy)
    LINEAR.scatter_block(positions, values, field, _grid(ndim, periodic))
    assert [call["shared_mem"] for call in calls] == [0]


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_an_empty_deposit_does_not_launch_a_kernel(monkeypatch, ndim):
    calls = _spy(monkeypatch, KERNELS[f"scatter_linear_{ndim}d"])
    periodic = PERIODIC[ndim][-1]
    positions = np.empty((ndim, 0), dtype=np.float32)
    values = np.empty((NCOMP, 0), dtype=np.float32)
    field = np.full((*SHAPES[ndim], NCOMP), 0.5)
    LINEAR.scatter_block(positions, values, field, _grid(ndim, periodic))
    assert calls == []
    assert np.all(field == 0.5)
