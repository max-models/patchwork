"""scatter_linear_1d on float32 markers: every version against the float64 deposit."""

from __future__ import annotations

import numpy as np
import pytest

from patchwork import BlockGrid
from patchwork.fields.weighting import LINEAR, QUADRATIC
from patchwork.kernels.scatter_linear_1d import kernel

HOST = kernel.host_kernel.kernel


def _case(n=20000, num=33, periodic=0, seed=4):
    rng = np.random.default_rng(seed)
    positions = rng.uniform(-0.2, 1.2, n).astype(np.float32)
    values = rng.normal(size=n).astype(np.float32)
    values[::9] = 0.0
    positions[9] = np.nan  # a zero value deposits nothing, whatever its position
    return positions, values, (0.0, 1.0 / (num - 1 + periodic), num, periodic)


def _float64_field(positions, values, args):
    field = np.full(args[2], 0.5)
    HOST.get("pyccel")(positions.astype(float), values.astype(float), field, *args)
    return field


@pytest.mark.parametrize("version", ["pyccel", "cpp"])
@pytest.mark.parametrize("periodic", [0, 1])
def test_the_host_versions_deposit_float32_markers_as_their_float64_values(
    version, periodic
):
    if not HOST.available(version):
        pytest.skip(f"no {version} build")
    positions, values, args = _case(periodic=periodic)
    field = np.full(args[2], 0.5)
    HOST.get(version)(positions, values, field, *args)
    # the arithmetic is float64 in both instances: the same as the converted markers
    np.testing.assert_allclose(
        field, _float64_field(positions, values, args), rtol=1e-13, atol=1e-13
    )


def test_markers_of_two_element_types_are_refused():
    positions, values, args = _case()
    with pytest.raises(TypeError):
        kernel(positions, values.astype(float), np.zeros(args[2]), *args)


@pytest.mark.parametrize("periodic", [0, 1])
def test_the_gpu_deposits_float32_markers_within_float32_round_off(periodic):
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA device")
    positions, values, args = _case(n=200_000, periodic=periodic)
    field = cupy.full(args[2], 0.5)
    kernel(
        cupy.asarray(positions),
        cupy.asarray(values),
        field,
        *args,
        shared_mem=8 * args[2],
        n_threads=(positions.size + 3) // 4,
    )
    expected = _float64_field(positions, values, args)
    # the cell and each block's grid in float: about 1e-7 of the node sums, times
    # the relative position (up to about num) in the fraction
    scale = np.abs(expected - 0.5).max()
    np.testing.assert_allclose(cupy.asnumpy(field), expected, atol=1e-5 * scale)


def test_scatter_block_keeps_float32_markers_for_the_1d_linear_deposit():
    positions, values, args = _case()
    grid = BlockGrid.from_geometry((args[0],), (args[1],), (args[2],))
    field = np.zeros((args[2], 1))
    LINEAR.scatter_block(positions[None], values[None], field, grid)
    np.testing.assert_allclose(
        field[:, 0] + 0.5, _float64_field(positions, values, args), rtol=1e-13
    )
    # a deposit with float64 positions and values stays float64
    quadratic = np.zeros((args[2], 1))
    QUADRATIC.scatter_block(positions[None], values[None], quadratic, grid)
    assert quadratic.sum() == pytest.approx(float(values[np.isfinite(positions)].sum()))
