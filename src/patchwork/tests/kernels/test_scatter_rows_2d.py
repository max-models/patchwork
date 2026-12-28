"""scatter_rows_2d (C, Pyccel, NumPy) against scatter_linear_2d, and LINEAR's choice of it."""

from __future__ import annotations

import textwrap

import numpy as np
import pytest

from patchwork import LINEAR, BlockGrid
from patchwork.kernels.catalog import KERNELS
from patchwork.kernels.scatter_rows_2d import kernel as scatter_rows_2d
from patchwork.tests.kernels._serial import run_serial_python

SHAPE = (7, 6)


def _case(periodic, n=30000, seed=0):
    rng = np.random.default_rng(seed)
    lower, spacing = np.array([0.0, -1.0]), np.array([0.25, 0.5])
    cells = np.array(SHAPE) - 1 + np.array(periodic)
    upper = lower + spacing * cells
    # inside, outside, more than a period away, and on the upper faces
    positions = rng.uniform(lower - 2.0 * spacing * cells, upper + 0.3, (n, 2)).T.copy()
    positions[:, : n // 2] = rng.uniform(lower, upper, (n // 2, 2)).T
    positions[:, :10] = upper[:, None]
    values = rng.normal(size=n)
    values[::7] = 0.0
    positions[:, 7] = np.nan  # a zero value deposits nothing, whatever its position
    geometry = (*lower, *spacing, *SHAPE, *(int(p) for p in periodic))
    return positions, values, geometry


def _reference(positions, values, geometry):
    field = np.full((*SHAPE, 1), 0.5)
    KERNELS["scatter_linear_2d"](positions, values.reshape(1, -1), field, *geometry)
    return field.reshape(-1)


@pytest.mark.slow
@pytest.mark.parametrize("implementation", ["cpp", "pyccel", "numpy"])
@pytest.mark.parametrize("periodic", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_every_version_matches_scatter_linear_2d(implementation, periodic):
    host = scatter_rows_2d.host_kernel.kernel
    if not host.available(implementation):
        pytest.skip(f"no {implementation} version: {host.errors.get(implementation)}")
    positions, values, geometry = _case(periodic)
    expected = _reference(positions, values, geometry)
    field = np.full(int(np.prod(SHAPE)), 0.5)
    host.get(implementation)(*positions, values, field, *geometry)
    np.testing.assert_allclose(field, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("components", [1, 2])
def test_linear_takes_the_rows_kernel_and_agrees(components):
    grid = BlockGrid.from_geometry((0.0, -1.0), (0.25, 0.5), SHAPE, (0, 1))
    positions, values, _ = _case((0, 1))
    storage = np.zeros((2, positions.shape[1] + 50))
    storage[:, : positions.shape[1]] = positions  # strided rows, as a marker store's
    stacked = np.stack([values * (c + 1) for c in range(components)])
    field = np.zeros((*SHAPE, components))
    LINEAR.scatter_block(storage[:, : positions.shape[1]], stacked, field, grid)
    for c in range(components):
        expected = _reference(positions, stacked[c], grid.geometry)
        np.testing.assert_allclose(
            field[..., c].reshape(-1), expected - 0.5, rtol=1e-12, atol=1e-12
        )


@pytest.mark.skipif(
    not scatter_rows_2d.host_kernel.kernel.available("cpp"), reason="no C++ compiler"
)
def test_the_cpp_version_on_several_threads():
    code = textwrap.dedent(
        """
        import numpy as np
        from patchwork.tests.kernels.test_scatter_rows_2d import _case, _reference
        from patchwork.kernels.scatter_rows_2d import kernel
        positions, values, geometry = _case((1, 1), n=60000)
        expected = _reference(positions, values, geometry)
        field = np.full(expected.shape, 0.5)
        kernel.host_kernel.kernel.get("cpp")(*positions, values, field, *geometry)
        np.testing.assert_allclose(field, expected, rtol=1e-12, atol=1e-12)
        """
    )
    result = run_serial_python(code, env={"OMP_NUM_THREADS": "3"})
    assert result.returncode == 0, result.stderr
