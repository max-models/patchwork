"""scatter_rows_3d (C, Pyccel, NumPy) against scatter_linear_3d, and LINEAR's choice of it."""

from __future__ import annotations

import textwrap

import numpy as np
import pytest

from patchwork import LINEAR, BlockGrid
from patchwork.kernels.catalog import KERNELS
from patchwork.kernels.scatter_rows_3d import kernel as scatter_rows_3d
from patchwork.tests.kernels._serial import run_serial_python

SHAPE = (7, 6, 5)


def _case(periodic, n=30000, seed=0):
    rng = np.random.default_rng(seed)
    lower, spacing = np.array([0.0, -1.0, 2.0]), np.array([0.25, 0.5, 0.1])
    cells = np.array(SHAPE) - 1 + np.array(periodic)
    upper = lower + spacing * cells
    # inside, outside, more than a period away, and on the upper faces
    positions = rng.uniform(lower - 2.0 * spacing * cells, upper + 0.3, (n, 3)).T.copy()
    positions[:, : n // 2] = rng.uniform(lower, upper, (n // 2, 3)).T
    positions[:, :10] = upper[:, None]
    values = rng.normal(size=n)
    values[::7] = 0.0
    positions[:, 7] = np.nan  # a zero value deposits nothing, whatever its position
    geometry = (*lower, *spacing, *SHAPE, *(int(p) for p in periodic))
    return positions, values, geometry


def _reference(positions, values, geometry):
    field = np.full((int(np.prod(SHAPE)), 1), 0.5)
    KERNELS["scatter_linear_3d"](positions, values.reshape(1, -1), field, *geometry)
    return field[:, 0]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("implementation", ["c", "pyccel", "numpy"])
@pytest.mark.parametrize("periodic", [(0, 0, 0), (0, 1, 1), (1, 1, 1)])
def test_every_version_matches_scatter_linear_3d(implementation, periodic, dtype):
    # float32 markers: the arithmetic is float64, so the reference is the float64
    # deposit of the same (rounded) positions and values
    host = scatter_rows_3d.host_kernel.kernel
    if not host.available(implementation):
        pytest.skip(f"no {implementation} version: {host.errors.get(implementation)}")
    positions, values, geometry = _case(periodic)
    positions, values = positions.astype(dtype), values.astype(dtype)
    expected = _reference(positions.astype(float), values.astype(float), geometry)
    field = np.full(int(np.prod(SHAPE)), 0.5)
    host.get(implementation)(*positions, values, field, *geometry)
    np.testing.assert_allclose(field, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(
    not scatter_rows_3d.host_kernel.kernel.available("c"), reason="no C compiler"
)
def test_linear_gives_float32_markers_to_the_rows_kernel_as_they_are(monkeypatch):
    import patchwork.fields.weighting as weighting

    grid = BlockGrid.from_geometry((0.0, -1.0, 2.0), (0.25, 0.5, 0.1), SHAPE, (0, 1, 1))
    positions, values, _ = _case((0, 1, 1))
    positions, values = positions.astype(np.float32), values.astype(np.float32)
    seen = []
    kernel = weighting.scatter_rows_3d

    def spy(*args):
        seen.append(args[0].dtype)
        kernel(*args)

    spy.selected = kernel.selected
    monkeypatch.setattr(weighting, "scatter_rows_3d", spy)
    field = np.zeros((*SHAPE, 1))
    LINEAR.scatter_block(positions, values, field, grid)
    assert seen == [np.float32]
    expected = _reference(positions.astype(float), values.astype(float), grid.geometry)
    np.testing.assert_allclose(
        field.reshape(-1), expected - 0.5, rtol=1e-12, atol=1e-12
    )


def test_linear_takes_the_rows_kernel_and_agrees():
    grid = BlockGrid.from_geometry((0.0, -1.0, 2.0), (0.25, 0.5, 0.1), SHAPE, (0, 1, 1))
    positions, values, _ = _case((0, 1, 1))
    storage = np.zeros((3, positions.shape[1] + 50))
    storage[:, : positions.shape[1]] = positions  # strided rows, as a marker store's
    field = np.zeros((*SHAPE, 1))
    LINEAR.scatter_block(storage[:, : positions.shape[1]], values, field, grid)
    expected = _reference(positions, values, grid.geometry)
    np.testing.assert_allclose(
        field.reshape(-1), expected - 0.5, rtol=1e-12, atol=1e-12
    )


def _sorted_case(periodic, n=60000, seed=1):
    """Markers sorted by cell, many to a cell: long runs, and some out of order."""
    positions, values, geometry = _case(periodic, n=n, seed=seed)
    lower, spacing = np.array(geometry[:3]), np.array(geometry[3:6])
    cells = np.array(SHAPE) - 1 + np.array(periodic)
    rel = (positions.T - lower) / spacing
    # the kernel's cells: wrapped on a periodic axis, clamped on the others
    rel = np.where(np.array(periodic, bool), rel % cells, np.clip(rel, 0, cells - 1))
    cell = np.floor(rel)
    key = (cell[:, 0] * SHAPE[1] + cell[:, 1]) * SHAPE[2] + cell[:, 2]
    order = np.argsort(np.nan_to_num(key, nan=-1.0), kind="stable")
    order[n // 2 : n // 2 + 3000] = order[n // 2 : n // 2 + 3000][::-1]
    return positions[:, order].copy(), values[order].copy(), geometry


@pytest.mark.skipif(
    not scatter_rows_3d.host_kernel.kernel.available("c"), reason="no C compiler"
)
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("periodic", [(0, 0, 0), (0, 1, 1), (1, 1, 1)])
def test_the_c_version_on_markers_sorted_by_cell(periodic, threads, dtype):
    # the runs of one cell are summed before they reach the grid; a block of short
    # runs goes through the scalar version; zero values (NaN positions among them)
    # inside the runs
    code = textwrap.dedent(
        f"""
        import numpy as np
        from patchwork.tests.kernels.test_scatter_rows import _sorted_case, _reference
        from patchwork.kernels.scatter_rows_3d import kernel
        positions, values, geometry = _sorted_case({periodic!r})
        positions, values = positions.astype("{dtype}"), values.astype("{dtype}")
        expected = _reference(positions.astype(float), values.astype(float), geometry)
        field = np.full(expected.shape, 0.5)
        kernel.host_kernel.kernel.get("c")(*positions, values, field, *geometry)
        np.testing.assert_allclose(field, expected, rtol=1e-12, atol=1e-12)
        """
    )
    result = run_serial_python(code, env={"OMP_NUM_THREADS": str(threads)})
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(
    not scatter_rows_3d.host_kernel.kernel.available("c"), reason="no C compiler"
)
def test_the_c_version_on_several_threads():
    code = textwrap.dedent(
        """
        import numpy as np
        from patchwork.tests.kernels.test_scatter_rows import _case, _reference
        from patchwork.kernels.scatter_rows_3d import kernel
        positions, values, geometry = _case((0, 1, 1), n=60000)
        expected = _reference(positions, values, geometry)
        field = np.full(expected.shape, 0.5)
        kernel.host_kernel.kernel.get("c")(*positions, values, field, *geometry)
        np.testing.assert_allclose(field, expected, rtol=1e-12, atol=1e-12)
        """
    )
    result = run_serial_python(code, env={"OMP_NUM_THREADS": "3"})
    assert result.returncode == 0, result.stderr


def test_the_threaded_deposits_skip_nan_positions_of_zero_values():
    # the band scan of the threaded scatter_linear_2d/3d read every position: a NaN one
    # gave an undefined plane, a garbage band and NaN nodes (or a crash)
    code = textwrap.dedent(
        """
        import numpy as np
        from patchwork.kernels.catalog import KERNELS
        rng = np.random.default_rng(0)
        n = 40000
        for ndim, shape in ((2, (7, 6)), (3, (7, 6, 5))):
            positions = rng.uniform(-3.0, 9.0, (ndim, n))
            values = rng.normal(size=(1, n))
            positions[:, 5] = np.nan
            values[:, 5] = 0.0
            # the 2D kernel takes the grid (nx, ny, ncomp), the 3D one its rows
            field = np.zeros((*shape, 1) if ndim == 2 else (int(np.prod(shape)), 1))
            geometry = (*([0.0] * ndim), *([1.0] * ndim), *shape, *([1] * ndim))
            KERNELS[f"scatter_linear_{ndim}d"](positions, values, field, *geometry)
            assert np.isfinite(field).all()
            np.testing.assert_allclose(field.sum(), values.sum(), rtol=1e-12)
        """
    )
    result = run_serial_python(code, env={"OMP_NUM_THREADS": "3"})
    assert result.returncode == 0, result.stderr
