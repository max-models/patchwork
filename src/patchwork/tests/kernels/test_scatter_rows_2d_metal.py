"""The Metal scatter_rows_2d on float32 markers against scatter_linear_2d. Skipped without Metal."""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest

from patchwork.kernels.catalog import KERNELS

pytestmark = pytest.mark.skipif(
    not xp.kernels.metal_available(), reason="MLX with a Metal GPU is not available"
)

from patchwork.kernels.scatter_rows_2d.scatter_rows_2d_metal import (  # noqa: E402
    SHARED_NODES,
    scatter_rows_2d,
)


def _case(shape, periodic, n, seed=0):
    rng = np.random.default_rng(seed)
    lower, spacing = np.array([0.0, -1.0]), np.array([0.25, 0.5])
    cells = np.array(shape) - 1 + np.array(periodic)
    upper = lower + spacing * cells
    # inside, outside and more than a period away
    positions = rng.uniform(lower - 2.0 * spacing * cells, upper + 0.3, (n, 2)).T
    positions[:, : n // 2] = rng.uniform(lower, upper, (n // 2, 2)).T
    positions = positions.astype(np.float32)
    values = rng.normal(size=n)
    values[::7] = 0.0
    positions[:, 7] = np.nan  # a zero value deposits nothing, whatever its position
    geometry = (*lower, *spacing, *shape, *(int(p) for p in periodic))
    return positions, values, geometry


@pytest.mark.parametrize("periodic", [(0, 0), (0, 1), (1, 0), (1, 1)])
@pytest.mark.parametrize("shape", [(7, 6), (65, 65), (101, 91)])
def test_the_gpu_deposit_matches_scatter_linear_2d(shape, periodic):
    assert (101 * 91 > SHARED_NODES) and (65 * 65 <= SHARED_NODES)
    positions, values, geometry = _case(shape, periodic, n=60000)
    expected = np.full((*shape, 1), 0.5)
    KERNELS["scatter_linear_2d"](
        np.ascontiguousarray(positions, dtype=float),
        values.reshape(1, -1),
        expected,
        *geometry,
    )
    field = np.full(int(np.prod(shape)), 0.5)
    scatter_rows_2d(*positions, values.astype(np.float32), field, *geometry)
    # float32 weights and sums: the corner of a bounded grid, where the markers beyond
    # it are clamped, sums thousands of charges, about 1e-5 of the largest node's charge
    scale = np.abs(expected).max()
    np.testing.assert_allclose(field / scale, expected.reshape(-1) / scale, atol=5e-5)
    # the total charge, to float32 rounding of the charges deposited
    assert abs(field.sum() - expected.sum()) < 1e-6 * np.abs(values).sum()


def test_no_markers_deposit_nothing():
    field = np.ones(6)
    empty = np.zeros(0, dtype=np.float32)
    scatter_rows_2d(empty, empty, empty, field, 0.0, 0.0, 1.0, 1.0, 3, 2, 0, 0)
    assert (field == 1.0).all()


def test_linear_takes_the_metal_deposit_for_float32_markers(monkeypatch):
    from patchwork import LINEAR, BlockGrid
    from patchwork.kernels.scatter_rows_2d import scatter_rows_2d_metal

    calls = []
    monkeypatch.setattr(scatter_rows_2d_metal, "MIN_MARKERS", 1000)
    original = scatter_rows_2d_metal.scatter_rows_2d
    monkeypatch.setattr(
        scatter_rows_2d_metal,
        "scatter_rows_2d",
        lambda *args: calls.append(1) or original(*args),
    )
    shape = (65, 65)
    grid = BlockGrid.from_geometry((0.0, -1.0), (0.25, 0.5), shape, (0, 1))
    positions, values, geometry = _case(shape, (0, 1), n=20000)
    expected = np.zeros((*shape, 1))
    LINEAR.scatter_block(positions, values[None], expected, grid)
    field = np.zeros((*shape, 1))
    try:
        xp.kernels.use_metal()
        LINEAR.scatter_block(positions, values[None], field, grid)
    finally:
        xp.kernels.use_metal(False)
    assert calls == [1]
    np.testing.assert_allclose(field, expected, atol=1e-5 * np.abs(expected).max())


def test_few_markers_stay_on_the_cpu(monkeypatch):
    from patchwork import LINEAR, BlockGrid
    from patchwork.kernels.scatter_rows_2d import scatter_rows_2d_metal

    monkeypatch.setattr(
        scatter_rows_2d_metal,
        "scatter_rows_2d",
        lambda *args: pytest.fail("a launch for fewer than MIN_MARKERS markers"),
    )
    shape = (7, 6)
    grid = BlockGrid.from_geometry((0.0, -1.0), (0.25, 0.5), shape, (0, 1))
    positions, values, _ = _case(shape, (0, 1), n=1000)
    expected = np.zeros((*shape, 1))
    LINEAR.scatter_block(positions.astype(float), values[None], expected, grid)
    field = np.zeros((*shape, 1))
    try:
        xp.kernels.use_metal()
        LINEAR.scatter_block(positions, values[None].astype(np.float32), field, grid)
    finally:
        xp.kernels.use_metal(False)
    np.testing.assert_allclose(field, expected, atol=1e-6 * np.abs(expected).max())


@pytest.mark.parametrize("ordered", [False, True])
def test_markers_crowded_into_few_cells(ordered):
    """Many markers in a few cells, shuffled or sorted by cell: the copies of the grid."""
    shape = (65, 17)
    rng = np.random.default_rng(3)
    cells = rng.integers(0, 4, 100_000)
    positions = np.stack([cells + rng.random(cells.size), 2.0 + rng.random(cells.size)])
    if ordered:
        positions = positions[:, np.argsort(cells, kind="stable")]
    positions = np.ascontiguousarray(positions, dtype=np.float32)
    values = rng.random(cells.size)
    geometry = (0.0, 0.0, 1.0, 1.0, *shape, 0, 1)
    expected = np.zeros((*shape, 1))
    KERNELS["scatter_linear_2d"](
        positions.astype(float), values.reshape(1, -1), expected, *geometry
    )
    field = np.zeros(int(np.prod(shape)))
    scatter_rows_2d(*positions, values.astype(np.float32), field, *geometry)
    scale = np.abs(expected).max()
    np.testing.assert_allclose(field / scale, expected.reshape(-1) / scale, atol=1e-5)


def test_a_grid_beyond_the_threadgroup_memory_stays_on_the_cpu(monkeypatch):
    from patchwork import LINEAR, BlockGrid
    from patchwork.kernels.scatter_rows_2d import scatter_rows_2d_metal

    monkeypatch.setattr(scatter_rows_2d_metal, "MIN_MARKERS", 1)
    monkeypatch.setattr(
        scatter_rows_2d_metal,
        "scatter_rows_2d",
        lambda *args: pytest.fail("a launch for a grid beyond SHARED_NODES"),
    )
    shape = (101, 91)
    grid = BlockGrid.from_geometry((0.0, -1.0), (0.25, 0.5), shape, (0, 1))
    positions, values, _ = _case(shape, (0, 1), n=1000)
    field = np.zeros((*shape, 1))
    try:
        xp.kernels.use_metal()
        LINEAR.scatter_block(positions, values[None].astype(np.float32), field, grid)
    finally:
        xp.kernels.use_metal(False)
    assert field.any()
