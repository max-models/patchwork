"""The marker_count_2d kernel and the 2D marker_counts fast path."""

from __future__ import annotations

import math

import cunumpy as xp
import numpy as np
import pytest
from maybempi import MPI

from patchwork import AMRHierarchy, marker_counts
from patchwork.kernels.marker_count_2d import kernel
from patchwork.kernels.marker_count_2d.marker_count_2d_numpy import marker_count_2d
from patchwork.mesh import regrid as regrid_module

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()


def _points(rng: np.random.Generator, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Points over and around the unit square, with the edges and non-finite values."""
    x = rng.uniform(-0.2, 1.2, count)
    y = rng.uniform(-0.2, 1.2, count)
    edges = np.array(
        [0.0, 1.0, 0.0, 1.0, 0.5, 0.5, 0.25, 0.75, -0.1, 1.1, np.nan, np.inf, -np.inf]
    )
    return np.concatenate((x, edges)), np.concatenate((y, edges[::-1]))


def _count(grid: tuple[int, int], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The definition, point by point, of the grid counts."""
    nx, ny = grid
    result = np.zeros((nx, ny))
    for px, py in zip(x, y, strict=True):
        if 0.0 <= px <= 1.0 and 0.0 <= py <= 1.0:
            ix = min(math.floor(px * nx), nx - 1)
            iy = min(math.floor(py * ny), ny - 1)
            result[ix, iy] += 1.0
    return result


@pytest.mark.parametrize("grid", [(8, 8), (6, 9), (1, 1)])
def test_marker_count_versions_agree_on_a_uniform_grid(grid: tuple[int, int]) -> None:
    """The C++ kernel, the NumPy kernel and the definition count alike."""
    rng = np.random.default_rng(sum(grid))
    x, y = _points(rng, 300)
    nx, ny = grid
    expected = _count(grid, x, y)
    reference = np.zeros((nx, ny))
    marker_count_2d(
        x, y, 0.0, 1.0, 0.0, 1.0, 1.0 / nx, 1.0 / ny, nx, ny, reference.ravel()
    )
    np.testing.assert_array_equal(reference, expected)
    if kernel.host_kernel.kernel.available("cpp"):
        counts = np.zeros((nx, ny))
        with xp.kernels.use_host_kernel_implementation("cpp"):
            assert kernel.selected() == "cpp"
            kernel(x, y, 0.0, 1.0, 0.0, 1.0, 1.0 / nx, 1.0 / ny, nx, ny, counts.ravel())
        np.testing.assert_array_equal(counts, expected)
    else:
        pytest.skip("no C++ compiler")


@pytest.mark.parametrize("ratio", [2, 3, (2, 3), [2, 3]])
@pytest.mark.parametrize("periodic", [(False, False), (True, False)])
@pytest.mark.parametrize("implementation", ["numpy", None])
def test_marker_counts_match_the_reference_histogram(
    ratio, periodic, implementation
) -> None:
    """The fast 2D counts equal histogramdd of the (wrapped) points on every level."""
    mesh = AMRHierarchy(base_shape=(8, 6), refinement_ratio=ratio, periodic=periodic)
    rng = np.random.default_rng(11)
    x, y = _points(rng, 500)
    mine = slice(WORLD.Get_rank(), None, SIZE)
    with xp.kernels.use_host_kernel_implementation(implementation):
        counts = marker_counts(mesh, x[mine], y[mine], levels=3)
    expected_points = np.stack((x.copy(), y.copy()))
    mesh.wrap(expected_points)
    for level, found in counts.items():
        edges = [mesh.node_positions(level, axis) for axis in range(2)]
        expected, _ = np.histogramdd(expected_points.T, bins=edges)
        np.testing.assert_array_equal(found, expected)
    assert sum(found.sum() for found in counts.values()) > 0


def test_marker_counts_fall_back_to_histogramdd(monkeypatch) -> None:
    """Without the fast path the counts are the same."""
    mesh = AMRHierarchy(base_shape=(8, 8), refinement_ratio=3)
    rng = np.random.default_rng(3)
    x, y = _points(rng, 200)
    mine = slice(WORLD.Get_rank(), None, SIZE)
    fast = marker_counts(mesh, x[mine], y[mine], levels=2)
    monkeypatch.setattr(
        regrid_module, "_count_markers_uniform", lambda hierarchy, points, level: None
    )
    slow = marker_counts(mesh, x[mine], y[mine], levels=2)
    for level in fast:
        np.testing.assert_array_equal(fast[level], slow[level])
