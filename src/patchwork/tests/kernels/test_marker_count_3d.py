"""The marker_count_3d kernel and the 3D and 1D marker_counts fast paths."""

from __future__ import annotations

import math

import cunumpy as xp
import numpy as np
import pytest
from maybempi import MPI

from patchwork import AMRHierarchy, marker_counts
from patchwork.kernels.marker_count_3d import kernel
from patchwork.kernels.marker_count_3d.marker_count_3d_numpy import marker_count_3d
from patchwork.mesh import regrid as regrid_module

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()


def _points(rng: np.random.Generator, count: int) -> tuple[np.ndarray, ...]:
    """Points over and around the unit cube, with the edges and non-finite values."""
    arrays = [rng.uniform(-0.2, 1.2, count) for _ in range(3)]
    edges = np.array(
        [
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            1.0,
            0.5,
            0.5,
            0.5,
            0.25,
            1.0,
            0.75,
            -0.1,
            1.1,
            0.2,
            np.nan,
            np.inf,
            -np.inf,
        ]
    )
    return tuple(
        np.concatenate((array, edges[offset::3])) for offset, array in enumerate(arrays)
    )


def _count(grid: tuple[int, int, int], x: np.ndarray, y: np.ndarray, z: np.ndarray):
    """The definition, point by point, of the grid counts."""
    nx, ny, nz = grid
    result = np.zeros((nx, ny, nz))
    for px, py, pz in zip(x, y, z, strict=True):
        if 0.0 <= px <= 1.0 and 0.0 <= py <= 1.0 and 0.0 <= pz <= 1.0:
            ix = min(math.floor(px * nx), nx - 1)
            iy = min(math.floor(py * ny), ny - 1)
            iz = min(math.floor(pz * nz), nz - 1)
            result[ix, iy, iz] += 1.0
    return result


@pytest.mark.parametrize("grid", [(4, 5, 3), (1, 1, 1), (3, 7, 4)])
def test_marker_count_versions_agree_on_a_uniform_grid(
    grid: tuple[int, int, int],
) -> None:
    """The C++ kernel, the NumPy kernel and the definition count alike."""
    rng = np.random.default_rng(sum(grid))
    x, y, z = _points(rng, 300)
    nx, ny, nz = grid
    expected = _count(grid, x, y, z)
    scalar = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0 / nx, 1.0 / ny, 1.0 / nz, nx, ny, nz)
    reference = np.zeros((nx, ny, nz))
    marker_count_3d(x, y, z, *scalar, reference.ravel())
    np.testing.assert_array_equal(reference, expected)
    if kernel.host_kernel.kernel.available("cpp"):
        counts = np.zeros((nx, ny, nz))
        with xp.kernels.use_host_kernel_implementation("cpp"):
            assert kernel.selected() == "cpp"
            kernel(x, y, z, *scalar, counts.ravel())
        np.testing.assert_array_equal(counts, expected)
    else:
        pytest.skip("no C++ compiler")


def test_marker_count_3d_ignores_outside_points_and_handles_empty() -> None:
    """Points outside the cube and non-finite values are not counted; empty is zero."""
    grid = (3, 4, 2)
    scalar = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1 / 3, 1 / 4, 1 / 2, *grid)
    for points in (
        np.array([-0.1, 1.1, 0.5, np.nan, np.inf]),
        np.zeros(0),
    ):
        expected = _count(grid, points, points, points)
        reference = np.zeros(grid)
        marker_count_3d(points, points, points, *scalar, reference.ravel())
        np.testing.assert_array_equal(reference, expected)
        if kernel.host_kernel.kernel.available("cpp"):
            counts = np.zeros(grid)
            with xp.kernels.use_host_kernel_implementation("cpp"):
                kernel(points, points, points, *scalar, counts.ravel())
            np.testing.assert_array_equal(counts, expected)
        else:
            pytest.skip("no C++ compiler")


@pytest.mark.parametrize("ratio", [2, 3, (2, 3, 2), [2, 3]])
@pytest.mark.parametrize("periodic", [(False, False, False), (True, False, True)])
@pytest.mark.parametrize("implementation", ["numpy", None])
def test_marker_counts_match_the_reference_histogram(
    ratio, periodic, implementation
) -> None:
    """The fast 3D counts equal histogramdd of the (wrapped) points on every level."""
    mesh = AMRHierarchy(base_shape=(6, 4, 5), refinement_ratio=ratio, periodic=periodic)
    rng = np.random.default_rng(11)
    x, y, z = _points(rng, 500)
    mine = slice(WORLD.Get_rank(), None, SIZE)
    with xp.kernels.use_host_kernel_implementation(implementation):
        counts = marker_counts(mesh, x[mine], y[mine], z[mine], levels=3)
    expected_points = np.stack((x.copy(), y.copy(), z.copy()))
    mesh.wrap(expected_points)
    for level, found in counts.items():
        edges = [mesh.node_positions(level, axis) for axis in range(3)]
        expected, _ = np.histogramdd(expected_points.T, bins=edges)
        np.testing.assert_array_equal(found, expected)
    assert sum(found.sum() for found in counts.values()) > 0


@pytest.mark.parametrize("ratio", [2, 3])
@pytest.mark.parametrize("periodic", [(False,), (True,)])
def test_marker_counts_1d_match_the_reference_histogram(ratio, periodic) -> None:
    """The 1D fast path equals histogramdd of the (wrapped) points on every level."""
    mesh = AMRHierarchy(base_shape=(9,), refinement_ratio=ratio, periodic=periodic)
    rng = np.random.default_rng(5)
    x = rng.uniform(-0.2, 1.2, 500)
    mine = slice(WORLD.Get_rank(), None, SIZE)
    counts = marker_counts(mesh, x[mine], levels=3)
    expected_points = x.copy()[None, :]
    mesh.wrap(expected_points)
    for level, found in counts.items():
        edges = [mesh.node_positions(level, 0)]
        expected, _ = np.histogramdd(expected_points.T, bins=edges)
        np.testing.assert_array_equal(found, expected)
    assert sum(found.sum() for found in counts.values()) > 0


def test_marker_counts_fall_back_to_histogramdd(monkeypatch) -> None:
    """Without the fast path the 3D and 1D counts are the same."""
    rng = np.random.default_rng(3)
    mesh = AMRHierarchy(base_shape=(6, 5, 4), refinement_ratio=3)
    x, y, z = _points(rng, 200)
    mine = slice(WORLD.Get_rank(), None, SIZE)
    fast = marker_counts(mesh, x[mine], y[mine], z[mine], levels=2)
    monkeypatch.setattr(
        regrid_module, "_count_markers_uniform", lambda hierarchy, points, level: None
    )
    slow = marker_counts(mesh, x[mine], y[mine], z[mine], levels=2)
    for level in fast:
        np.testing.assert_array_equal(fast[level], slow[level])
    mesh_1d = AMRHierarchy(base_shape=(9,), refinement_ratio=3)
    x_1d = rng.uniform(-0.2, 1.2, 200)
    fast = marker_counts(mesh_1d, x_1d[mine], levels=2)
    slow = marker_counts(mesh_1d, x_1d[mine], levels=2)
    for level in fast:
        np.testing.assert_array_equal(fast[level], slow[level])
