"""The gather from composite nodes: exact for linear values, the same in C++ and NumPy."""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest

from patchwork import AMRHierarchy, CompositeNodes
from patchwork.kernels import gather_nodes, gather_nodes_3d

KERNELS = {2: gather_nodes.kernel, 3: gather_nodes_3d.kernel}


def _nodes(ndim: int, periodic: bool) -> CompositeNodes:
    """Two levels on a box with unequal sides, the finer patch away from the walls."""
    base = (8, 6, 4)[:ndim]
    mesh = AMRHierarchy(base_shape=base, periodic=(periodic,) + (False,) * (ndim - 1))
    mesh.add_patch(level=1, box=((4, 10), (4, 8), (2, 6))[:ndim])
    return CompositeNodes(mesh)


def _points(ndim: int) -> np.ndarray:
    """Random points, the corners of the box, and points that have no cell."""
    rng = np.random.default_rng(ndim)
    inside = rng.uniform(0.0, 1.0, (ndim, 500))
    corners = np.array(np.meshgrid(*[[0.0, 1.0]] * ndim)).reshape(ndim, -1)
    outside = np.full((ndim, 5), 0.5)
    outside[-1] = [-0.01, 1.01, np.nan, np.inf, -1e300]
    return np.concatenate([inside, corners, outside], axis=1)


def _gathered(version: str, nodes: CompositeNodes, points, values) -> np.ndarray:
    kernel = KERNELS[points.shape[0]]
    if not kernel.host_kernel.kernel.available(version):
        pytest.skip(f"no {version} version: the compiler is missing")
    *mesh, _ = nodes._deposit_maps(on_device=False)
    result = np.full(points.shape[1], np.nan)
    with xp.kernels.use_host_kernel_implementation(version):
        assert kernel.selected() == version
        kernel(points, *mesh, values, result)
    return result


@pytest.mark.parametrize("version", ["numpy", "pyccel"])
@pytest.mark.parametrize("ndim", [2, 3])
def test_linear_values_are_gathered_exactly(ndim: int, version: str) -> None:
    """Also at the walls and across the levels; zero for points outside the domain."""
    nodes, points = _nodes(ndim, periodic=False), _points(ndim)
    slope = np.array([2.0, -3.0, 0.5])[:ndim]
    values = 1.0 + np.asarray(nodes.coordinates).reshape(-1, ndim) @ slope
    expected = 1.0 + slope @ points[:, :-5]
    result = _gathered(version, nodes, points, values)
    np.testing.assert_allclose(result[:-5], expected, rtol=0, atol=1e-13)
    np.testing.assert_array_equal(result[-5:], 0.0)


@pytest.mark.parametrize("ndim", [2, 3])
def test_a_periodic_axis_wraps_and_the_versions_agree(ndim: int) -> None:
    nodes, points = _nodes(ndim, periodic=True), _points(ndim)
    values = np.random.default_rng(1).normal(size=nodes.num_nodes)
    result = _gathered("numpy", nodes, points, values)
    compiled = _gathered("pyccel", nodes, points, values)
    np.testing.assert_allclose(result, compiled, rtol=0, atol=1e-13)
    # one period further along the first axis
    points[0] -= 1.0
    moved = _gathered("numpy", nodes, points, values)
    np.testing.assert_allclose(moved, result, rtol=0, atol=1e-12)
    assert np.abs(result[:-5]).max() > 0.1
