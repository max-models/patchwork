"""The compiled core-disc map kernel: C++, NumPy and emulated CUDA agree with the map."""

from __future__ import annotations

import shutil

import cunumpy as xp
import numpy as np
import pytest

from patchwork import CoreDiscMap, TokamakMap
from patchwork.kernels.core_disc_map.core_disc_map_numpy import core_disc_map


def points() -> np.ndarray:
    """Points of the core, each edge and quadrant, outside the square and non-finite."""
    rng = np.random.default_rng(4)
    grid = np.linspace(-0.1, 1.1, 25)
    u, v = np.meshgrid(grid, grid, indexing="ij")
    random = rng.uniform(-0.1, 1.1, size=(2, 400))
    edges = np.array(
        [
            [0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 0.0, 1.0, 0.5, 0.5],
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.5, 0.5, 0.0, 1.0],
        ]
    )
    return np.concatenate([np.stack([u.ravel(), v.ravel()]), random, edges], axis=1)


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs g++")
@pytest.mark.parametrize(
    ("core", "half_side", "radius"), [(1.0 / 3.0, 0.45, 1.0), (0.25, 0.6, 2.0)]
)
def test_the_cpp_kernel_agrees_with_the_numpy_one(core, half_side, radius) -> None:
    """F, DF and the derived quantities in the NumPy and C++ versions of the map."""
    mapping = CoreDiscMap(2, core=core, half_side=half_side, radius=radius)
    coordinates = points()
    logical = tuple(coordinates)
    with xp.kernels.use_host_kernel_implementation("numpy"):
        expected = mapping.physical(logical) + (
            mapping.jacobian(logical),
            mapping.det(logical),
            mapping.metric(logical),
        )
    with xp.kernels.use_host_kernel_implementation("cpp"):
        found = mapping.physical(logical) + (
            mapping.jacobian(logical),
            mapping.det(logical),
            mapping.metric(logical),
        )
    for one, two in zip(found, expected, strict=True):
        np.testing.assert_allclose(one, two, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs g++")
def test_the_cuda_kernel_agrees_with_the_numpy_one_when_emulated() -> None:
    """The CUDA version's arithmetic, run on the CPU one point per thread."""
    from cunumpy import kernel_testing

    from patchwork.kernels.core_disc_map import kernel

    if kernel_testing.emulation_compiler() is None:
        pytest.skip("needs a C++ compiler")
    coordinates = points()
    count = coordinates.shape[1]
    expected_values = np.empty((2, count))
    expected_jacobian = np.empty((4, count))
    core_disc_map(coordinates, expected_values, expected_jacobian, 1.0 / 3.0, 0.45, 1.0)
    values = np.empty((2, count))
    jacobian = np.empty((4, count))
    kernel_testing.emulate_cuda_kernel(
        kernel.cuda_kernel,
        coordinates,
        values,
        jacobian,
        1.0 / 3.0,
        0.45,
        1.0,
        n_threads=count,
    )
    np.testing.assert_allclose(values, expected_values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jacobian, expected_jacobian, rtol=1e-12, atol=1e-12)


def test_the_map_takes_scalars_and_broadcasts() -> None:
    """The kernel wrapper keeps the map's broadcasting for scalars and mixed shapes."""
    mapping = TokamakMap(2)
    alone = mapping.physical((0.5, 0.5))
    assert all(np.shape(value) == () for value in alone)
    grid = mapping.physical((np.array([0.2, 0.8]), 0.5))
    assert all(np.shape(value) == (2,) for value in grid)
    np.testing.assert_allclose(
        np.stack([mapping.physical((0.2, 0.5))[axis] for axis in range(2)]),
        np.array([value[0] for value in grid]),
        rtol=0,
        atol=1e-15,
    )
