"""The Metal deposit_nodes on float32 points against the CPU version. Skipped without Metal."""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest

from patchwork import AMRHierarchy
from patchwork.spaces.nodes import CompositeNodes
from patchwork.tests.unit.test_kernels import _meshes, _points

pytestmark = pytest.mark.skipif(
    not xp.kernels.metal_available(), reason="MLX with a Metal GPU is not available"
)

from patchwork.kernels.deposit_nodes.deposit_nodes_metal import (  # noqa: E402
    SHARED_NODES,
    deposit_nodes,
)


def _float32_points(mesh, random_only):
    """The test points rounded to float32; ``random_only``: the random ones only.

    Points on a lattice line are found in the cell on either side of it, as float32
    rounding puts them.
    """
    points = np.stack(_points(mesh)).astype(np.float32)
    if random_only:
        points = np.ascontiguousarray(points[:, :600])
    return points


def _both(mesh, points):
    nodes = CompositeNodes(mesh)
    charges = np.random.default_rng(5).normal(size=points.shape[1])
    maps = nodes._deposit_maps(on_device=False)
    results = []
    for kernel, rows in (
        (None, np.ascontiguousarray(points, dtype=float)),
        (deposit_nodes, points),
    ):
        patches = np.full(points.shape[1], -2, dtype=np.int64)
        charge = np.zeros(nodes.num_nodes)
        if kernel is None:
            from patchwork.kernels.deposit_nodes import kernel as cpu

            cpu(rows, charges, *maps, patches, charge)
        else:
            kernel(rows, charges.astype(np.float32), *maps, patches, charge)
        results.append((charge, patches))
    return results, charges


@pytest.mark.parametrize("name", ["nested", "periodic", "ell"])
def test_the_gpu_deposit_is_the_cpu_one(name):
    (cpu, gpu), charges = _both(_meshes()[name], _float32_points(_meshes()[name], True))
    np.testing.assert_array_equal(gpu[1], cpu[1])
    scale = np.abs(cpu[0]).max()
    np.testing.assert_allclose(gpu[0] / scale, cpu[0] / scale, rtol=0, atol=1e-5)


@pytest.mark.parametrize("name", ["nested", "periodic", "ell"])
def test_points_on_the_lines_keep_their_charge(name):
    """Lines, faces and NaN: what the CPU deposits, the GPU deposits, to float32 rounding."""
    (cpu, gpu), charges = _both(
        _meshes()[name], _float32_points(_meshes()[name], False)
    )
    assert abs(gpu[0].sum() - cpu[0].sum()) < 1e-5 * np.abs(charges).sum()
    # outside the domain on both, or found on both
    np.testing.assert_array_equal(gpu[1] < 0, cpu[1] < 0)


def test_a_mesh_beyond_the_threadgroup_memory():
    mesh = AMRHierarchy(base_shape=(64, 64), bounds=((0.0, 1.0), (0.0, 1.0)))
    mesh.add_patch(level=1, box=((16, 112), (16, 112)))
    assert CompositeNodes(mesh).num_nodes > SHARED_NODES
    points = np.random.default_rng(1).random((2, 50000)).astype(np.float32)
    (cpu, gpu), _ = _both(mesh, points)
    np.testing.assert_array_equal(gpu[1], cpu[1])
    scale = np.abs(cpu[0]).max()
    np.testing.assert_allclose(gpu[0] / scale, cpu[0] / scale, rtol=0, atol=1e-5)


def test_no_points_deposit_nothing():
    mesh = _meshes()["nested"]
    nodes = CompositeNodes(mesh)
    charge = np.zeros(nodes.num_nodes)
    found = np.zeros(0, dtype=np.int64)
    deposit_nodes(
        np.zeros((2, 0), dtype=np.float32),
        np.zeros(0, dtype=np.float32),
        *nodes._deposit_maps(on_device=False),
        found,
        charge,
    )
    assert not charge.any()


def test_composite_nodes_take_the_gpu_for_float32_points(monkeypatch):
    from patchwork.kernels.deposit_nodes import deposit_nodes_metal

    monkeypatch.setattr(deposit_nodes_metal, "MIN_POINTS", 10)
    mesh = _meshes()["nested"]
    nodes = CompositeNodes(mesh)
    points = _float32_points(mesh, True)
    charges = np.random.default_rng(2).normal(size=points.shape[1])
    expected_patches = np.empty(points.shape[1], dtype=np.int64)
    expected = nodes.deposit(points.astype(float), charges, patches=expected_patches)
    patches = np.empty(points.shape[1], dtype=np.int64)
    try:
        xp.kernels.use_metal()
        got = nodes.deposit(points, charges.astype(np.float32), patches=patches)
        # a store with room to spare: only the first points
        wide = np.zeros((2, points.shape[1] + 10), dtype=np.float32)
        wide[:, : points.shape[1]] = points
        again = nodes.deposit(wide, charges.astype(np.float32))
    finally:
        xp.kernels.use_metal(False)
    np.testing.assert_array_equal(patches, expected_patches)
    scale = np.abs(expected).max()
    np.testing.assert_allclose(got / scale, expected / scale, rtol=0, atol=1e-5)
    np.testing.assert_allclose(again / scale, expected / scale, rtol=0, atol=1e-5)
    with pytest.raises(ValueError, match="charges"):
        try:
            xp.kernels.use_metal()
            nodes.deposit(points[:, :3], charges.astype(np.float32))
        finally:
            xp.kernels.use_metal(False)


def test_few_points_stay_on_the_cpu(monkeypatch):
    from patchwork.kernels.deposit_nodes import deposit_nodes_metal

    monkeypatch.setattr(
        deposit_nodes_metal,
        "deposit_nodes",
        lambda *args: pytest.fail("a launch for fewer than MIN_POINTS points"),
    )
    mesh = _meshes()["nested"]
    nodes = CompositeNodes(mesh)
    points = _float32_points(mesh, True)
    charges = np.random.default_rng(2).normal(size=points.shape[1])
    expected = nodes.deposit(points.astype(float), charges)
    try:
        xp.kernels.use_metal()
        got = nodes.deposit(points, charges.astype(np.float32))
    finally:
        xp.kernels.use_metal(False)
    np.testing.assert_allclose(
        got, expected, rtol=0, atol=1e-6 * np.abs(expected).max()
    )


def test_points_crowded_into_few_cells():
    """Many points in a few cells: the copies of the charge in threadgroup memory."""
    mesh = _meshes()["nested"]
    rng = np.random.default_rng(4)
    low, high = (
        np.array([b[0] for b in mesh.bounds]),
        np.array([b[1] for b in mesh.bounds]),
    )
    centres = low + (high - low) * rng.random((3, 2))
    points = centres[rng.integers(0, 3, 80_000)] + 1e-3 * rng.random((80_000, 2))
    (cpu, gpu), _ = _both(mesh, np.ascontiguousarray(points.T, dtype=np.float32))
    np.testing.assert_array_equal(gpu[1], cpu[1])
    scale = np.abs(cpu[0]).max()
    np.testing.assert_allclose(gpu[0] / scale, cpu[0] / scale, rtol=0, atol=1e-5)


def test_a_mesh_beyond_the_threadgroup_memory_stays_on_the_cpu(monkeypatch):
    from patchwork.kernels.deposit_nodes import deposit_nodes_metal

    monkeypatch.setattr(deposit_nodes_metal, "MIN_POINTS", 1)
    monkeypatch.setattr(
        deposit_nodes_metal,
        "deposit_nodes",
        lambda *args: pytest.fail("a launch for a mesh beyond SHARED_NODES"),
    )
    mesh = AMRHierarchy(base_shape=(64, 64), bounds=((0.0, 1.0), (0.0, 1.0)))
    mesh.add_patch(level=1, box=((16, 112), (16, 112)))
    nodes = CompositeNodes(mesh)
    assert nodes.num_nodes > SHARED_NODES
    points = np.random.default_rng(1).random((2, 1000)).astype(np.float32)
    try:
        xp.kernels.use_metal()
        charge = nodes.deposit(points, np.ones(1000, dtype=np.float32))
    finally:
        xp.kernels.use_metal(False)
    assert np.isclose(charge.sum(), 1000.0)
