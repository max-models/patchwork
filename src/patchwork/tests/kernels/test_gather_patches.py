"""The gather_patches kernels: the transpose of scatter_patches and their edges.

The synthetic patches, gap and other-rank cells are the same as in
``test_scatter_patches.py``. Every version must agree, gather zero outside and
in gaps, set ``status`` on another rank's cell, and satisfy the adjoint identity
``q . gather(field) == scatter(q) . field`` to round-off.
"""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest
from cunumpy import kernel_testing

from patchwork.kernels.catalog import KERNELS

EMULATOR = pytest.mark.skipif(
    kernel_testing.emulation_compiler() is None, reason="no C++ compiler"
)
VERSIONS = ["cpp", "numpy", "pyccel"]


def _case(ndim: int, periodic: tuple[bool, ...] = ()) -> dict:
    """A small domain split over two patches, a gap and another rank's cells."""
    periodic = tuple(periodic) + (False,) * (ndim - len(periodic))
    cells = np.array((8, 6, 4)[:ndim], dtype=np.int64)
    boxes = [(0, 2), (4, 8)]
    patches = []
    for lo, hi in boxes:
        box = [(lo, hi)] + [(0, int(cells[a])) for a in range(1, ndim)]
        patch_cells = [hi - lo] + [int(cells[a]) for a in range(1, ndim)]
        shape = tuple(c + 2 for c in patch_cells)
        strides = np.array(
            [int(np.prod(shape[a + 1 :])) for a in range(ndim)], dtype=np.int64
        )
        origin = np.array([box[a][0] - 1 for a in range(ndim)], dtype=np.int64)
        patches.append((box, shape, strides, origin))
    field = np.zeros(sum(int(np.prod(p[1])) for p in patches))
    patch_base = np.zeros(len(patches), dtype=np.int64)
    patch_strides = np.zeros((len(patches), ndim), dtype=np.int64)
    patch_shift = np.zeros(len(patches), dtype=np.int64)
    patch_inv_span = np.ones(len(patches))
    offset = 0
    for index, (_box, shape, strides, origin) in enumerate(patches):
        patch_strides[index] = strides
        patch_base[index] = offset - int((origin * strides).sum())
        patch_shift[index] = 0
        patch_inv_span[index] = 1.0
        offset += int(np.prod(shape))
    patch_map = np.full(tuple(int(c) for c in cells), -1, dtype=np.int32)
    for index, (box, _, _, _) in enumerate(patches):
        sl = tuple(slice(lo, hi) for lo, hi in box)
        patch_map[sl] = index
    sl = (slice(2, 3),) + tuple(slice(None) for _ in range(ndim - 1))
    patch_map[sl] = -2
    spacing = np.concatenate([1.0 / cells, 1.0 * cells])  # and the inverses
    return {
        "ndim": ndim,
        "cells": cells,
        "periodic": np.array([int(p) for p in periodic], dtype=np.int64),
        "origin": np.repeat([0.0, 1.0], ndim),  # the lower and the upper bounds
        "spacing": spacing,
        "patch_map": patch_map,
        "patch_map_flat": np.ascontiguousarray(patch_map).reshape(-1),
        "map_shift": 0,
        "patch_base": patch_base,
        "patch_strides": patch_strides,
        "patch_shift": patch_shift.astype(np.int32),
        "patch_inv_span": patch_inv_span,
        "field": field,
    }


def _markers(case: dict, n: int = 500, dtype: type = float, seed: int = 1):
    rng = np.random.default_rng(seed)
    ndim = case["ndim"]
    cells = case["cells"]
    spacing = case["spacing"]
    points = rng.random((n, ndim)) * cells + 0.37
    walls = np.array(
        [2.0, 3.0, 4.0, 0.0, float(cells[0]), -0.2, float(cells[0]) + 0.2, np.nan]
    )
    count = min(n, walls.size)
    points[:count, 0] = walls[:count]
    if case["periodic"].any() and n > count + 3:
        points[count : count + 3, 0] = [cells[0] + 0.25, -0.25, 0.0]
    points = points.T * spacing[: case["ndim"], None]
    values = rng.normal(size=n)
    values[::11] = 0.0
    values[1::17] = -2.0
    return np.ascontiguousarray(points, dtype=dtype), np.ascontiguousarray(
        values, dtype=dtype
    )


def _gather_args(case: dict, points: np.ndarray, field: np.ndarray | None = None):
    field = case["field"].copy() if field is None else field
    return (
        points,
        case["origin"],
        case["spacing"],
        case["cells"],
        case["periodic"],
        case["map_shift"],
        case["patch_map_flat"],
        case["patch_base"],
        case["patch_strides"],
        case["patch_shift"],
        case["patch_inv_span"],
        field,
        np.zeros(points.shape[1], dtype=float),
        np.zeros(1, dtype=np.int64),
    )


def _scatter_args(case: dict, points: np.ndarray, values: np.ndarray):
    return (
        points,
        values,
        case["origin"],
        case["spacing"],
        case["cells"],
        case["periodic"],
        case["map_shift"],
        case["patch_map_flat"],
        case["patch_base"],
        case["patch_strides"],
        case["patch_shift"],
        case["patch_inv_span"],
        np.zeros(case["field"].size),
        np.zeros(1, dtype=np.int64),
    )


def _run(name: str, version: str, args: tuple):
    if version == "cuda":
        kernel = KERNELS[name].cuda_kernel
        instance = kernel.kernel_for(*args)
        kernel_testing.emulate_cuda_kernel(
            instance, *args, n_threads=int(args[12].size)
        )
        return
    host = KERNELS[name].host_kernel.kernel
    if not host.available(version):
        pytest.skip(f"no {version} version: {host.errors.get(version)}")
    host.get(version)(*args)


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("periodic", [(), (True,)])
def test_every_version_agrees_and_is_the_transpose(ndim, periodic):
    case = _case(ndim, periodic)
    rng = np.random.default_rng(9)
    case["field"] = rng.normal(size=case["field"].size)
    points, charges = _markers(case)
    name = f"gather_patches_{ndim}d"
    expected = None
    for version in VERSIONS:
        args = _gather_args(case, points)
        field_before = args[11].copy()
        _run(name, version, args)
        np.testing.assert_array_equal(args[11], field_before)
        if expected is None:
            expected = args
            continue
        np.testing.assert_allclose(args[12], expected[12], rtol=1e-12, atol=1e-12)
        assert np.array_equal(args[13], expected[13])

    # the adjoint identity: q . gather(field) = scatter(q) . field
    scatter_name = f"scatter_patches_{ndim}d"
    scattered = _scatter_args(case, points, charges)
    _run(scatter_name, "cpp", scattered)
    left = float(np.dot(charges, expected[12]))
    right = float(np.dot(scattered[12], case["field"]))
    assert left == pytest.approx(right, rel=1e-12, abs=1e-12)
    assert expected[13][0] == 1  # the marker in the -2 cell


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_marker_dtypes_and_array_layouts(ndim, dtype):
    case = _case(ndim, (True,))
    rng = np.random.default_rng(3)
    case["field"] = rng.normal(size=case["field"].size)
    points, _ = _markers(case, n=80, dtype=dtype)
    name = f"gather_patches_{ndim}d"
    expected = _gather_args(case, points)
    _run(name, "cpp", expected)
    # Fortran order and strided marker columns take the NumPy fallback
    padded = np.zeros((ndim, points.shape[1] + 3), dtype=dtype)
    padded[:, : points.shape[1]] = points
    args = _gather_args(case, padded[:, : points.shape[1]])
    with xp.kernels.use_host_kernel_implementation("numpy"):
        KERNELS[name](*args)
    np.testing.assert_allclose(args[12], expected[12], rtol=1e-12, atol=1e-12)
    for_order = np.asfortranarray(points)
    args = _gather_args(case, for_order)
    with xp.kernels.use_host_kernel_implementation("numpy"):
        KERNELS[name](*args)
    np.testing.assert_allclose(args[12], expected[12], rtol=1e-12, atol=1e-12)


def test_empty_and_single_marker():
    for ndim in (1, 2, 3):
        case = _case(ndim)
        case["field"] = np.arange(case["field"].size, dtype=float)
        name = f"gather_patches_{ndim}d"
        empty = _gather_args(case, np.empty((ndim, 0)))
        _run(name, "cpp", empty)
        assert empty[12].size == 0 and empty[13][0] == 0
        # put the single marker inside patch 0 on every axis
        point = np.array([[0.37], [0.37], [0.37]][:ndim])
        point *= case["spacing"][:ndim, None]
        expected = _gather_args(case, point)
        _run(name, "cpp", expected)
        assert np.isfinite(expected[12][0])
        args = _gather_args(case, empty[0])
        _run(name, "numpy", args)
        assert args[12].size == 0 and args[13][0] == 0
        for version in VERSIONS[1:]:
            args = _gather_args(case, point)
            _run(name, version, args)
            np.testing.assert_allclose(args[12], expected[12], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_subnormal_and_huge_periodic_positions(ndim):
    name = f"gather_patches_{ndim}d"
    case = _case(ndim, (True,))
    case["field"] = np.arange(1.0, case["field"].size + 1.0)
    small = np.nextafter(0.0, 1.0)
    versions = list(VERSIONS)
    if kernel_testing.emulation_compiler() is not None:
        versions.append("cuda")
    spacing = case["spacing"]
    for x in (-small, -2.0 * small, -1e-16, 0.0, 1e100, 1e300, -1e300, np.nan, np.inf):
        cells = [x] + [0.37] * (ndim - 1)
        points = np.ascontiguousarray(
            np.array(cells)[:, None] * spacing[:ndim, None], dtype=float
        )
        expected = _gather_args(case, points)
        _run(name, "cpp", expected)
        assert np.isfinite(expected[12][0])
        if x in (np.nan, np.inf):
            assert expected[12][0] == 0.0
        for version in versions[1:]:
            args = _gather_args(case, points)
            _run(name, version, args)
            np.testing.assert_allclose(args[12], expected[12], rtol=1e-12, atol=1e-12)


@EMULATOR
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cuda_emulation_agrees_with_cpp(ndim, dtype):
    case = _case(ndim)
    rng = np.random.default_rng(5)
    case["field"] = rng.normal(size=case["field"].size)
    points, _ = _markers(case, n=200, dtype=dtype)
    name = f"gather_patches_{ndim}d"
    expected = _gather_args(case, points)
    _run(name, "cpp", expected)
    actual = _gather_args(case, points)
    _run(name, "cuda", actual)
    np.testing.assert_allclose(actual[12], expected[12], rtol=1e-12, atol=1e-12)
    assert (actual[13][0] > 0) == (expected[13][0] > 0)


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_gpu_gather_matches_the_host(ndim, dtype):
    cupy = pytest.importorskip("cupy")
    if "fake" in cupy.__version__:
        pytest.skip("cunumpy's fake CuPy cannot compile CUDA kernels")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA device")
    case = _case(ndim, (True,))
    case["field"] = np.random.default_rng(9).normal(size=case["field"].size)
    points, _ = _markers(case, dtype=dtype)
    name = f"gather_patches_{ndim}d"
    expected = _gather_args(case, points)
    _run(name, "cpp", expected)
    args = _gather_args(case, points)
    device = tuple(cupy.asarray(a) if isinstance(a, np.ndarray) else a for a in args)
    with xp.kernels.use_device_kernel_implementation("cuda"):
        KERNELS[name](*device)
    cupy.cuda.Stream.null.synchronize()
    field_before = args[11]
    np.testing.assert_array_equal(cupy.asnumpy(device[11]), field_before)
    tolerance = 1e-5 if dtype is np.float32 else 1e-14
    np.testing.assert_allclose(
        cupy.asnumpy(device[12]), expected[12], rtol=tolerance, atol=tolerance
    )
    assert bool(cupy.asnumpy(device[13])[0]) == bool(expected[13][0])
