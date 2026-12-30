"""The spline patches kernels: the C++ and NumPy versions of degrees 2 and 3 agree.

The synthetic patches are two local blocks with a gap between them and cells owned by
another rank, their flat storage carrying a halo of two nodes like the hierarchies. A
marker gathers and deposits its B-spline stencil folded at the block's edge nodes; the
pair is the transpose.
"""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest

from patchwork.kernels.gather_patches_spline_1d import kernel as gather_1d
from patchwork.kernels.gather_patches_spline_2d import kernel as gather_2d
from patchwork.kernels.gather_patches_spline_3d import kernel as gather_3d
from patchwork.kernels.scatter_patches_spline_1d import kernel as scatter_1d
from patchwork.kernels.scatter_patches_spline_2d import kernel as scatter_2d
from patchwork.kernels.scatter_patches_spline_3d import kernel as scatter_3d

KERNELS = (scatter_1d, scatter_2d, scatter_3d, gather_1d, gather_2d, gather_3d)
HALO = 2


def _case(ndim: int, periodic: tuple[bool, ...] = ()) -> dict:
    periodic = tuple(periodic) + (False,) * (ndim - len(periodic))
    cells = np.array((8, 6, 4)[:ndim], dtype=np.int64)
    boxes = [(0, 2), (4, 8)]
    patches = []
    for lo, hi in boxes:
        box = [(lo, hi)] + [(0, int(cells[a])) for a in range(1, ndim)]
        nodes = tuple(hi - lo + 1 for lo, hi in box)  # the patch's own nodes
        shape = tuple(n + 2 * HALO for n in nodes)
        strides = np.array(
            [int(np.prod(shape[a + 1 :])) for a in range(ndim)], dtype=np.int64
        )
        origin = np.array([box[a][0] - HALO for a in range(ndim)], dtype=np.int64)
        patches.append((box, nodes, shape, strides, origin))
    total = sum(int(np.prod(p[2])) for p in patches)
    field = np.zeros(total)
    patch_base = np.zeros(len(patches), dtype=np.int64)
    block_base = np.zeros(len(patches), dtype=np.int64)
    patch_first = np.zeros((len(patches), ndim), dtype=np.int64)
    patch_count = np.zeros((len(patches), ndim), dtype=np.int64)
    patch_strides = np.zeros((len(patches), ndim), dtype=np.int64)
    patch_shift = np.zeros(len(patches), dtype=np.int64)
    patch_inv_span = np.ones(len(patches))
    offset = 0
    for index, (box, nodes, shape, strides, origin) in enumerate(patches):
        patch_strides[index] = strides
        patch_base[index] = offset - int((origin * strides).sum())
        block_base[index] = offset + int((np.full(ndim, HALO) * strides).sum())
        patch_first[index] = [lo for lo, _ in box]
        patch_count[index] = nodes
        patch_shift[index] = 0
        patch_inv_span[index] = 1.0
        offset += int(np.prod(shape))
    patch_map = np.full(tuple(int(c) for c in cells), -1, dtype=np.int32)
    for index, (box, _, _, _, _) in enumerate(patches):
        sl = tuple(slice(lo, hi) for lo, hi in box)
        patch_map[sl] = index
    # cell 2 is owned by another rank; cells 3 and beyond in the gap stay -1
    sl = (slice(2, 3),) + tuple(slice(None) for _ in range(ndim - 1))
    patch_map[sl] = -2
    spacing = np.concatenate([1.0 / cells, 1.0 * cells])
    return {
        "ndim": ndim,
        "cells": cells,
        "periodic": np.array([int(p) for p in periodic], dtype=np.int64),
        "origin": np.repeat([0.0, 1.0], ndim),
        "spacing": spacing,
        "patch_map_flat": np.ascontiguousarray(patch_map).reshape(-1),
        "map_shift": 0,
        "patch_base": patch_base,
        "patch_strides": patch_strides,
        "patch_shift": patch_shift.astype(np.int32),
        "patch_inv_span": patch_inv_span,
        "patch_first": patch_first,
        "patch_count": patch_count,
        "block_base": block_base,
        "field": field,
    }


def _markers(case: dict, n: int = 300, dtype: type = float, seed: int = 1):
    rng = np.random.default_rng(seed)
    ndim = case["ndim"]
    cells = case["cells"]
    spacing = case["spacing"]
    points = rng.random((n, ndim)) * cells + 0.13
    walls = np.array(
        [2.0, 3.0, 4.0, 0.0, float(cells[0]), -0.2, float(cells[0]) + 0.2, np.nan]
    )
    count = min(n, walls.size)
    points[:count, 0] = walls[:count]
    if case["periodic"].any() and n > count + 3:
        points[count : count + 3, 0] = [cells[0] + 0.25, -0.25, 0.0]
    points = points.T * spacing[:ndim, None]
    values = rng.normal(size=n)
    values[::11] = 0.0
    values[1::17] = -2.0
    return np.ascontiguousarray(points, dtype=dtype), np.ascontiguousarray(
        values, dtype=dtype
    )


def _scatter_args(case: dict, points, values, degree: int):
    return (
        points,
        values,
        case["origin"],
        case["spacing"],
        case["cells"],
        case["periodic"],
        case["map_shift"],
        case["patch_map_flat"],
        case["block_base"],
        case["patch_strides"],
        case["patch_shift"],
        case["patch_inv_span"],
        case["patch_first"],
        case["patch_count"],
        degree,
        np.zeros_like(case["field"]),
        np.zeros(1, dtype=np.int64),
    )


def _gather_args(case: dict, points, degree: int, field=None):
    field = case["field"].copy() if field is None else field
    return (
        points,
        case["origin"],
        case["spacing"],
        case["cells"],
        case["periodic"],
        case["map_shift"],
        case["patch_map_flat"],
        case["block_base"],
        case["patch_strides"],
        case["patch_shift"],
        case["patch_inv_span"],
        case["patch_first"],
        case["patch_count"],
        degree,
        field,
        np.zeros(points.shape[1], dtype=float),
        np.zeros(1, dtype=np.int64),
    )


def _kernel(kind: str, ndim: int):
    return {
        ("scatter", 1): scatter_1d,
        ("scatter", 2): scatter_2d,
        ("scatter", 3): scatter_3d,
        ("gather", 1): gather_1d,
        ("gather", 2): gather_2d,
        ("gather", 3): gather_3d,
    }[(kind, ndim)]


def _deposited(case: dict, point: np.ndarray, value: float) -> bool:
    if value == 0.0 or not np.isfinite(point).all():
        return False
    pos = (point - case["origin"][: point.size]) / case["spacing"][: point.size]
    ndim = case["ndim"]
    cells = case["cells"].astype(float)
    periodic = case["periodic"]
    for axis in range(ndim):
        if periodic[axis]:
            pos[axis] %= cells[axis]
        elif not (0.0 <= pos[axis] <= cells[axis]):
            return False
    cell = np.minimum(pos.astype(np.int64), case["cells"] - 1)
    flat = np.ravel_multi_index(cell, tuple(case["cells"].astype(int)))
    return int(case["patch_map_flat"][flat]) >= 0


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("periodic", [(), (True,)])
@pytest.mark.parametrize("degree", [2, 3])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_scatter_and_gather_versions_agree(ndim, periodic, degree, dtype):
    case = _case(ndim, periodic)
    points, values = _markers(case, dtype=dtype)
    expected = None
    for version in ("cpp", "numpy"):
        args = _scatter_args(case, points, values, degree)
        with xp.kernels.use_host_kernel_implementation(version):
            assert _kernel("scatter", ndim).selected() == version
            _kernel("scatter", ndim)(*args)
        if expected is None:
            expected = args
        else:
            np.testing.assert_allclose(args[15], expected[15], rtol=1e-13, atol=1e-13)
            assert np.array_equal(args[16], expected[16])
    assert expected[16][0] == 1
    tolerance = 1e-5 if dtype is np.float32 else 1e-10
    assert np.sum(expected[15]) == pytest.approx(
        sum(
            float(values[i])
            for i in range(values.size)
            if _deposited(case, points[:, i], values[i])
        ),
        rel=tolerance,
        abs=tolerance,
    )

    case["field"] = np.random.default_rng(9).normal(size=case["field"].size)
    expected = None
    for version in ("cpp", "numpy"):
        args = _gather_args(case, points, degree)
        with xp.kernels.use_host_kernel_implementation(version):
            assert _kernel("gather", ndim).selected() == version
            _kernel("gather", ndim)(*args)
        if expected is None:
            expected = args
        else:
            np.testing.assert_allclose(args[15], expected[15], rtol=1e-13, atol=1e-13)
            assert np.array_equal(args[16], expected[16])


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("periodic", [(), (True,)])
@pytest.mark.parametrize("degree", [2, 3])
def test_the_pair_is_the_transpose(ndim, periodic, degree):
    case = _case(ndim, periodic)
    case["field"] = np.random.default_rng(9).normal(size=case["field"].size)
    points, charges = _markers(case)
    gathered = _gather_args(case, points, degree)
    _kernel("gather", ndim)(*gathered)
    scattered = _scatter_args(case, points, charges, degree)
    _kernel("scatter", ndim)(*scattered)
    left = float(np.dot(charges, gathered[15]))
    right = float(np.dot(scattered[15], case["field"]))
    assert left == pytest.approx(right, rel=1e-11, abs=1e-12)


def test_empty_markers():
    for ndim in (1, 2, 3):
        case = _case(ndim)
        case["field"] = np.arange(1.0, case["field"].size + 1.0)
        points = np.empty((ndim, 0))
        values = np.empty(0)
        for degree in (2, 3):
            args = _scatter_args(case, points, values, degree)
            _kernel("scatter", ndim)(*args)
            assert not args[15].any() and args[16][0] == 0
            args = _gather_args(case, points, degree)
            _kernel("gather", ndim)(*args)
            assert args[15].size == 0 and args[16][0] == 0


def _refined_case(ndim: int, periodic: bool) -> dict:
    """A gap and two patches: one with cells of two finest ones, one with finest cells."""
    cells = np.array((32, 24, 16)[:ndim], dtype=np.int64)
    first = np.zeros((2, ndim), dtype=np.int64)
    first[1, 0] = 20
    count = np.array([cells // 2 + 1, cells + 1])  # nodes
    count[:, 0] = [9, 13]  # the gap is between the finest cells 16 and 20
    strides = np.ones((2, ndim), dtype=np.int64)
    for axis in range(ndim - 2, -1, -1):
        strides[:, axis] = strides[:, axis + 1] * (count[:, axis + 1] + 2 * HALO)
    sizes = np.prod(count + 2 * HALO, axis=1)
    patch_map = np.full(tuple(cells), -1, dtype=np.int32)
    patch_map[:16] = 0
    patch_map[20:] = 1
    return {
        "ndim": ndim,
        "cells": cells,
        "periodic": np.array([periodic, False, False][:ndim], dtype=np.int64),
        "origin": np.repeat([0.0, 1.0], ndim),
        "spacing": np.concatenate([1.0 / cells, 1.0 * cells]),
        "patch_map_flat": patch_map.reshape(-1),
        "map_shift": 0,
        "patch_strides": strides,
        "patch_shift": np.array([1, 0], dtype=np.int32),
        "patch_inv_span": np.array([0.5, 1.0]),
        "patch_first": first,
        "patch_count": count,
        "block_base": np.array([0, sizes[0]]) + HALO * strides.sum(axis=1),
        "field": np.random.default_rng(9).normal(size=int(sizes.sum())),
    }


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("degree", [2, 3])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_versions_agree_with_threads_on_refined_patches(ndim, periodic, degree, dtype):
    """Enough markers for threads, many where a stencil begins or stops to fold."""
    case = _refined_case(ndim, periodic)
    rng = np.random.default_rng(3)
    size = 24000
    points = rng.uniform(-0.05, 1.05, (ndim, size))
    points[0, ::50] += 1.0  # a period off, or outside
    # on the multiples of a quarter of a finest cell on some or all axes: the places
    # where the first or last node of a stencil changes in both patches
    quarters = rng.integers(0, 4 * case["cells"][:, None] + 1, (ndim, size))
    on_quarters = rng.random((ndim, size)) < 0.5
    points = np.where(on_quarters, quarters / (4.0 * case["cells"][:, None]), points)
    points = np.ascontiguousarray(points, dtype=dtype)
    values = np.asarray(rng.normal(size=size), dtype=dtype)
    found = {}
    for version in ("cpp", "numpy"):
        scattered = _scatter_args(case, points, values, degree)
        gathered = _gather_args(case, points, degree)
        with xp.kernels.use_host_kernel_implementation(version):
            assert _kernel("scatter", ndim).selected() == version
            _kernel("scatter", ndim)(*scattered)
            _kernel("gather", ndim)(*gathered)
        found[version] = (scattered[15], gathered[15])
    for compiled, reference in zip(found["cpp"], found["numpy"], strict=True):
        scale = np.abs(reference).max()
        np.testing.assert_allclose(compiled, reference, rtol=0.0, atol=1e-12 * scale)
