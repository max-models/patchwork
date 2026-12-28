"""The scatter_patches kernels: the C++, Pyccel, NumPy and CUDA versions agree.

The patches are synthetic: two local blocks side by side (their flat node
storage end to end, halo included), a gap cell between them, and cells owned
by another rank (``-2``). The marker sets include points on patch and gap
walls, outside the domain, non-finite positions and zero or negative values.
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
    # patches: the left cells 0..1 and the right cells 4..7 along axis 0; the
    # cells 2..3 are a gap (except cell 2, owned by another rank)
    boxes = [(0, 2), (4, 8)] if ndim > 1 else [(0, 2), (4, 8)]
    patches = []
    for lo, hi in boxes:
        box = [(lo, hi)] + [(0, int(cells[a])) for a in range(1, ndim)]
        patch_cells = [hi - lo] + [int(cells[a]) for a in range(1, ndim)]
        shape = tuple(c + 2 for c in patch_cells)  # one halo node per side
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
    # cell 2 is owned by another rank; cells 3 and beyond in the gap stay -1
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
    # on the walls between patch and gap (cells 2, 4) and at the domain faces
    walls = np.array(
        [2.0, 3.0, 4.0, 0.0, float(cells[0]), -0.2, float(cells[0]) + 0.2, np.nan]
    )
    count = min(n, walls.size)
    points[:count, 0] = walls[:count]
    # periodic seam and outside on every axis
    if case["periodic"].any() and n > count + 3:
        points[count : count + 3, 0] = [cells[0] + 0.25, -0.25, 0.0]
    points = points.T * spacing[: case["ndim"], None]
    values = rng.normal(size=n)
    values[::11] = 0.0
    values[1::17] = -2.0
    return np.ascontiguousarray(points, dtype=dtype), np.ascontiguousarray(
        values, dtype=dtype
    )


def _args(case: dict, points, values):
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
        case["field"].copy(),
        np.zeros(1, dtype=np.int64),
    )


def _run(name: str, version: str, args: tuple):
    if version == "cuda":
        kernel = KERNELS[name].cuda_kernel
        instance = kernel.kernel_for(*args)
        kernel_testing.emulate_cuda_kernel(instance, *args, n_threads=int(args[1].size))
        return
    host = KERNELS[name].host_kernel.kernel
    if not host.available(version):
        pytest.skip(f"no {version} version: {host.errors.get(version)}")
    host.get(version)(*args)


def _deposited(case: dict, point: np.ndarray, value: float) -> bool:
    """Whether the reference NumPy kernel deposits this marker (nonzero weight)."""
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
    p = int(case["patch_map_flat"][flat])
    if p >= 0:
        return True
    # a gap point on a wall within 8 eps of a lattice plane deposits across it
    if p == -2:
        return False
    for axis in range(ndim):
        near = np.floor(pos[axis] + 0.5)
        tol = (
            8
            * np.finfo(float).eps
            * (cells[axis] + abs(case["origin"][axis]) / case["spacing"][axis])
        )
        if abs(pos[axis] - near) <= tol:
            other = int(near) - (1 if cell[axis] >= int(near) else 0)
            if 0 <= other < case["cells"][axis]:
                c = cell.copy()
                c[axis] = other
                q = int(
                    case["patch_map_flat"][
                        np.ravel_multi_index(c, tuple(case["cells"].astype(int)))
                    ]
                )
                if q >= 0:
                    return True
    return False


@pytest.mark.slow
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("periodic", [(), (True,)])
def test_every_version_agrees_and_keeps_the_charge(ndim, periodic):
    name = f"scatter_patches_{ndim}d"
    case = _case(ndim, periodic)
    points, values = _markers(case)
    expected = None
    for version in VERSIONS:
        args = _args(case, points, values)
        _run(name, version, args)
        if expected is None:
            expected = args
            continue
        np.testing.assert_allclose(args[12], expected[12], rtol=1e-13, atol=1e-13)
        assert np.array_equal(args[13], expected[13])
    # the charge is kept (points in gaps deposit nothing, the -2 cells do not)
    total = sum(
        values[i]
        for i in range(values.size)
        if _deposited(case, points[:, i], values[i])
    )
    # the single marker on the other rank sets status
    assert args[13][0] == 1
    assert np.sum(args[12]) == pytest.approx(total, rel=1e-10, abs=1e-10)


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_marker_dtypes_and_array_layouts(ndim, dtype):
    case = _case(ndim)
    points, values = _markers(case, dtype=dtype)
    expected = None
    name = f"scatter_patches_{ndim}d"
    for order in ("C", "F"):
        p = np.asarray(points, order=order)
        v = np.asarray(values, order="C")
        args = _args(case, p, v)
        if order == "C":
            _run(name, "cpp", args)
            expected = args[12].copy()
        else:  # a non-contiguous layout runs the NumPy fallback
            with xp.kernels.use_host_kernel_implementation("numpy"):
                KERNELS[name](*args)
            np.testing.assert_allclose(args[12], expected, rtol=1e-12, atol=1e-12)
    # strided marker columns (a store with room to spare): the first n columns
    padded = np.zeros((ndim, points.shape[1] + 4), dtype=dtype)
    padded[:, : points.shape[1]] = points
    strided = padded[:, : points.shape[1]]
    vals_padded = np.zeros(values.size + 4, dtype=dtype)
    vals_padded[: values.size] = values
    args = _args(case, strided, vals_padded[: values.size])
    with xp.kernels.use_host_kernel_implementation("numpy"):
        KERNELS[name](*args)
    np.testing.assert_allclose(args[12], expected, rtol=1e-12, atol=1e-12)


def test_empty_and_single_marker():
    for ndim in (1, 2, 3):
        case = _case(ndim)
        name = f"scatter_patches_{ndim}d"
        empty = np.empty((ndim, 0))
        expected = _args(case, empty, np.empty(0))
        _run(name, "cpp", expected)
        assert not np.any(expected[12]) and expected[13][0] == 0
        point, value = _markers(case, n=1)
        single = _args(case, point, value)
        _run(name, "cpp", single)
        assert np.sum(single[12]) == pytest.approx(
            float(value[0]), rel=1e-13, abs=1e-13
        )
        # Pyccel's wrappers refuse empty arrays (the caller skips them)
        args = _args(case, empty, np.empty(0))
        _run(name, "numpy", args)
        assert not np.any(args[12]) and args[13][0] == 0
        for version in VERSIONS[1:]:
            args = _args(case, point, value)
            _run(name, version, args)
            np.testing.assert_allclose(args[12], single[12], rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_subnormal_and_huge_periodic_positions(ndim):
    """Every version clamps a negative subnormal and bounds huge positions the same."""
    name = f"scatter_patches_{ndim}d"
    case = _case(ndim, (True,))
    small = np.nextafter(0.0, 1.0)
    values = [
        (-small, True),
        (-2.0 * small, True),
        (-1e-16, True),
        (0.0, True),
        (1e100, True),
        (1e300, False),
        (-1e300, False),
        (np.nan, False),
        (np.inf, False),
    ]
    versions = list(VERSIONS)
    if kernel_testing.emulation_compiler() is not None:
        versions.append("cuda")
    spacing = case["spacing"]
    for x, accepted in values:
        cells = [x] + [0.37] * (ndim - 1)
        points = np.ascontiguousarray(
            (np.array(cells)[:, None] * spacing[:ndim, None]), dtype=float
        )
        charges = np.array([1.0])
        expected = _args(case, points, charges)
        _run(name, "cpp", expected)
        assert np.sum(expected[12]) == pytest.approx(
            1.0 if accepted else 0.0, rel=1e-12, abs=1e-12
        )
        assert np.abs(expected[12]).max() <= 1.0 + 1e-12
        for version in versions[1:]:
            args = _args(case, points, charges)
            _run(name, version, args)
            np.testing.assert_allclose(args[12], expected[12], rtol=1e-12, atol=1e-12)


@EMULATOR
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cuda_emulation_agrees_with_cpp(ndim, dtype):
    case = _case(ndim)
    points, values = _markers(case, n=200, dtype=dtype)
    name = f"scatter_patches_{ndim}d"
    expected = _args(case, points, values)
    _run(name, "cpp", expected)
    actual = _args(case, points, values)
    _run(name, "cuda", actual)
    np.testing.assert_allclose(actual[12], expected[12], rtol=1e-12, atol=1e-12)
    assert (actual[13][0] > 0) == (expected[13][0] > 0)


def _edge_points(case: dict, rng, low, high, spacing) -> np.ndarray:
    """Markers on every lattice plane and a few roundings beside it, and far outside."""
    ndim = case["ndim"]
    plane = low[0] + spacing[0] * np.arange(-1, case["cells"][0] + 2)
    x = [plane, high[:1], np.array([np.nan, np.inf, -np.inf])]
    x.append(np.array([1e16, -1e16, 1e250, -1e250, 1e300, -1e300, 1e308]))
    for direction in (-np.inf, np.inf):
        beside = np.append(plane, high[0])
        for _ in range(3):
            beside = np.nextafter(beside, direction)
            x.append(beside)
    x.append(rng.uniform(low[0], high[0], 40))
    first = np.concatenate(x)
    points = np.empty((ndim, first.size))
    points[0] = first
    for axis in range(1, ndim):  # some on a plane of this axis too
        inside = rng.uniform(low[axis], high[axis], first.size)
        number = rng.integers(0, case["cells"][axis] + 1, first.size)
        plane = np.minimum(low[axis] + spacing[axis] * number, high[axis])
        points[axis] = np.where(rng.random(first.size) < 0.4, plane, inside)
    return points


@EMULATOR
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_cuda_versions_place_markers_as_the_host_ones(ndim, periodic):
    """The product with the inverse spacing never moves a marker to another cell.

    Seen by the markers next to a patch, a gap and another rank's cells, on random
    domains whose spacings are not powers of two.
    """
    from patchwork.tests.kernels import test_gather_patches as gather

    rng = np.random.default_rng(ndim + 10 * periodic)
    for _ in range(12):
        case = _case(ndim, (periodic,) * ndim)
        low = rng.uniform(-3.0, 3.0, ndim) * rng.choice([0.0, 1.0, 1e3])
        high = low + rng.uniform(0.1, 7.0, ndim)
        spacing = (high - low) / case["cells"]
        case["origin"] = np.concatenate([low, high])
        case["spacing"] = np.concatenate([spacing, 1.0 / spacing])
        points = _edge_points(case, rng, low, high, spacing)
        values = rng.uniform(0.5, 1.0, points.shape[1])

        # the host versions stop at the first marker of another rank: one at a time
        def misplaced(kind, version, points):
            name = f"{kind}_patches_{ndim}d"
            if kind == "scatter":
                args = _args(case, points, values[: points.shape[1]])  # noqa: B023
                _run(name, version, args)
            else:
                args = gather._gather_args(case, points)  # noqa: B023
                gather._run(name, version, args)
            return int(args[-1][0])

        for kind in ("scatter", "gather"):
            each = [misplaced(kind, "cpp", p[:, None].copy()) for p in points.T]
            assert misplaced(kind, "cuda", points) == sum(each) > 0
        # that rank's cells as part of the gap: every marker counts
        case["patch_map_flat"] = np.maximum(case["patch_map_flat"], -1)
        deposits, gathers = {}, {}
        for version in ("cpp", "cuda"):
            args = _args(case, points, values)
            _run(f"scatter_patches_{ndim}d", version, args)
            deposits[version] = args[-2]
            field = np.arange(1.0, case["field"].size + 1)
            args = gather._gather_args(case, points, field)
            gather._run(f"gather_patches_{ndim}d", version, args)
            gathers[version] = args[-2]
        assert np.count_nonzero(gathers["cpp"]) > 40
        for result in (deposits, gathers):
            np.testing.assert_allclose(
                result["cuda"],
                result["cpp"],
                rtol=0,
                atol=2e-11 * np.abs(result["cpp"]).max(),
            )
