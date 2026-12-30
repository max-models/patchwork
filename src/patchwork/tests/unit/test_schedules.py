"""The index schedules: the mesh_schedules kernel's versions agree, the flat field arrays."""

from __future__ import annotations

import itertools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cunumpy as xp
import numpy as np
import pytest

from patchwork import AMRHierarchy
from patchwork.kernels.mesh_schedules import kernel
from patchwork.mesh import halos, schedules

HERE = Path(__file__).resolve().parent


def tiles(lo: int, hi: int, size: int, ndim: int) -> list[tuple]:
    """The box ``[lo, hi)^ndim`` cut into tiles of at most ``size`` per axis."""
    edges = [*range(lo, hi, size), hi]
    pieces = list(itertools.pairwise(edges))
    return [tuple(p) for p in itertools.product(pieces, repeat=ndim)]


def mesh(ndim: int, periodic: bool, notch: bool) -> AMRHierarchy:
    """Three levels; an L-shaped domain with ``notch``."""
    n = 8
    base = tiles(0, n, 4, ndim)
    if notch:
        base = base[:-1]
    h = AMRHierarchy(
        base_shape=(n,) * ndim,
        bounds=((0.0, 1.0),) * ndim,
        base_boxes=base,
        periodic=(periodic,) * ndim,
    )
    for box in tiles(2, n if notch else 2 * n - 2, 4, ndim):
        h.add_patch(level=1, box=box)
    for box in tiles(6, 10, 2, ndim):
        h.add_patch(level=2, box=box)
    return h


CASES = [
    (2, False, False, "cell", False, None),
    (2, True, False, "node", True, None),
    (2, False, True, "x-face", False, 1),
    (2, False, True, "node", True, None),
    (1, True, False, "cell", True, None),
    (3, False, False, "cell", False, None),
    (3, True, False, "node", False, 2),
]


def _same_rows(h, monkeypatch, centering, width, **options) -> dict:
    """The rows of the kernel's plain Python version, after comparing the others with it."""
    host = kernel.host_kernel.kernel
    found = {}
    for name in ("cpp", "pyccel", "python"):
        if not host.available(name):
            continue
        monkeypatch.setattr(
            "patchwork.kernels.mesh_schedules.kernel",
            lambda *args, name=name: host.get(name)(*args),
        )
        h._geometries.clear()
        found[name] = schedules.geometry(h, centering, width, **options)
    assert "python" in found and len(found) >= 2
    reference = found.pop("python")
    for rows in found.values():
        for key, values in reference.items():
            np.testing.assert_array_equal(rows[key], values, err_msg=key)
    return reference


@pytest.mark.slow
@pytest.mark.parametrize(
    ("halos", "restriction"), [(True, True), (True, False), (False, True)]
)
@pytest.mark.parametrize(
    ("ndim", "periodic", "notch", "centering", "quadratic", "level"), CASES
)
def test_the_kernel_versions_give_the_same_rows(
    ndim, periodic, notch, centering, quadratic, level, halos, restriction, monkeypatch
) -> None:
    if ndim == 1:
        h = AMRHierarchy(base_shape=(8,), periodic=(periodic,))
        h.add_patch(level=1, box=((4, 12),))
        h.add_patch(level=2, box=((12, 20),))
    else:
        h = mesh(ndim, periodic, notch)
    reference = _same_rows(
        h,
        monkeypatch,
        centering,
        2,
        source_width=1,
        halos=halos,
        restriction=restriction,
        quadratic=quadratic,
        level=level,
    )
    assert bool(reference["same"].size) == halos
    assert bool(reference["restrict_target"].size) == restriction
    if level != 0:
        assert bool(reference["interp_target"].size) == halos


@pytest.mark.parametrize("centering", ["cell", "node", "x-face"])
@pytest.mark.parametrize("cells", [1, 2, 3])
def test_the_kernel_versions_agree_on_a_short_periodic_axis(
    cells, centering, monkeypatch
) -> None:
    h = AMRHierarchy(base_shape=(8, cells), periodic=(False, True))
    h.add_patch(level=1, box=((4, 12), (0, 2 * cells)))
    h.add_patch(level=2, box=((12, 20), (0, 2)))
    rows = _same_rows(
        h, monkeypatch, centering, 3, source_width=3, halos=True, restriction=True
    )
    for key in ("same", "interp_target", "restrict_target"):
        assert rows[key].size


def test_the_patches_of_a_field_live_in_one_flat_array() -> None:
    h = mesh(2, False, False)
    h.allocate_field("u", halo=2)
    h.allocate_field("v", halo=1, centering="node")
    for number, patch in enumerate(h.patches):
        patch.field("u").local[...] = number
    flat = schedules.flat_field(h, "u")
    assert schedules.flat_field(h, "u") is flat  # kept
    total = sum(p.field("u").local_with_halos.size for p in h.patches)
    assert flat.data.size == total
    for number, patch in enumerate(h.patches):
        storage = patch.field("u").local_with_halos
        assert np.shares_memory(storage, flat.data)
        start = flat.offsets[number]
        np.testing.assert_array_equal(
            flat.data[start : start + storage.size].reshape(storage.shape), storage
        )
        assert np.all(patch.field("u").local == number)  # the values moved along
    # a new patch: the field is gathered into a new flat array, values kept
    patch = h.add_patch(level=2, box=((14, 16), (14, 16)))
    patch.field("u").local[...] = -1.0
    again = schedules.flat_field(h, "u")
    assert again is not flat
    assert again.data.size == total + patch.field("u").local_with_halos.size
    assert all(
        np.shares_memory(p.field("u").local_with_halos, again.data) for p in h.patches
    )
    assert np.all(patch.field("u").local == -1.0)
    assert np.all(h.patches[0].field("u").local == 0.0)


def test_the_outputs_grow_when_an_estimate_is_too_small(monkeypatch) -> None:
    h = mesh(2, True, False)
    expected = schedules.geometry(h, "node", 1, halos=True, restriction=True)
    original = np.sum
    calls = []

    def small(values, *args, **kwargs):
        calls.append(1)
        return original(values, *args, **kwargs) // 4

    monkeypatch.setattr(schedules.np, "sum", small)
    h._geometries.clear()
    found = schedules.geometry(h, "node", 1, halos=True, restriction=True)
    assert calls
    for key, values in expected.items():
        np.testing.assert_array_equal(found[key], values, err_msg=key)


@pytest.mark.parametrize("interpolation", ["bilinear", "quadratic"])
@pytest.mark.parametrize("centering", ["cell", "node", "x-face"])
def test_a_constant_stays_constant_in_every_filled_halo_point(
    centering, interpolation
) -> None:
    """The weights of every interpolated point sum to one, and the mean of a constant is it."""
    h = mesh(2, False, True)
    h.allocate_field("u", halo=2, centering=centering)
    for patch in h.patches:
        patch.field("u").local_with_halos[...] = np.nan
        patch.field("u").local[...] = 7.0
    h.restrict("u")
    h.exchange_halos("u", interpolation=interpolation)
    rows = schedules.geometry(h, centering, 2, source_width=2, halos=True)
    filled = 0
    for number, patch in enumerate(h.patches):
        storage = np.asarray(patch.field("u").local_with_halos).reshape(-1)
        written = np.concatenate(
            [
                rows["same"][rows["same"][:, 0] == number, 1],
                rows["interp_target"][rows["interp_target"][:, 0] == number, 1],
            ]
        )
        np.testing.assert_allclose(storage[written], 7.0, rtol=1e-14)
        filled += written.size
    assert filled


def test_the_geometry_and_placement_are_shared_by_fields_of_one_centering(monkeypatch):
    h = mesh(2, True, False)
    original = schedules._mesh_schedules.kernel
    calls = []

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(schedules._mesh_schedules, "kernel", counting)
    h.allocate_field("u", halo=1)
    assert len(calls) == 1  # halo and restriction rows in one combined kernel call
    geometries, placements = dict(h._geometries), dict(h._placements)
    h.allocate_field("v", halo=1)
    assert len(calls) == 1
    assert h._geometries == geometries
    assert h._placements == placements
    h.allocate_field("n", halo=1, centering="node")
    assert len(calls) == 2
    h.allocate_field("w", halo=2)
    assert len(calls) == 3
    assert len(h._geometries) == 3
    assert len(h._placements) == 3


@pytest.mark.parametrize(
    ("periodic", "notch"), [(True, False), (False, True), (True, True)]
)
def test_the_cached_geometry_equals_a_fresh_one(periodic, notch):
    h = mesh(2, periodic, notch)
    h.allocate_field("u", halo=2)
    cached = schedules.geometry(h, "cell", 2, source_width=2, halos=True)
    h._geometries.clear()
    fresh = schedules.geometry(h, "cell", 2, source_width=2, halos=True)
    for key, values in cached.items():
        np.testing.assert_array_equal(values, fresh[key], err_msg=key)


def test_an_empty_call_needs_no_compiled_kernel(monkeypatch):
    h = AMRHierarchy(base_shape=(4, 4), periodic=(True, True))
    h.allocate_field("u", halo=0)
    called = []

    def fail(*args, **kwargs):
        called.append(1)
        raise AssertionError("compiled kernel called for empty work")

    monkeypatch.setattr(schedules._mesh_schedules, "kernel", fail)
    h.exchange_halos("u")
    h.restrict("u")  # no fine level
    assert not called


@pytest.mark.parametrize("implementation", ["python"])
def test_the_uncompiled_fallback_gives_the_same_halos(implementation):
    def run():
        h = mesh(2, False, True)
        h.allocate_field("u", halo=2)
        for patch in h.local_patches:
            (i0, i1), (j0, j1) = patch.box
            i, j = np.meshgrid(
                np.arange(i0 - 2, i1 + 2), np.arange(j0 - 2, j1 + 2), indexing="ij"
            )
            storage = patch.field("u").local_with_halos
            storage[...] = 0.25 * i + 0.75 * j
        h.restrict("u")
        h.exchange_halos("u")
        return h

    reference = run()
    with xp.kernels.use_host_kernel_implementation(implementation):
        found = run()
    for one, other in zip(reference.patches, found.patches, strict=True):
        np.testing.assert_allclose(
            np.asarray(other.field("u").local_with_halos),
            np.asarray(one.field("u").local_with_halos),
            rtol=0,
            atol=1e-12,
        )


@pytest.mark.parametrize(
    ("ndim", "centering"),
    [(1, "node"), (2, "cell"), (2, "node"), (2, "x-face"), (3, "cell"), (3, "x-edge")],
)
def test_the_fast_compact_schedule_matches_the_general_path(
    ndim, centering, monkeypatch
):
    def run():
        mesh = AMRHierarchy(
            base_shape=(8,) * ndim,
            bounds=((0.0, 1.0),) * ndim,
            base_boxes=[tuple((0, 8) for _ in range(ndim))],
        )
        for box in tiles(2, 6, 4, ndim):
            mesh.add_patch(level=1, box=box)
        mesh.allocate_field("u", halo=2, centering=centering)
        for patch in mesh.patches:
            shape = patch.field("u").local_with_halos.shape
            axes = [np.arange(shape[k]) + patch.box[k][0] - 1 for k in range(ndim)]
            grid = np.meshgrid(*axes, indexing="ij")
            values = np.zeros(shape)
            for axis, coordinate in enumerate(grid):
                values += (axis + 2) * 0.37 * coordinate + 0.11 * coordinate**2
            values += patch.level * 3.1
            patch.field("u").local_with_halos[...] = values
        mesh.restrict("u")
        mesh.exchange_halos("u")
        return [
            np.asarray(patch.field("u").local_with_halos).copy()
            for patch in mesh.patches
        ]

    fast = run()
    with monkeypatch.context() as context:
        context.setattr(halos, "fast_capable", lambda hierarchy: False)
        general = run()
    for one, other in zip(fast, general, strict=True):
        np.testing.assert_allclose(one, other, rtol=0, atol=1e-14)


def test_the_fast_compact_path_works_on_a_fake_cupy_device():
    from cunumpy import kernel_testing

    code = """
import itertools
import numpy as np
import cunumpy as xp
from cunumpy import kernel_testing
from patchwork import AMRHierarchy

def tiles(lo, hi, size, ndim):
    edges = list(range(lo, hi, size)) + [hi]
    pieces = list(zip(edges[:-1], edges[1:], strict=True))
    return [tuple(p) for p in itertools.product(pieces, repeat=ndim)]

def run(device):
    mesh = AMRHierarchy(
        base_shape=(8, 8),
        bounds=((0.0, 1.0), (0.0, 1.0)),
        base_boxes=[((0, 8), (0, 8))],
    )
    for box in tiles(2, 6, 2, 2):
        mesh.add_patch(level=1, box=box)
    mesh.allocate_field("u", halo=2, centering="node")
    for patch in mesh.local_patches:
        shape = patch.field("u").local.shape
        vals = np.arange(np.prod(shape), dtype=float).reshape(shape) * 0.5 + patch.level
        patch.field("u").local[...] = xp.asarray(vals) if device else vals
    mesh.restrict("u")
    mesh.exchange_halos("u")
    return [
        xp.to_numpy(patch.field("u").local_with_halos)
        for patch in mesh.local_patches
    ]

host = run(False)
with kernel_testing.fake_cupy_session(), xp.kernels.use_device_kernel_implementation("cuda"):
    device = run(True)
for one, other in zip(host, device, strict=True):
    assert np.allclose(one, other, rtol=0, atol=1e-12)
"""
    kernel_testing.run_in_fake_cupy_subprocess(code, timeout=120)


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_fast_restriction_conserves_cell_integrals(ndim):
    mesh = AMRHierarchy(
        base_shape=(8,) * ndim,
        bounds=((0.0, 1.0),) * ndim,
        base_boxes=[tuple((0, 8) for _ in range(ndim))],
    )
    box = tuple((2, 6) for _ in range(ndim))
    mesh.add_patch(level=1, box=box)
    mesh.allocate_field("u", halo=1)
    coarse = mesh.patches[0]
    fine = mesh.patches[1]
    values = np.arange(1, np.prod(fine.shape) + 1, dtype=float).reshape(fine.shape)
    fine.field("u").local[...] = values
    before = float(np.sum(np.asarray(coarse.field("u").local)))
    mesh.restrict("u")
    after = float(np.sum(np.asarray(coarse.field("u").local)))
    assert np.sum(values) == pytest.approx(2**ndim * (after - before), rel=1e-14)


def _ratio_mesh(ndim: int, ratio, levels: int = 1) -> AMRHierarchy:
    """One whole base patch and one or two nested finer patches for any ratio."""
    mesh = AMRHierarchy(
        base_shape=(8,) * ndim,
        bounds=((0.0, 1.0),) * ndim,
        base_boxes=[tuple((0, 8) for _ in range(ndim))],
        refinement_ratio=ratio,
    )
    r1 = mesh.level_ratio(1)
    box1 = tuple((2 * r1[k], 5 * r1[k]) for k in range(ndim))
    mesh.add_patch(level=1, box=box1)
    if levels > 1:
        r2 = mesh.level_ratio(2)
        lo = tuple(box1[k][0] * r2[k] + r2[k] for k in range(ndim))
        hi = tuple(lo[k] + 2 * r2[k] for k in range(ndim))
        mesh.add_patch(level=2, box=tuple(zip(lo, hi, strict=True)))
    return mesh


@pytest.mark.skipif(
    any(
        kernel.selected() != "cpp"
        for kernel in (
            schedules._fast_schedules.kernel,
            schedules._fast_schedule_sizes.kernel,
            halos._fast_restrict_kernel,
            halos._fast_restrict_plan_kernel,
        )
    ),
    reason="no C++ compiler",
)
@pytest.mark.parametrize(
    ("ndim", "ratio", "levels"),
    [
        (1, 3, 1),
        (2, 3, 1),
        (2, (2, 3), 1),
        (3, (2, 3, 4), 1),
        (2, [2, 3], 2),
        (2, [(2, 3), (3, 2)], 2),
        (3, [(2, 3, 2), (2, 2, 3)], 2),
    ],
)
@pytest.mark.parametrize("centering", ["cell", "node"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_fast_path_takes_ratios_per_axis_and_per_level(
    ndim, ratio, levels, centering, dtype, monkeypatch
):
    def run():
        mesh = _ratio_mesh(ndim, ratio, levels)
        mesh.allocate_field("u", halo=1, centering=centering, dtype=dtype)
        for number, patch in enumerate(mesh.patches):
            values = patch.field("u").local_with_halos
            values[...] = (
                np.random.default_rng(number).random(values.shape).astype(dtype)
            )
        mesh.restrict("u")
        mesh.exchange_halos("u")
        return [np.array(p.field("u").local_with_halos) for p in mesh.patches]

    mesh = _ratio_mesh(ndim, ratio, levels)
    assert schedules.fast_capable(mesh)
    fast = run()
    with monkeypatch.context() as context:
        context.setattr(halos, "fast_capable", lambda hierarchy: False)
        general = run()
    tolerance = 1e-5 if dtype == np.float32 else 1e-13
    for one, other in zip(fast, general, strict=True):
        np.testing.assert_allclose(one, other, rtol=0, atol=tolerance)


@pytest.mark.parametrize(
    ("ndim", "ratio"),
    [(2, 3), (2, (2, 3)), (3, 3), (3, (2, 3, 4))],
)
def test_the_fast_restriction_conserves_with_ratios_per_axis(ndim, ratio):
    mesh = _ratio_mesh(ndim, ratio)
    mesh.allocate_field("u", halo=1, centering="cell")
    coarse = mesh.patches_at_level(0)[0]
    fine = mesh.patches_at_level(1)[0]
    values = np.random.default_rng(3).random(fine.shape)
    fine.field("u").local[...] = values
    before = float(np.sum(np.asarray(coarse.field("u").local)))
    mesh.restrict("u")
    after = float(np.sum(np.asarray(coarse.field("u").local)))
    volume = int(np.prod(mesh.level_ratio(1)))
    assert float(np.sum(values)) == pytest.approx(volume * (after - before), rel=1e-13)


@pytest.mark.parametrize("dtype", [np.float32, np.int64])
def test_the_fast_path_keeps_the_general_path_values_for_other_dtypes(
    dtype, monkeypatch
):
    def run():
        mesh = AMRHierarchy(
            base_shape=(8, 8),
            bounds=((0.0, 1.0), (0.0, 1.0)),
            base_boxes=[((0, 8), (0, 8))],
        )
        mesh.add_patch(level=1, box=((2, 6), (2, 6)))
        mesh.allocate_field("u", halo=1, dtype=dtype)
        for patch in mesh.patches:
            shape = patch.field("u").local_with_halos.shape
            axes = [np.arange(shape[k]) + patch.box[k][0] - 1 for k in range(2)]
            i, j = np.meshgrid(*axes, indexing="ij")
            values = (3 * i + 5 * j + 7 * patch.level).astype(dtype)
            patch.field("u").local_with_halos[...] = values
        mesh.restrict("u")
        mesh.exchange_halos("u")
        return [
            np.asarray(patch.field("u").local_with_halos).copy()
            for patch in mesh.patches
        ]

    fast = run()
    with monkeypatch.context() as context:
        context.setattr(halos, "fast_capable", lambda hierarchy: False)
        general = run()
    for one, other in zip(fast, general, strict=True):
        np.testing.assert_array_equal(one, other)


class _CountingKernel:
    """A proxy around a kernel that counts calls to its resolved implementation."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def selected(self):
        return self.inner.selected()

    def resolve(self):
        function = self.inner.resolve()

        def counted(*args, **kwargs):
            self.calls += 1
            return function(*args, **kwargs)

        return counted


class _NoKernel:
    """A kernel proxy that has no compiled implementation."""

    def selected(self):
        return "pyccel"

    def resolve(self):
        raise RuntimeError("no compiled kernel")


class _NoKernelPackage:
    """A kernel package proxy that has no compiled implementation."""

    kernel = _NoKernel()


@pytest.mark.skipif(
    any(
        one.selected() != "cpp"
        for one in (
            schedules._fast_schedules.kernel,
            halos._fast_restrict_means_kernel,
        )
    ),
    reason="no C++ compiler",
)
@pytest.mark.parametrize(
    ("ndim", "ratio", "levels"),
    [
        (1, 3, 1),
        (2, 2, 1),
        (2, 3, 1),
        (2, (2, 3), 1),
        (2, [2, 3], 2),
        (2, [(2, 3), (3, 2)], 2),
        (3, 2, 1),
        (3, 3, 1),
        (3, (2, 3, 4), 1),
        (3, [2, 3], 2),
        (3, [(2, 3, 2), (2, 2, 3)], 2),
        (1, [2, 3], 2),
    ],
)
@pytest.mark.parametrize("components", [1, 2])
def test_the_structured_restriction_takes_ratios_per_axis_and_per_level(
    ndim, ratio, levels, components, monkeypatch
):
    """The structured local means match the general path for any ratio and dimension."""

    def run(structured):
        counted = _CountingKernel(halos._fast_restrict_means_kernel)
        with monkeypatch.context() as context:
            if structured:
                context.setattr(halos, "_fast_restrict_kernel", _NoKernel())
                context.setattr(schedules, "_fast_restrict", _NoKernelPackage())
                context.setattr(halos, "_fast_restrict_means_kernel", counted)
            else:
                context.setattr(halos, "fast_capable", lambda hierarchy: False)
            mesh = _ratio_mesh(ndim, ratio, levels)
            mesh.allocate_field(
                "u", halo=1, centering="cell", num_components=components
            )
            for number, patch in enumerate(mesh.patches):
                values = patch.field("u").local_with_halos
                values[...] = np.random.default_rng(number).random(values.shape)
            mesh.restrict("u")
            result = [
                np.array(patch.field("u").local_with_halos) for patch in mesh.patches
            ]
        return result, counted.calls

    fast, calls = run(True)
    general, _ = run(False)
    assert calls == levels
    for one, other in zip(fast, general, strict=True):
        np.testing.assert_allclose(one, other, rtol=0, atol=1e-13)


@pytest.mark.parametrize("single_base", [True, False])
def test_the_fast_halo_and_restriction_use_one_compiled_call(single_base, monkeypatch):
    halo_kernel = _CountingKernel(halos._fast_halo_apply_kernel)
    restrict_kernel = _CountingKernel(halos._fast_restrict_kernel)
    monkeypatch.setattr(halos, "_fast_halo_apply_kernel", halo_kernel)
    monkeypatch.setattr(halos, "_fast_restrict_kernel", restrict_kernel)
    mesh = AMRHierarchy(
        base_shape=(8, 8),
        bounds=((0.0, 1.0), (0.0, 1.0)),
        base_boxes=[((0, 8), (0, 8))] if single_base else tiles(0, 8, 4, 2),
    )
    mesh.add_patch(level=1, box=((2, 6), (2, 6)))
    mesh.allocate_field("u", halo=1)
    for patch in mesh.local_patches:
        patch.field("u").local[...] = patch.level + 1.0
    assert halo_kernel.calls == 0 and restrict_kernel.calls == 0
    mesh.exchange_halos("u")
    assert halo_kernel.calls == 1 and restrict_kernel.calls == 0
    mesh.restrict("u")
    assert restrict_kernel.calls == 1
    mesh.exchange_halos("u")
    mesh.restrict("u")
    assert halo_kernel.calls == 2 and restrict_kernel.calls == 2


def test_the_fast_path_is_deterministic_with_1_2_4_threads():
    code = """
import hashlib
import itertools
import numpy as np
from patchwork import AMRHierarchy

def tiles(lo, hi, size, ndim):
    edges = [*range(lo, hi, size), hi]
    pieces = list(itertools.pairwise(edges))
    return [tuple(p) for p in itertools.product(pieces, repeat=ndim)]

mesh = AMRHierarchy(
    base_shape=(8, 8),
    bounds=((0.0, 1.0), (0.0, 1.0)),
    base_boxes=[((0, 8), (0, 8))],
)
for box in tiles(2, 6, 2, 2):
    mesh.add_patch(level=1, box=box)
mesh.allocate_field("u", halo=2)
for patch in mesh.patches:
    shape = patch.field("u").local.shape
    grid = np.meshgrid(
        np.arange(shape[0]) + patch.box[0][0],
        np.arange(shape[1]) + patch.box[1][0],
        indexing="ij",
    )
    patch.field("u").local[...] = (
        0.37 * grid[0] + 0.11 * grid[0] ** 2 + 0.53 * grid[1] + patch.level
    )
mesh.exchange_halos("u")
mesh.restrict("u")
digest = hashlib.sha256()
for patch in mesh.patches:
    digest.update(np.asarray(patch.field("u").local_with_halos).tobytes())
print(digest.hexdigest())
"""
    results = []
    for threads in (1, 2, 4):
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(threads)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            env=env,
        )
        assert result.returncode == 0, result.stderr[-1000:]
        results.append(result.stdout.strip())
    assert len(set(results)) == 1


#: The targets of the first call and of the schedule build, in seconds, on one and four
#: ranks, and the margin over them for a shared CI machine, which is just at the target.
FIRST_CALL_TARGET = {1: 1.0e-3, 4: 5.0e-3}
MARGIN = 1.5


def _timing_environment() -> dict[str, str]:
    """One thread: the targets are for the schedules, not for starting the OpenMP threads.

    Without the coverage of processes that tests start (``patch`` in pyproject.toml): its
    tracer would be timed too.
    """
    env = os.environ | {"OMP_NUM_THREADS": "1"}
    env.pop("COVERAGE_PROCESS_CONFIG", None)
    return env


def _assert_near_the_target(found: list[dict], ranks: int) -> None:
    """The fastest run: other jobs on the machine only add time."""
    for name in ("schedule_build_s", "first_call_s"):
        fastest = min(one[name] for one in found)
        assert fastest <= MARGIN * FIRST_CALL_TARGET[ranks], name


@pytest.mark.slow
@pytest.mark.parametrize(("ndim", "n", "tile"), [(2, 128, 4), (3, 32, 4)])
def test_the_fresh_process_first_call_is_near_the_target(ndim, n, tile):
    env = _timing_environment()
    found = []
    for _ in range(3):
        result = subprocess.run(
            [
                sys.executable,
                str(HERE / "_halo_schedule_timing.py"),
                "--ndim",
                str(ndim),
                "--n",
                str(n),
                "--tile",
                str(tile),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            env=env,
        )
        assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
        lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
        found.append(json.loads(lines[-1]))
    for one in found:
        print(json.dumps(one))
    assert all(one["patches"] == (1028 if ndim == 2 else 513) for one in found)
    _assert_near_the_target(found, 1)


MPIRUN = shutil.which("mpirun")


@pytest.mark.skipif(MPIRUN is None, reason="needs mpirun")
@pytest.mark.parametrize(("ndim", "n", "tile"), [(2, 128, 4), (3, 32, 4)])
def test_the_fresh_process_first_call_is_near_the_target_on_four_ranks(ndim, n, tile):
    env = _timing_environment()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    env.setdefault("OMPI_MCA_btl", "self,vader")
    found = []
    for _ in range(3):
        result = subprocess.run(
            [
                MPIRUN,
                "-n",
                "4",
                "--oversubscribe",
                sys.executable,
                str(HERE / "_halo_schedule_timing.py"),
                "--ndim",
                str(ndim),
                "--n",
                str(n),
                "--tile",
                str(tile),
            ],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
            env=env,
        )
        assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
        lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
        found.append(json.loads(lines[-1]))
    for one in found:
        print(json.dumps(one))
    assert all(one["ranks"] == 4 for one in found)
    _assert_near_the_target(found, 4)


def test_a_regridded_hierarchy_uses_fresh_halo_schedules_and_plans():
    mesh = AMRHierarchy(
        base_shape=(16, 16, 16),
        bounds=((0.0, 1.0),) * 3,
    )
    mesh.add_patch(level=1, box=((4, 12),) * 3)
    mesh.allocate_field("u", halo=1)
    mesh.exchange_halos("u")
    mesh.restrict("u")
    halo = mesh._default_halo["u"][1]
    restrict = mesh._default_restrict["u"][1]
    fine = mesh.regrid({0: np.zeros((16, 16, 16), dtype=bool)})
    assert fine is not mesh
    new_halo = fine._default_halo["u"][1]
    new_restrict = fine._default_restrict["u"][1]
    assert new_halo is not halo and new_restrict is not restrict
    if halo._plan is not None:
        assert new_halo._plan is not halo._plan
    if halo._grouped_fill is not None:
        assert new_halo._grouped_fill is not halo._grouped_fill
    if halo._local_plan is not None:
        assert new_halo._local_plan is not halo._local_plan
    assert new_restrict._steps is not restrict._steps
    fine.exchange_halos("u")
    fine.restrict("u")
    assert fine._default_halo["u"][1] is new_halo
    assert fine._default_restrict["u"][1] is new_restrict
