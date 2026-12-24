"""The index schedules: the mesh_schedules kernel's versions agree, the flat field arrays."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from patchwork import AMRHierarchy
from patchwork.kernels.mesh_schedules import kernel
from patchwork.mesh import schedules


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
        found[name] = schedules.geometry(h, centering, width, **options)
    assert "python" in found and len(found) >= 2
    reference = found.pop("python")
    for rows in found.values():
        for key, values in reference.items():
            np.testing.assert_array_equal(rows[key], values, err_msg=key)
    return reference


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
