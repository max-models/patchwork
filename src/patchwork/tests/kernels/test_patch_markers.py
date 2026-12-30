"""One marker on the patches (``patch_markers.hpp`` and ``.cuh``) in a kernel of one's own.

`push_on_patches` is a fused kernel as another package would write it: gather, move, deposit.
It is compared with `AMRHierarchy.interpolate` and `deposit`, and with patchwork's NumPy
kernels on patches with a gap and with cells of another rank. A mesh is on this rank alone,
also under ``mpiexec``: the markers of a test are anywhere on it.
"""

from __future__ import annotations

import numpy as np
import pytest
from cunumpy import kernel_testing
from maybempi import MPI

from patchwork import AMRHierarchy
from patchwork.tests.kernels.push_on_patches import kernel
from patchwork.tests.kernels.test_gather_patches import _case, _markers

EMULATOR = pytest.mark.skipif(
    kernel_testing.emulation_compiler() is None, reason="no C++ compiler"
)
COMPILED = ["cpp", pytest.param("cuda", marks=EMULATOR)]


def _mesh(ndim: int, periodic: bool) -> AMRHierarchy:
    """Three levels, on bounds that do not start at zero."""
    base = (16, 12, 8)[:ndim]
    mesh = AMRHierarchy(
        base_shape=base,
        bounds=((-0.5, 1.5), (1.0, 2.0), (0.25, 1.0))[:ndim],
        periodic=(periodic,) + (False,) * (ndim - 1),
        comm=MPI.COMM_SELF,
    )
    mesh.add_patch(level=1, box=tuple((n // 2, 3 * n // 2) for n in base))
    mesh.add_patch(level=2, box=tuple((3 * n // 2, 5 * n // 2) for n in base))
    for name in ("phi", "rho", "expected"):
        mesh.allocate_field(name, centering="node", halo=1)
    return mesh


def _run(version: str, points, charges, tables, field, step, density):
    """One call of a version: the gathered values and the status."""
    gathered = np.full(points.shape[1], np.nan)
    status = np.zeros(2, dtype=np.int64)
    args = (points, charges, *tables, field, step, gathered, density, status)
    if version == "cuda":
        compiled = kernel.cuda_kernel.kernel_for(*args)
        kernel_testing.emulate_cuda_kernel(compiled, *args, n_threads=points.shape[1])
    else:
        host = kernel.host_kernel.kernel
        assert host.available(version), host.errors.get(version)
        host.get(version)(*args)
    return gathered, status


@pytest.mark.parametrize("version", [*COMPILED, "numpy"])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_a_fused_kernel_agrees_with_interpolate_and_deposit(ndim, periodic, version):
    """Gather, move and deposit in one pass, on a refined mesh."""
    mesh = _mesh(ndim, periodic)
    rng = np.random.default_rng(3)
    low, high = np.array(mesh.lower_bound), np.array(mesh.upper_bound)
    points = (low + (high - low) * rng.random((400, ndim))).T.copy()
    points[:, 0], points[:, 1] = low, high
    points[0, 2:4] = low[0] - 0.1, np.nan
    charges = rng.normal(size=points.shape[1])
    mesh.storage("phi").data[...] = rng.normal(size=mesh.storage("phi").data.size)
    mesh.exchange_halos("phi")

    expected = mesh.interpolate(*points, name="phi")
    moved = points.copy()
    moved[0] += 0.05 * expected
    mesh.deposit(*moved, charges, "expected")

    density = mesh.storage("rho").data
    density[...] = 0.0
    gathered, status = _run(
        version,
        points,
        charges,
        mesh.kernel_arguments("phi", points),
        mesh.storage("phi").data,
        0.05,
        density,
    )
    np.testing.assert_allclose(gathered, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(points, moved, rtol=1e-12)
    np.testing.assert_allclose(
        density, mesh.storage("expected").data, rtol=1e-12, atol=1e-12
    )
    assert np.abs(density).max() > 0.1
    assert not status.any()


@pytest.mark.parametrize("version", COMPILED)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("periodic", [(), (True,)])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_gaps_walls_and_other_ranks_as_numpy(ndim, periodic, dtype, version):
    """Markers in a gap, on its walls, outside, NaN and on another rank's cells."""
    case = _case(ndim, periodic)
    field = np.random.default_rng(9).normal(size=case["field"].size)
    tables = tuple(
        case[key]
        for key in (
            "origin",
            "spacing",
            "cells",
            "periodic",
            "map_shift",
            "patch_map_flat",
            "patch_base",
            "patch_strides",
            "patch_shift",
            "patch_inv_span",
        )
    )
    results = []
    for which in ("numpy", version):
        points, charges = _markers(case, n=300, dtype=dtype)
        density = np.zeros(field.size)
        gathered, status = _run(which, points, charges, tables, field, 0.0, density)
        results.append((gathered, density, status > 0))
    (gathered, density, other), (found, deposited, status) = results
    np.testing.assert_allclose(found, gathered, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(deposited, density, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(status, other)
    assert other.all()
    assert (gathered == 0.0).any()


@pytest.mark.parametrize("version", COMPILED)
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_a_marker_on_the_wall_of_a_gap_is_in_the_cell_across(ndim, version):
    """The walls and the corner of a notch: along x first, then y, as patchwork's kernels."""
    rest = ((0, 8),) * (ndim - 2)
    boxes = [((0, 4), (0, 8), *rest), ((4, 8), (0, 4), *rest)]
    boxes = [((0, 4),)] if ndim == 1 else boxes
    mesh = AMRHierarchy(base_shape=(8,) * ndim, base_boxes=boxes, comm=MPI.COMM_SELF)
    mesh.allocate_field("phi", centering="node", halo=1)
    field = mesh.storage("phi").data
    # not exchanged: the copies of a node differ, so the values show which patch was read
    field[...] = np.random.default_rng(2).normal(size=field.size)
    # on both walls, on the corner, in the notch
    where = [(4, 6, 1.5), (6, 4, 2.5), (4, 4, 3.0), (5.5, 6.5, 0.5)]
    points = np.array(where)[:, :ndim].T / 8.0
    charges = np.arange(1.0, 5.0)
    results = []
    for which in ("numpy", version):
        density = np.zeros(field.size)
        tables = mesh.kernel_arguments("phi", points)
        gathered, _ = _run(which, points.copy(), charges, tables, field, 0.0, density)
        results.append((gathered, density))
    (gathered, density), (found, deposited) = results
    np.testing.assert_allclose(found, gathered, rtol=1e-12)
    np.testing.assert_allclose(deposited, density, rtol=1e-12)
    # in 1D the second point is in the gap too
    inside = np.array([1, 0, 1, 0] if ndim == 1 else [1, 1, 1, 0], dtype=bool)
    np.testing.assert_array_equal(gathered != 0.0, inside)
    assert deposited.sum() == pytest.approx(charges[inside].sum(), rel=1e-12)


def test_no_markers():
    """An empty call reads and writes nothing."""
    mesh = _mesh(2, False)
    points = np.empty((2, 0))
    tables = mesh.kernel_arguments("phi", points)
    density = np.zeros(mesh.storage("rho").data.size)
    _, status = _run("cpp", points, np.empty(0), tables, density.copy(), 1.0, density)
    assert not density.any() and not status.any()


def test_the_arguments_serve_all_fields_of_one_geometry_until_a_patch_is_added():
    """The tables are kept, and made again for a new patch."""
    mesh = _mesh(2, True)
    tables = mesh.kernel_arguments("phi")
    again = mesh.kernel_arguments("rho")
    assert len(tables) == 10
    assert all(one is other for one, other in zip(tables, again, strict=True))
    mesh.add_patch(level=1, box=((0, 8), (0, 12)))
    assert mesh.kernel_arguments("phi")[6].size == tables[6].size + 1


def test_fields_that_the_kernels_do_not_take():
    """Each refusal is a ValueError, not a silent fallback."""
    mesh = _mesh(2, False)
    mesh.allocate_field("cells", centering="cell", halo=1)
    mesh.allocate_field("bare", centering="node", halo=0)
    mesh.allocate_field("single", centering="node", halo=1, dtype=np.float32)
    for name in ("cells", "bare"):
        with pytest.raises(ValueError, match="node-centered field with a halo"):
            mesh.kernel_arguments(name)
    with pytest.raises(ValueError, match="float64"):
        mesh.kernel_arguments("single")
    for ratio in (3, (2, 1)):
        refined = AMRHierarchy(base_shape=(12, 12), refinement_ratio=ratio)
        refined.add_patch(level=1, box=((6, 12), (3, 9)))
        refined.allocate_field("phi", centering="node", halo=1)
        with pytest.raises(ValueError, match="powers of two"):
            refined.kernel_arguments("phi")


def test_markers_on_the_device_need_the_field_there(monkeypatch):
    """Tables on the host for markers on the device would be read as device pointers."""
    import patchwork.mesh.hierarchy as module

    class OnDevice:
        pass

    marker = OnDevice()
    monkeypatch.setattr(module.xp, "is_gpu", lambda values: values is marker)
    mesh = _mesh(2, False)
    with pytest.raises(ValueError, match="together on the host or on the device"):
        mesh.kernel_arguments("phi", marker)
    with pytest.raises(ValueError, match="together on the host or on the device"):
        mesh.kernel_arguments("phi", marker, np.zeros(3))
