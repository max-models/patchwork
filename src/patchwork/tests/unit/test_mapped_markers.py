"""Marker deposit and gather, patch by patch, on mapped hierarchies."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cunumpy as xp
import numpy as np
import pytest
from cunumpy.kernel_testing import emulate_cuda_kernel
from maybempi import MPI

from patchwork import AMRHierarchy, ColellaMap, CompositeNodes, CoreDiscMap

TURN = 2.0 * np.pi
SERIAL = pytest.mark.skipif(
    MPI.COMM_WORLD.Get_size() > 1, reason="a single-rank hierarchy"
)
pytestmark = SERIAL

CASES = {
    "annulus": ((8, 16), ((1.0, 2.0), (0.0, TURN)), (False, True)),
    "annulus3d": (
        (6, 8, 6),
        ((1.0, 2.0), (0.0, TURN), (0.0, 1.0)),
        (False, True, True),
    ),
    "tokamak": ((12, 12), ((0.0, 1.0),) * 2, (False, False)),
    "tokamak3d": (
        (6, 6, 8),
        ((0.0, 1.0), (0.0, 1.0), (0.0, TURN)),
        (False, False, True),
    ),
    "colella": ((8, 8), ((0.0, 1.0),) * 2, (False, False)),
    "core_disc": ((12, 12), ((0.0, 1.0),) * 2, (False, False)),
}


def mapped(case: str) -> AMRHierarchy:
    shape, bounds, periodic = CASES[case]
    mesh = AMRHierarchy(shape, bounds, periodic=periodic, map=case.removesuffix("3d"))
    mesh.add_patch(level=1, box=tuple((n // 2 // 2 * 2, n) for n in shape))
    mesh.allocate_field("q", centering="node", halo=2)
    return mesh


def markers(mesh: AMRHierarchy, count: int = 500) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    lower = np.array([lo for lo, _ in mesh.bounds])[:, None]
    length = np.array([hi - lo for lo, hi in mesh.bounds])[:, None]
    points = lower + length * rng.uniform(0.001, 0.999, (mesh.ndim, count))
    return points, rng.normal(1.0, 0.5, count)


@pytest.mark.parametrize("logical", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_the_patch_deposit_and_gather_are_the_composite_ones(case, logical) -> None:
    mesh = mapped(case)
    points, charge = markers(mesh)
    given = points if logical else np.stack(mesh.physical_points(tuple(points)))
    nodes = CompositeNodes(mesh)
    expected = nodes.deposit(points, charge, logical=True)
    mesh.deposit(*given, charge, "q", logical=logical)
    mesh.accumulate_halos("q")
    found = nodes.from_patches("q")
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-12)
    assert found.sum() == pytest.approx(charge.sum(), rel=1e-13)
    # the gather is the transpose of the deposit
    values = np.random.default_rng(4).normal(size=nodes.num_nodes)
    values = nodes.reduction @ values[: nodes.reduction.shape[1]]
    nodes.to_patches(values, "q")
    mesh.exchange_halos("q")
    gathered = mesh.interpolate(*given, "q", logical=logical)
    assert gathered @ charge == pytest.approx(values @ expected, rel=1e-11)


@pytest.mark.parametrize("degree", [2, 3])
def test_the_wider_splines_keep_the_charge_and_are_transposes(degree) -> None:
    mesh = mapped("annulus")
    points, charge = markers(mesh)
    rng = np.random.default_rng(8)
    fields = [rng.normal(size=p.field("q").local.shape) for p in mesh.patches]
    for patch, values in zip(mesh.patches, fields, strict=True):
        patch.field("q").local[...] = values
    gathered = mesh.interpolate(*points, "q", splines=degree, logical=True)
    mesh.deposit(*points, charge, "q", splines=degree, logical=True)
    deposited = [np.array(p.field("q").local) for p in mesh.patches]
    assert sum(d.sum() for d in deposited) == pytest.approx(charge.sum(), rel=1e-13)
    pairing = sum(np.vdot(f, d) for f, d in zip(fields, deposited, strict=True))
    assert gathered @ charge == pytest.approx(pairing, rel=1e-11)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_the_identity_map_is_the_cartesian_deposit(degree) -> None:
    results = []
    for given in (None, "identity"):
        mesh = AMRHierarchy((8, 6), ((1.0, 2.0), (0.0, 1.0)), map=given)
        mesh.add_patch(level=1, box=((4, 12), (4, 10)))
        mesh.allocate_field("q", centering="node", halo=2)
        points, charge = markers(mesh)
        mesh.deposit(*points, charge, "q", splines=degree)
        gathered = mesh.interpolate(*points, "q", splines=degree)
        results.append((CompositeNodes(mesh).from_patches("q"), gathered))
    for plain, identity in zip(*results, strict=True):
        assert np.array_equal(plain, identity)


def test_a_uniform_density_comes_out_of_the_mapped_volumes() -> None:
    """Charges sampled uniformly in the physical area over the volumes: a constant."""
    mesh = mapped("annulus")
    # a lattice of the logical cells weighted with det DF: a uniform physical density
    r = 1.0 + (np.arange(160) + 0.5) / 160
    t = TURN * (np.arange(320) + 0.5) / 320
    r, t = (a.ravel() for a in np.meshgrid(r, t, indexing="ij"))
    mesh.deposit(r, t, r * TURN / (160 * 320), "q", logical=True)
    mesh.accumulate_halos("q")
    nodes = CompositeNodes(mesh)
    charge = nodes.reduction.T @ nodes.from_patches("q")
    volumes = nodes.reduction.T @ nodes.volumes
    # (one of the two images of a node on the periodic seam holds both shares)
    held = volumes > 0.0
    density = charge[held] / volumes[held]
    # a cell gives each corner a quarter of its volume: second order inside, where the
    # two sides cancel, and first order at the refinement interface and on the walls
    radius = np.hypot(*nodes.coordinates.T) * nodes.volumes
    radius = np.asarray(nodes.reduction.T @ radius)
    radius = radius[held] / volumes[held]
    wall = (radius < 1.0 + 1e-9) | (radius > 2.0 - 1e-9)
    assert wall.any() and not wall.all()
    np.testing.assert_allclose(density[~wall], 1.0, rtol=1e-2)
    np.testing.assert_allclose(density[wall], 1.0, rtol=2.5e-2)
    assert not charge[~held].any()


@pytest.mark.parametrize("case", ["annulus", "tokamak", "tokamak3d", "core_disc"])
def test_a_marker_outside_the_domain_deposits_and_gathers_nothing(case) -> None:
    mesh = mapped(case)
    points, _ = markers(mesh, 50)
    # points of the wall and beyond it, seen from the middle of the section
    points[0] = 1.0 if case != "annulus" else 2.0
    x = np.stack(mesh.physical_points(tuple(points)))
    middle = np.stack(mesh.physical_points(tuple(0.0 * points + 0.5)))
    if case == "tokamak3d":
        points[0] = points[1] = 0.5
        middle = np.stack(mesh.physical_points(tuple(points)))
    elif case == "annulus":
        middle = 0.0 * x
    x = middle + 1.01 * (x - middle)
    assert (mesh.locate(*x) == -1).all()
    assert (mesh.owner(*x, "q") == -1).all()
    mesh.deposit(*x, np.ones(50), "q")
    assert all(not p.field("q").local.any() for p in mesh.patches)
    for patch in mesh.patches:
        patch.field("q").local[...] = 1.0
    assert not mesh.interpolate(*x, "q").any()


def test_a_marker_on_the_wall_of_the_disc_is_inside() -> None:
    mesh = mapped("core_disc")
    angle = np.linspace(0.0, TURN, 400, endpoint=False)
    x = np.cos(angle), np.sin(angle)
    assert (mesh.locate(*x) >= 0).all()
    mesh.deposit(*x, np.ones(400), "q")
    mesh.accumulate_halos("q")
    assert CompositeNodes(mesh).from_patches("q").sum() == pytest.approx(400.0)


@pytest.mark.parametrize("mapping", [ColellaMap(2, amplitude=0.1), CoreDiscMap(2)])
def test_the_inverse_of_a_point_does_not_depend_on_the_others(mapping) -> None:
    """The owner of a marker is found in other batches than its deposit."""
    rng = np.random.default_rng(1)
    logical = rng.uniform(0.0, 1.0, (2, 3000))
    logical[0, :300] = 0.5  # on block faces
    logical[1, 300:600] = 1.0 / 3.0  # on a kink of the disc
    physical = np.stack(mapping.physical(tuple(logical)))
    together = np.stack(mapping.inverse(tuple(physical)))
    for size in (1, 7, 100):
        parts = [
            np.stack(mapping.inverse(tuple(physical[:, i : i + size])))
            for i in range(0, 700, size)
        ]
        assert np.array_equal(np.hstack(parts)[:, :700], together[:, :700])


def test_no_markers_and_the_logical_locate() -> None:
    mesh = mapped("tokamak")
    empty = np.empty(0)
    mesh.deposit(empty, empty, empty, "q")
    assert mesh.interpolate(empty, empty, "q").shape == (0,)
    points, _ = markers(mesh)
    physical = mesh.physical_points(tuple(points))
    assert np.array_equal(mesh.locate(*points, logical=True), mesh.locate(*physical))


def test_device_markers_are_taken_in_logical_coordinates(monkeypatch) -> None:
    mesh = mapped("annulus")
    points, _ = markers(mesh)
    monkeypatch.setattr(xp, "is_gpu", lambda *_: True)
    with pytest.raises(NotImplementedError, match="logical=True"):
        mesh.logical_points(tuple(points))


@pytest.mark.skipif(
    shutil.which("mpirun") is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)
@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_the_ranks_give_what_one_rank_gives(ranks) -> None:
    job = Path(__file__).with_name("_mpi_mapped_markers_job.py")
    env = os.environ.copy()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    command = ["mpirun", "-n", str(ranks), "--oversubscribe", sys.executable, str(job)]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=300, check=False, env=env
    )
    assert "MPI_JOB_OK" in result.stdout, result.stdout[-2000:] + result.stderr[-3000:]


@pytest.mark.parametrize("case", list(CASES))
def test_a_marker_on_a_wall_is_inside(case) -> None:
    """The way back to logical coordinates rounds; the charge on the wall is kept."""
    mesh = mapped(case)
    rng = np.random.default_rng(8)
    bounds = np.array(mesh.bounds)
    for axis, periodic in enumerate(mesh.periodic):
        for side in () if periodic else (0, 1):
            points = rng.uniform(bounds[:, :1], bounds[:, 1:], (mesh.ndim, 400))
            points[axis] = bounds[axis, side]
            physical = mesh.physical_points(tuple(points))
            assert (mesh.locate(*physical) >= 0).all()
            mesh.deposit(*physical, np.ones(400), "q")
            mesh.accumulate_halos("q")
            total = CompositeNodes(mesh).from_patches("q").sum()
            assert total == pytest.approx(400.0, rel=1e-12)


@pytest.mark.parametrize("version", ["numpy", "cpp", "pyccel", "cuda"])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_a_marker_on_the_face_of_another_rank_s_block_is_deposited(
    ndim, version, monkeypatch
) -> None:
    """The owner of a marker on a face may differ from the kernel's cell by round-off.

    `AMRHierarchy.locate` divides by the spacing and the kernels multiply by its inverse,
    so next to a face the kernel can find the cell on the other side. On a Cartesian
    hierarchy of two blocks, the upper one is given to another rank (-2 in the leaf map).
    """
    import importlib

    if version != "numpy" and shutil.which("g++") is None:
        pytest.skip("needs a compiler")
    shape = (12,) + (4,) * (ndim - 1)
    boxes = [
        ((0, 6),) + ((0, 4),) * (ndim - 1),
        ((6, 12),) + ((0, 4),) * (ndim - 1),
    ]
    mesh = AMRHierarchy(shape, ((0.0, 1.0),) * ndim, base_boxes=boxes)
    mesh.allocate_field("q", centering="node", halo=1)
    calls = {}
    for name in ("scatter", "gather"):
        module = importlib.import_module(f"patchwork.kernels.{name}_patches_{ndim}d")

        def spy(*args, name=name, kernel=module.kernel):
            calls[name] = (kernel, args)
            return kernel(*args)

        monkeypatch.setattr(module, "kernel", spy)
    face = 0.5
    points = np.full((ndim, 4), 0.4)
    points[0] = [face, np.nextafter(face, 1.0), 0.75, 0.1]
    mesh.deposit(*points, np.ones(4), "q")
    mesh.interpolate(*points, "q")
    for name, (kernel, args) in calls.items():
        # both take the leaf map before the five arrays of the patches and the field
        scatter = name == "scatter"
        leaf, field = (7, 12) if scatter else (6, 11)
        leaf_map = np.where(args[leaf] == 1, -2, args[leaf]).astype(args[leaf].dtype)
        assert set(np.unique(leaf_map)) == {-2, 0}
        for chosen, wrong in ([0, 1, 3], False), ([2], True):
            given = list(args)
            given[0] = args[0][:, chosen].copy(order="C")
            given[leaf] = leaf_map
            status = given[-1] = np.zeros(1, dtype=np.int64)
            result = np.zeros_like(args[field]) if scatter else np.zeros(len(chosen))
            if scatter:
                given[1], given[field] = np.ones(len(chosen)), result
            else:
                given[field], given[-2] = np.ones_like(args[field]), result
            if version == "cuda":
                emulate_cuda_kernel(
                    kernel.cuda_kernel.instantiate(Real=float),
                    *given,
                    n_threads=len(chosen),
                )
            else:
                kernel.host_kernel.kernel.get(version)(*given)
            assert bool(status[0]) == wrong, (name, chosen)
            expected = 0.0 if wrong else float(len(chosen))
            assert result.sum() == pytest.approx(expected, rel=1e-14), (name, chosen)
