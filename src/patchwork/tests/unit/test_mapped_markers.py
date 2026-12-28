"""Marker deposit and gather, patch by patch, on mapped hierarchies."""

from __future__ import annotations

import importlib
import importlib.util
import itertools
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

from patchwork import (
    AMRHierarchy,
    ColellaMap,
    CompositeCells,
    CompositeNodes,
    CoreDiscMap,
)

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


@pytest.mark.parametrize("case", CASES)
def test_the_composite_deposit_takes_logical_float32_points(case) -> None:
    mesh = mapped(case)
    points, charge = markers(mesh)
    points, charge = points.astype(np.float32), charge.astype(np.float32)
    nodes = CompositeNodes(mesh)
    expected = nodes.deposit(points.astype(float), charge.astype(float), logical=True)
    assert np.array_equal(nodes.deposit(points, charge, logical=True), expected)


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


@pytest.mark.slow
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


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("case", list(CASES))
def test_a_marker_on_a_wall_is_inside(case, dtype) -> None:
    """The way back to logical coordinates rounds; the charge on the wall is kept."""
    mesh = mapped(case)
    rng = np.random.default_rng(8)
    bounds = np.array(mesh.bounds)
    for axis, periodic in enumerate(mesh.periodic):
        for side in () if periodic else (0, 1):
            points = rng.uniform(bounds[:, :1], bounds[:, 1:], (mesh.ndim, 400))
            points[axis] = bounds[axis, side]
            physical = [x.astype(dtype) for x in mesh.physical_points(tuple(points))]
            assert (mesh.locate(*physical) >= 0).all()
            assert (mesh.owner(*physical, "q") >= 0).all()
            nodes = CompositeNodes(mesh)
            load = nodes.deposit(np.stack(physical), np.ones(400))
            assert load.sum() == pytest.approx(400.0, rel=1e-12)
            cells = CompositeCells(mesh)
            assert cells.deposit(np.stack(physical), np.ones(400)).sum() == 400.0
            for patch in mesh.patches:
                patch.field("q").local_with_halos[...] = 1.0
            np.testing.assert_allclose(
                mesh.interpolate(*physical, "q"), 1.0, rtol=1e-12
            )
            mesh.deposit(*physical, np.ones(400), "q")
            mesh.accumulate_halos("q")
            total = CompositeNodes(mesh).from_patches("q").sum()
            assert total == pytest.approx(400.0, rel=1e-12)


VERSIONS = ["numpy", "cpp", "pyccel", "cuda"]
# some versions write the rule for a cell out per axis: every axis of every dimension
AXES = [(ndim, axis) for ndim in (1, 2, 3) for axis in range(ndim)]


def along(axis: int, ndim: int, value, other) -> tuple:
    """``value`` on ``axis`` and ``other`` on the rest."""
    return tuple(value if a == axis else other for a in range(ndim))


def patch_kernel(name: str, ndim: int, version: str):
    """One version of ``scatter_patches`` or ``gather_patches``, as a function."""
    if version != "numpy" and shutil.which("g++") is None:
        pytest.skip("needs a compiler")
    module = importlib.import_module(f"patchwork.kernels.{name}_patches_{ndim}d")
    if version != "cuda":
        return module, module.kernel.host_kernel.kernel.get(version)
    instance = module.kernel.cuda_kernel.instantiate(Real=float)
    return module, lambda *args: emulate_cuda_kernel(
        instance, *args, n_threads=args[0].shape[1]
    )


def use(monkeypatch, ndim: int, version: str) -> None:
    """Have `deposit` and `interpolate` run one version of their kernels."""
    for name in ("scatter", "gather"):
        module, kernel = patch_kernel(name, ndim, version)
        monkeypatch.setattr(module, "kernel", kernel)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(("ndim", "axis"), AXES)
def test_a_marker_on_the_upper_wall_is_kept_for_every_mesh_size(
    ndim, axis, version, monkeypatch
) -> None:
    """The wall is at a rounded number of cells, on some sizes just above the last one."""
    use(monkeypatch, ndim, version)
    sizes = range(4, 200) if ndim == 1 else (12, 49, 98, 103)
    for bounds in ((0.0, 1.0), (1.0, 1.7), (-0.3, 0.4)):
        for size in sizes:
            mesh = AMRHierarchy(
                along(axis, ndim, size, 4), along(axis, ndim, bounds, (0.0, 1.0))
            )
            mesh.allocate_field("q", centering="node", halo=1)
            points = np.full((ndim, 4), 0.3)
            low, high = bounds
            points[axis] = high, low, np.nextafter(high, 9.0), np.nextafter(low, -9.0)
            assert (mesh.locate(*points) >= 0).tolist() == [True, True, False, False]
            mesh.deposit(*points, np.ones(4), "q")
            total = sum(p.field("q").local.sum() for p in mesh.patches)
            assert total == pytest.approx(2.0, rel=1e-13), (bounds, size)
            for patch in mesh.patches:
                patch.field("q").local_with_halos[...] = 1.0
            found = mesh.interpolate(*points, "q")
            np.testing.assert_allclose(found, [1.0, 1.0, 0.0, 0.0], atol=1e-13)


def test_a_marker_on_the_wall_of_an_annulus_is_kept_for_every_mesh_size() -> None:
    angle = np.linspace(0.0, 6.0, 50)
    for size in range(4, 60):
        mesh = AMRHierarchy(
            (size, 8), ((1.0, 1.7), (0.0, TURN)), periodic=(False, True), map="annulus"
        )
        mesh.allocate_field("q", centering="node", halo=1)
        logical = np.full(50, 1.7), angle
        for given in (logical, mesh.physical_points(logical)):
            mesh.deposit(*given, np.ones(50), "q", logical=given is logical)
            total = sum(p.field("q").local.sum() for p in mesh.patches)
            assert total == pytest.approx(50.0, rel=1e-13), size


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(("ndim", "axis"), AXES)
@pytest.mark.parametrize("periodic", [False, True])
def test_the_kernels_and_the_owner_choose_the_same_cell(
    ndim, axis, version, periodic
) -> None:
    """Next to a face too: a kernel that found the other side would refuse the marker.

    On a hierarchy of two blocks, one of them is given to another rank (-2 in the map of
    the patches); the markers that `locate` puts into the other one are all taken.
    """
    calls = {}
    kernels = {n: patch_kernel(n, ndim, version)[1] for n in ("scatter", "gather")}
    with pytest.MonkeyPatch.context() as patched:
        for name in ("scatter", "gather"):
            module = importlib.import_module(
                f"patchwork.kernels.{name}_patches_{ndim}d"
            )
            patched.setattr(
                module, "kernel", lambda *args, name=name: calls.update({name: args})
            )
        for size in (12, 24, 48, 98, 14, 22):
            for lower, upper in ((0.0, 1.0), (1.0, 1.7)):
                half = size // 2
                mesh = AMRHierarchy(
                    along(axis, ndim, size, 4),
                    along(axis, ndim, (lower, upper), (0.0, 1.0)),
                    base_boxes=[
                        along(axis, ndim, part, (0, 4))
                        for part in ((0, half), (half, size))
                    ],
                    periodic=along(axis, ndim, periodic, False),
                )
                mesh.allocate_field("q", centering="node", halo=1)
                face = lower + 0.5 * (upper - lower)
                near = [face]
                for _ in range(3):
                    near = [
                        np.nextafter(near[0], -9.0),
                        *near,
                        np.nextafter(near[-1], 9.0),
                    ]
                near += [lower, upper, np.nextafter(upper, 0.0)]
                if periodic:
                    turn = upper - lower
                    near += [x + n * turn for x in near for n in (-2, -1, 1, 3)]
                points = np.full((ndim, len(near)), 0.4)
                points[axis] = near
                located = mesh.locate(*points)
                assert set(located) == {0, 1}
                assert np.array_equal(mesh.owner(*points, "q"), 0 * located)
                mesh.deposit(*points, np.ones(len(near)), "q")
                mesh.interpolate(*points, "q")
                for name, args in calls.items():
                    # the map of the patches is before the five arrays of the blocks
                    scatter = name == "scatter"
                    leaf, field = (7, 12) if scatter else (6, 11)
                    for block in (0, 1):
                        given = list(args)
                        given[leaf] = np.where(args[leaf] == block, block, -2).astype(
                            args[leaf].dtype
                        )
                        for chosen in (located == block, located != block):
                            count = int(chosen.sum())
                            given[0] = args[0][:, chosen].copy(order="C")
                            status = given[-1] = np.zeros(1, dtype=np.int64)
                            result = np.zeros(args[field].size if scatter else count)
                            if scatter:
                                given[1], given[field] = np.ones(count), result
                            else:
                                given[field] = np.ones_like(args[field])
                                given[-2] = result
                            kernels[name](*given)
                            mine = bool(chosen[located == block].any())
                            assert bool(status[0]) != mine, (name, size, block)
                            expected = float(count) if mine else 0.0
                            assert result.sum() == pytest.approx(expected, rel=1e-13)


@pytest.mark.parametrize("version", VERSIONS)
def test_a_marker_on_an_edge_of_a_gap_goes_to_the_block_across(
    version, monkeypatch
) -> None:
    """In 3D, across x, y, z, two of them and all three."""
    use(monkeypatch, 3, version)
    mesh = AMRHierarchy((6,) * 3, ((0.0, 1.0),) * 3, base_boxes=[((0, 2),) * 3])
    mesh.allocate_field("q", centering="node", halo=1)
    for axes in itertools.product((False, True), repeat=3):
        point = np.where(axes, 1.0 / 3.0, 0.2)[:, None]
        mesh.deposit(*point, np.ones(1), "q")
        values = mesh.patches[0].field("q").local
        assert values.sum() == pytest.approx(1.0, rel=1e-13), axes
        # all of it on the last nodes of the axes that are crossed
        for axis in range(3):
            if axes[axis]:
                assert np.take(values, -1, axis).sum() == pytest.approx(1.0, rel=1e-13)
        mesh.patches[0].field("q").local_with_halos[...] = 1.0
        assert mesh.interpolate(*point, "q")[0] == pytest.approx(1.0, rel=1e-13), axes


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("logical", [False, True])
def test_a_marker_that_is_not_finite_does_nothing(case, logical) -> None:
    mesh = mapped(case)
    points, _ = markers(mesh, 4)
    if not logical:
        points = np.stack(mesh.physical_points(tuple(points)))
    for axis in range(mesh.ndim):
        for bad in (np.nan, np.inf, -np.inf):
            given = points.copy()
            given[axis, 1] = bad
            kept = np.array([True, False, True, True])
            for degree in (1, 2):
                options = {"splines": degree, "logical": logical}
                with np.errstate(invalid="ignore"):
                    assert ((mesh.locate(*given, logical=logical) >= 0) == kept).all()
                    owner = mesh.owner(*given, "q", logical=logical)
                    mesh.deposit(*given, np.ones(4), "q", **options)
                    total = sum(p.field("q").local.sum() for p in mesh.patches)
                    for patch in mesh.patches:
                        patch.field("q").local_with_halos[...] = 1.0
                    found = mesh.interpolate(*given, "q", **options)
                assert np.array_equal(owner, np.where(kept, 0, -1))
                assert total == pytest.approx(3.0, rel=1e-12)
                np.testing.assert_allclose(found, kept, atol=1e-12)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_a_marker_on_the_seam_of_an_annulus(degree) -> None:
    mesh = mapped("annulus")
    seam = [0.0, TURN, np.nextafter(TURN, 0.0), -1e-17, -TURN, 3 * TURN]
    results = []
    for angle in seam:
        mesh.deposit([1.3], [angle], np.ones(1), "q", splines=degree, logical=True)
        mesh.accumulate_halos("q")
        nodes = CompositeNodes(mesh)
        # the two images of a node of the seam are one
        results.append(nodes.reduction.T @ nodes.from_patches("q"))
        assert results[-1].sum() == pytest.approx(1.0, rel=1e-13)
        if degree == 1:  # the wider splines are one-sided at the seam
            np.testing.assert_allclose(results[-1], results[0], atol=1e-12)


def test_the_owner_of_logical_points() -> None:
    """The annulus's logical radius and angle are not its physical coordinates."""
    mesh = mapped("annulus")
    points, _ = markers(mesh)
    physical = mesh.physical_points(tuple(points))
    assert (mesh.owner(*points, "q", logical=True) == 0).all()
    assert np.array_equal(
        mesh.owner(*points, "q", logical=True), mesh.owner(*physical, "q")
    )
    assert (mesh.owner(*points, "q") == -1).any()


def test_logical_points_are_not_inverted(monkeypatch) -> None:
    """So they may be on the device, where the inverse maps do not run."""
    mesh = mapped("annulus")
    points, charge = markers(mesh)

    def refuse(*_):
        raise AssertionError("logical points were inverted")

    monkeypatch.setattr(type(mesh), "logical_points", refuse)
    for degree in (1, 2):
        mesh.deposit(*points, charge, "q", splines=degree, logical=True)
        mesh.interpolate(*points, "q", splines=degree, logical=True)
    mesh.locate(*points, logical=True)
    mesh.owner(*points, "q", logical=True)
    mesh.migrate(*points, charge, name="q", logical=True)
    CompositeNodes(mesh).deposit(points, charge, logical=True)


@pytest.mark.parametrize(("dtype", "beyond"), [(np.float64, 1e-12), (np.float32, 1e-4)])
@pytest.mark.parametrize("case", ["annulus", "tokamak", "core_disc"])
def test_a_marker_beyond_its_rounding_is_outside(case, dtype, beyond) -> None:
    mesh = mapped(case)
    points, _ = markers(mesh, 400)
    points[0] = mesh.bounds[0][1]
    wall = np.stack(mesh.physical_points(tuple(points)))
    middle = np.zeros((2, 1))
    if case != "annulus":
        middle = np.stack(mesh.physical_points((np.full(1, 0.5), np.full(1, 0.5))))
    # the section's size is about 1, and the coordinates are up to a few times that
    reach = 1.0 + 40 * beyond
    outside = (middle + reach * (wall - middle)).astype(dtype)
    assert (mesh.locate(*outside) == -1).all()


@pytest.mark.parametrize("case", CASES)
def test_the_leaf_cell_of_a_physical_point_is_that_of_its_logical_one(case) -> None:
    mesh = mapped(case)
    points, _ = markers(mesh, 400)
    cells = CompositeCells(mesh)
    size = [
        (hi - lo) / n
        for (lo, hi), n in zip(mesh.bounds, cells.owner.shape, strict=True)
    ]
    lattice = (points.T - [lo for lo, _ in mesh.bounds]) // size
    expected = cells.owner[tuple(lattice.astype(int).T)]
    found = cells.locate(np.stack(mesh.physical_points(tuple(points))))
    np.testing.assert_array_equal(found, expected)
