"""The fused marker deposit: one compiled call, edges and fallbacks.

The fast deposit of `AMRHierarchy.deposit` is one ``scatter_patches_*`` call of
patchwork over the flat blocks of all patches, on the logical coordinates. These
tests cover its edge classes, the NumPy fallback, the OpenMP builds and the
refusals it keeps (replicated fields).
"""

from __future__ import annotations

import itertools
import os
import subprocess
import sys
from pathlib import Path

import cunumpy as xp
import numpy as np
import pytest
from maybempi import MPI

import patchwork
from patchwork import AMRHierarchy, function_tags, marker_counts
from patchwork.spaces.nodes import CompositeNodes

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()

SERIAL = pytest.mark.skipif(SIZE > 1, reason="a single-rank hierarchy")

HIERARCHY = """
import numpy as np
from patchwork import AMRHierarchy
mesh = AMRHierarchy(base_shape=(16, 12), periodic=(False, True))
mesh.add_patch(level=1, box=((4, 14), (0, 24)))
mesh.add_patch(level=2, box=((8, 12), (4, 12)))
mesh.allocate_field("q", centering="node", halo=1)
rng = np.random.default_rng(7)
x = rng.uniform(0.0, 1.0, 40000)
y = rng.uniform(0.0, 1.0, 40000)
q = rng.normal(size=40000)
"""


def _hierarchy(ndim: int = 2, **kwargs) -> AMRHierarchy:
    if ndim == 2:
        mesh = AMRHierarchy(base_shape=(16, 12), periodic=(False, True), **kwargs)
        mesh.add_patch(level=1, box=((4, 14), (0, 24)))
        mesh.add_patch(level=2, box=((8, 12), (4, 12)))
        mesh.allocate_field("q", centering="node", halo=1)
        return mesh
    if ndim == 1:
        mesh = AMRHierarchy(base_shape=(20,), periodic=(True,), **kwargs)
        mesh.add_patch(level=1, box=((2, 18),))
        mesh.add_patch(level=2, box=((6, 12),))
        mesh.allocate_field("q", centering="node", halo=1)
        return mesh
    mesh = AMRHierarchy(base_shape=(8, 8, 8), periodic=(True, False, False), **kwargs)
    mesh.add_patch(level=1, box=((2, 6), (2, 6), (2, 6)))
    mesh.allocate_field("q", centering="node", halo=1)
    return mesh


def _markers(ndim: int, count: int = 500) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    points = rng.uniform(0.0, 1.0, (ndim, count))
    # corners, faces, edges and the periodic seam, then a point outside
    special = list(itertools.product((0.0, 1.0), repeat=ndim))
    for axis in range(ndim):
        for face in (0.0, 1.0):
            p = [0.5] * ndim
            p[axis] = face
            special.append(tuple(p))
        p = [-0.2] * ndim
        p[axis] = 0.5
        special.append(tuple(p))
    special = np.array(special)
    for axis in range(ndim):
        points[axis, : len(special)] = special[:, axis]
    charges = rng.normal(size=count)
    charges[::13] = 0.0
    charges[1::19] = -3.0
    return points, charges


def _scatter(kernel):
    calls = []

    def wrapper(*args, **kwargs):
        calls.append(1)
        return kernel(*args, **kwargs)

    wrapper.calls = calls
    return wrapper


@SERIAL
def test_one_compiled_call_per_deposit(monkeypatch) -> None:
    import patchwork.kernels.scatter_patches_2d as kernel_module

    original = kernel_module.kernel
    spy = _scatter(original)
    monkeypatch.setattr(kernel_module, "kernel", spy)
    mesh = _hierarchy(2)
    points, charges = _markers(2)
    mesh.deposit(*points, charges, "q")
    assert len(spy.calls) == 1
    mesh.deposit(*points, charges, "q", reset=False)
    assert len(spy.calls) == 2


@SERIAL
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_edges_match_the_composite_deposit(ndim: int) -> None:
    mesh = _hierarchy(ndim)
    points, charges = _markers(ndim)
    nodes = CompositeNodes(mesh)
    mesh.deposit(*points, charges, "q")
    mesh.accumulate_halos("q")
    found = nodes.from_patches("q")
    expected = nodes.deposit(points, charges)
    np.testing.assert_allclose(found, expected, rtol=1e-14, atol=1e-14)
    # charge exact to round-off, also with negative and zero weights; the
    # markers outside the bounded face deposit nothing
    assert found.sum() == pytest.approx(float(expected.sum()), rel=1e-12, abs=1e-10)


@SERIAL
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_no_markers_and_one_marker(ndim: int) -> None:
    mesh = _hierarchy(ndim)
    empty = np.empty((ndim, 0))
    mesh.deposit(*empty, np.empty(0), "q")
    assert all(not np.any(p.field("q").local_with_halos) for p in mesh.local_patches)
    mesh.deposit(*empty, np.empty(0), "q", reset=False)
    one = np.full((ndim, 1), 0.5)
    mesh.deposit(*one, np.array([2.0]), "q")
    mesh.accumulate_halos("q")
    assert CompositeNodes(mesh).from_patches("q").sum() == pytest.approx(2.0)
    mesh.deposit(*empty, np.empty(0), "q")  # reset clears it again
    assert CompositeNodes(mesh).from_patches("q").sum() == pytest.approx(0.0)


@SERIAL
def test_marker_dtypes_arrays_and_immutability() -> None:
    mesh = _hierarchy(2)
    points, charges = _markers(2)
    expected = CompositeNodes(mesh).deposit(points, charges)
    mesh.deposit(*points, charges, "q")
    mesh.accumulate_halos("q")
    baseline = CompositeNodes(mesh).from_patches("q")
    np.testing.assert_allclose(baseline, expected, atol=1e-12)

    single = (points.astype(np.float32), charges.astype(np.float32))
    mesh.deposit(*single[0], single[1], "q")
    mesh.accumulate_halos("q")
    np.testing.assert_allclose(
        CompositeNodes(mesh).from_patches("q"),
        CompositeNodes(mesh).deposit(single[0].astype(float), single[1].astype(float)),
        atol=1e-12,
    )

    # non-contiguous coordinates, Fortran order and read-only inputs are not mutated
    stretch = np.empty((2, points.shape[1] * 2))
    stretch[:, ::2] = points
    stretch[:, 1::2] = 0.0
    strided = stretch[:, ::2]
    stored = np.asfortranarray(np.vstack([points, points]))
    readonly = points.copy()
    readonly.flags.writeable = False
    charges_readonly = charges.copy()
    charges_readonly.flags.writeable = False
    for p in (strided, stored[:2], readonly):
        mesh.deposit(p[0], p[1], charges, "q")
        mesh.accumulate_halos("q")
        np.testing.assert_allclose(
            CompositeNodes(mesh).from_patches("q"), expected, atol=1e-12
        )
    before = readonly.copy()
    mesh.deposit(readonly[0], readonly[1], charges_readonly, "q")
    assert np.array_equal(readonly, before)
    assert np.array_equal(charges_readonly, charges)


@SERIAL
def test_nonfinite_and_subnormal_markers_follow_the_composite_deposit() -> None:
    mesh = _hierarchy(2)
    nodes = CompositeNodes(mesh)
    # NaN and infinite positions deposit nothing; NaN and infinite charges give
    # the same non-finite nodes as the composite path
    points = (np.array([0.5, np.nan, np.inf, -np.inf]), np.full(4, 0.5))
    charges = np.ones(4)
    mesh.deposit(*points, charges, "q")
    mesh.accumulate_halos("q")
    np.testing.assert_allclose(
        nodes.from_patches("q"), nodes.deposit(points, charges), equal_nan=True
    )
    charges = np.array([np.nan, np.inf, -np.inf, 1.0])
    points = (np.full(4, 0.5), np.full(4, 0.5))
    mesh.deposit(*points, charges, "q")
    mesh.accumulate_halos("q")
    np.testing.assert_allclose(
        nodes.from_patches("q"), nodes.deposit(points, charges), equal_nan=True
    )

    # a negative subnormal on the periodic seam wraps like the composite path;
    # the cell index is limited from below too, and large finite positions
    # outside the supported range deposit nothing in both paths
    line = AMRHierarchy((4,), bounds=((0.0, 4.0),), periodic=(True,))
    line.allocate_field("q", centering="node", halo=1)
    points = (
        np.array([np.nextafter(0.0, -1.0), -1e-323, -1e-16, 1e100, 1e300, -1e300]),
    )
    charges = np.array([1.0, 2.0, 3.0, 1.5, 2.5, -4.0])
    line.deposit(*points, charges, "q")
    line.accumulate_halos("q")
    found = CompositeNodes(line).from_patches("q")
    expected = CompositeNodes(line).deposit(points, charges)
    np.testing.assert_allclose(found, expected, rtol=1e-14, atol=1e-14)
    assert found.sum() == pytest.approx(1.0 + 2.0 + 3.0 + 1.5, rel=1e-12)
    assert np.abs(found).max() <= 1.0 + 2.0 + 3.0 + 1.5 + 1e-12


@SERIAL
def test_numpy_fallback_gives_the_same_field() -> None:
    mesh = _hierarchy(2)
    points, charges = _markers(2)
    # include the periodic seam and markers many periods outside it
    edge = np.array(
        [
            [0.5, 0.25, 0.5, 0.5, 0.5],
            [np.nextafter(0.0, -1.0), 0.0, 1.0, 1e100, 1e300],
        ]
    )
    edge_charges = np.array([1.0, -2.0, 0.5, 1.5, 3.0])
    points = np.concatenate([points, edge], axis=1)
    charges = np.concatenate([charges, edge_charges])
    mesh.deposit(*points, charges, "q")
    mesh.accumulate_halos("q")
    expected = CompositeNodes(mesh).from_patches("q").copy()
    with xp.kernels.use_host_kernel_implementation("numpy"):
        mesh.deposit(*points, charges, "q")
        mesh.accumulate_halos("q")
    np.testing.assert_allclose(
        CompositeNodes(mesh).from_patches("q"), expected, rtol=1e-14, atol=1e-14
    )


@SERIAL
def test_graded_and_cylindrical_hierarchies_match_the_composite_deposit() -> None:
    graded = AMRHierarchy(
        (8, 8), axis_nodes=(np.linspace(0.0, 1.0, 9) ** 2, np.linspace(0.0, 1.0, 9))
    )
    graded.add_patch(level=1, box=((0, 6), (2, 10)))
    graded.allocate_field("q", centering="node", halo=1)
    points, charges = _markers(2, 300)
    graded.deposit(*points, charges, "q")
    graded.accumulate_halos("q")
    graded_nodes = CompositeNodes(graded)
    np.testing.assert_allclose(
        graded_nodes.from_patches("q"),
        graded_nodes.deposit(points, charges),
        rtol=1e-14,
        atol=1e-14,
    )
    values = np.random.default_rng(17).normal(size=graded_nodes.num_nodes)
    graded_nodes.to_patches(values, "q")
    graded.exchange_halos("q")
    np.testing.assert_allclose(
        graded.interpolate(*points, "q"),
        graded_nodes.evaluation(points) @ values,
        rtol=1e-14,
        atol=1e-14,
    )

    rings = AMRHierarchy((8, 8), ((0.0, 1.0), (0.0, 2.0)), geometry="cylindrical")
    rings.add_patch(level=1, box=((2, 6), (2, 6)))
    rings.allocate_field("q", centering="node", halo=1)
    points, charges = _markers(2, 300)
    rings.deposit(*points, charges, "q")
    rings.accumulate_halos("q")
    ring_nodes = CompositeNodes(rings)
    np.testing.assert_allclose(
        ring_nodes.from_patches("q"),
        ring_nodes.deposit(points, charges),
        rtol=1e-14,
        atol=1e-14,
    )
    values = np.random.default_rng(19).normal(size=ring_nodes.num_nodes)
    ring_nodes.to_patches(values, "q")
    rings.exchange_halos("q")
    np.testing.assert_allclose(
        rings.interpolate(*points, "q"),
        ring_nodes.evaluation(points) @ values,
        rtol=1e-14,
        atol=1e-14,
    )


@SERIAL
def test_one_compiled_call_per_gather(monkeypatch) -> None:
    import patchwork.kernels.gather_patches_2d as kernel_module

    original = kernel_module.kernel
    spy = _scatter(original)
    monkeypatch.setattr(kernel_module, "kernel", spy)
    mesh = _hierarchy(2)
    points, _ = _markers(2)
    nodes = CompositeNodes(mesh)
    nodes.to_patches(np.arange(1.0, nodes.num_nodes + 1.0), "q")
    mesh.exchange_halos("q")
    mesh.interpolate(*points, "q")
    assert len(spy.calls) == 1
    mesh.interpolate(*points, "q", times={})
    assert len(spy.calls) == 1  # times falls back to the per-patch path


@SERIAL
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_gather_matches_evaluation_is_the_transpose_and_falls_back(ndim: int) -> None:
    mesh = _hierarchy(ndim)
    nodes = CompositeNodes(mesh)
    rng = np.random.default_rng(13)
    values = rng.normal(size=nodes.num_nodes)
    nodes.to_patches(values, "q")
    mesh.exchange_halos("q")
    points, charges = _markers(ndim)
    got = mesh.interpolate(*points, "q")
    expected = nodes.evaluation(points) @ values
    np.testing.assert_allclose(got, expected, rtol=1e-14, atol=1e-14)

    with xp.kernels.use_host_kernel_implementation("numpy"):
        fallback = mesh.interpolate(*points, "q")
    np.testing.assert_allclose(fallback, got, rtol=1e-14, atol=1e-14)

    seconds: dict = {}
    timed = mesh.interpolate(*points, "q", times=seconds)
    assert seconds
    np.testing.assert_allclose(timed, got, rtol=1e-14, atol=1e-14)

    mesh.deposit(*points, charges, "q")
    mesh.accumulate_halos("q")
    deposited = nodes.from_patches("q")
    assert float(charges @ got) == pytest.approx(
        float(deposited @ values), rel=1e-12, abs=1e-12
    )


@SERIAL
def test_gather_periodic_subnormal_and_huge_positions() -> None:
    line = AMRHierarchy((4,), bounds=((0.0, 4.0),), periodic=(True,))
    line.allocate_field("q", centering="node", halo=1)
    nodes = CompositeNodes(line)
    values = np.arange(1.0, nodes.num_nodes + 1.0)
    nodes.to_patches(values, "q")
    line.exchange_halos("q")
    points = np.array(
        [
            np.nextafter(0.0, -1.0),
            -1e-323,
            -1e-16,
            1e100,
            1e299,
            1e300,
            -1e300,
            np.nan,
            np.inf,
        ]
    )
    got = line.interpolate(points, "q")
    expected = nodes.evaluation(points[None, :7]) @ values
    np.testing.assert_allclose(got[:7], expected, rtol=1e-14, atol=1e-14)
    assert got[7] == 0.0  # non-finite positions gather zero
    assert got[8] == 0.0
    with xp.kernels.use_host_kernel_implementation("numpy"):
        fast_np = line.interpolate(points, "q")
    np.testing.assert_allclose(fast_np, got, rtol=1e-14, atol=1e-14)
    timed = line.interpolate(points, "q", times={})
    np.testing.assert_allclose(timed, got, rtol=1e-14, atol=1e-14)


@SERIAL
def test_gather_empty_one_layouts_and_float32_field() -> None:
    mesh = _hierarchy(2)
    nodes = CompositeNodes(mesh)
    rng = np.random.default_rng(15)
    values = rng.normal(size=nodes.num_nodes)
    nodes.to_patches(values, "q")
    mesh.exchange_halos("q")
    empty = np.empty((2, 0))
    assert mesh.interpolate(*empty, "q").shape == (0,)
    one = np.array([[0.5], [0.5]])
    np.testing.assert_allclose(
        mesh.interpolate(*one, "q"),
        nodes.evaluation(one) @ values,
        rtol=1e-14,
        atol=1e-14,
    )
    points, _ = _markers(2)
    got = mesh.interpolate(*points, "q")
    fortran = np.asfortranarray(points)
    np.testing.assert_allclose(
        mesh.interpolate(fortran[0], fortran[1], "q"), got, rtol=1e-14, atol=1e-14
    )
    padded = np.zeros((2, points.shape[1] + 4))
    padded[:, : points.shape[1]] = points
    strided = padded[:, : points.shape[1]]
    np.testing.assert_allclose(
        mesh.interpolate(strided[0], strided[1], "q"), got, rtol=1e-14, atol=1e-14
    )
    readonly = points.copy()
    readonly.flags.writeable = False
    np.testing.assert_allclose(
        mesh.interpolate(readonly[0], readonly[1], "q"), got, rtol=1e-14, atol=1e-14
    )
    mesh.allocate_field("q32", centering="node", halo=1, dtype=np.float32)
    values32 = values.astype(np.float32)
    nodes.to_patches(values32, "q32")
    mesh.exchange_halos("q32")
    np.testing.assert_allclose(
        mesh.interpolate(*points, "q32"),
        nodes.evaluation(points) @ values32,
        rtol=1e-6,
        atol=1e-6,
    )


@SERIAL
def test_mapped_hierarchy_and_composite_nodes_deposit_the_same() -> None:
    mesh = AMRHierarchy(
        (4, 8),
        ((1.0, 2.0), (0.0, 2.0 * np.pi)),
        periodic=(False, True),
        map="annulus",
    )
    mesh.allocate_field("q", centering="node", halo=1)
    points = np.array([[1.2, 1.5], [0.4, 2.0]])
    charges = np.array([1.0, -0.5])
    nodes = CompositeNodes(mesh)
    deposited = nodes.deposit(points, charges, logical=True)
    assert deposited.sum() == pytest.approx(charges.sum(), rel=1e-13)
    mesh.deposit(*points, charges, "q", logical=True)
    mesh.accumulate_halos("q")
    np.testing.assert_allclose(nodes.from_patches("q"), deposited, atol=1e-14)


@pytest.mark.slow
@SERIAL
@pytest.mark.parametrize("ndim", [2, 3])
def test_openmp_builds_and_threads_agree(ndim: int, tmp_path: Path) -> None:
    if ndim == 2:
        setup = HIERARCHY
        deposit = "mesh.deposit(x, y, q, 'q')"
        charge = "q"
        coordinates = "x, y"
    else:
        setup = """
import numpy as np
from patchwork import AMRHierarchy
mesh = AMRHierarchy(base_shape=(8, 8, 8), periodic=(True, False, False))
mesh.add_patch(level=1, box=((2, 6), (2, 6), (2, 6)))
mesh.allocate_field("q", centering="node", halo=1)
rng = np.random.default_rng(7)
x = rng.uniform(0.0, 1.0, 40000)
y = rng.uniform(0.0, 1.0, 40000)
z = rng.uniform(1e-6, 1 - 1e-6, 40000)
q = rng.normal(size=40000)
"""
        deposit = "mesh.deposit(x, y, z, q, 'q')"
        charge = "q"
        coordinates = "x, y, z"
    script = tmp_path / "run.py"
    script.write_text(
        setup
        + f"""
import sys
import numpy as np
from patchwork.spaces.nodes import CompositeNodes
{deposit}
mesh.accumulate_halos("q")
field = CompositeNodes(mesh).from_patches("q")
mesh.exchange_halos("q")
gathered = mesh.interpolate({coordinates}, name="q")
np.save(sys.argv[1], field)
np.save(sys.argv[2], gathered)
print(field.sum(), {charge}.sum(), gathered.sum())
"""
    )
    src = str(Path(patchwork.__file__).resolve().parents[1])
    outputs = []
    gathered_outputs = []
    for name, env_add in (
        ("serial", {"PATCHWORK_OPENMP": "0"}),
        ("omp1", {"PATCHWORK_OPENMP": "1", "OMP_NUM_THREADS": "1"}),
        ("omp2", {"PATCHWORK_OPENMP": "1", "OMP_NUM_THREADS": "2"}),
        ("omp4", {"PATCHWORK_OPENMP": "1", "OMP_NUM_THREADS": "4"}),
    ):
        env = os.environ.copy()
        env.update(env_add)
        env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
        out = tmp_path / f"{name}.npy"
        out_g = tmp_path / f"{name}_gather.npy"
        result = subprocess.run(
            [sys.executable, str(script), str(out), str(out_g)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        charge_v, total, total_g = (float(v) for v in result.stdout.split())
        assert charge_v == pytest.approx(total, rel=1e-12, abs=1e-10)
        assert np.isfinite(total_g)
        outputs.append(np.load(out))
        gathered_outputs.append(np.load(out_g))
    for other in outputs[1:]:
        np.testing.assert_allclose(other, outputs[0], rtol=1e-12, atol=1e-12)
    for other in gathered_outputs[1:]:
        np.testing.assert_allclose(other, gathered_outputs[0], rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(SIZE == 1, reason="needs several ranks")
def test_more_ranks_than_patches_and_empty_markers() -> None:
    mesh = AMRHierarchy(base_shape=(16, 12), periodic=(False, True), comm=WORLD)
    mesh.add_patch(level=1, box=((0, 32), (0, 24)), ranks=(0,))
    mesh.allocate_field("q", centering="node", halo=1)
    rng = np.random.default_rng(3)
    x = rng.uniform(0.0, 1.0, 200)
    y = rng.uniform(0.0, 1.0, 200)
    q = rng.normal(size=200)
    nodes = CompositeNodes(mesh)
    expected = nodes.deposit(np.array([x, y]), q)
    if WORLD.Get_rank() == 0:
        local = (x, y, q)
    else:
        local = (np.empty(0), np.empty(0), np.empty(0))
    mesh.deposit(*local, "q")
    mesh.accumulate_halos("q")
    np.testing.assert_allclose(
        nodes.from_patches("q"), expected, rtol=1e-14, atol=1e-14
    )
    own = sum(float(p.field("q").local.sum()) for p in mesh.local_patches)
    total = WORLD.allreduce(own, op=MPI.SUM)
    assert total == pytest.approx(float(q.sum()), rel=1e-12, abs=1e-10)
    values = rng.normal(size=nodes.num_nodes)
    nodes.to_patches(values, "q")
    mesh.exchange_halos("q")
    if WORLD.Get_rank() == 0:
        gathered = mesh.interpolate(x, y, "q")
        np.testing.assert_allclose(
            gathered,
            nodes.evaluation(np.array([x, y])) @ values,
            rtol=1e-14,
            atol=1e-14,
        )
    else:
        empty = mesh.interpolate(np.empty(0), np.empty(0), "q")
        assert empty.shape == (0,)


@pytest.mark.skipif(SIZE == 1, reason="needs several ranks")
def test_gather_does_not_exchange_stale_halos() -> None:
    mesh = AMRHierarchy(base_shape=(16, 12), periodic=(False, True), comm=WORLD)
    mesh.add_patch(level=1, box=((0, 32), (0, 24)), ranks=tuple(range(SIZE)))
    mesh.allocate_field("q", centering="node", halo=1)
    nodes = CompositeNodes(mesh)
    values = np.random.default_rng(23).normal(size=nodes.num_nodes)
    nodes.to_patches(values, "q")
    xg, yg = np.meshgrid(np.linspace(0.0, 1.0, 81), np.linspace(0.0, 1.0, 61))
    x, y = xg.ravel(), yg.ravel()
    mine = mesh.owner(x, y, "q") == WORLD.Get_rank()
    lx, ly = x[mine], y[mine]
    before = mesh.interpolate(lx, ly, "q")
    mesh.exchange_halos("q")
    after = mesh.interpolate(lx, ly, "q")
    old = mesh.interpolate(lx, ly, "q", times={})
    # a position in cells rounds by up to 32 eps, and the two paths round it differently
    np.testing.assert_allclose(after, old, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        after,
        nodes.evaluation(np.array([lx, ly])) @ values,
        rtol=1e-12,
        atol=1e-12,
    )
    diff = WORLD.allreduce(
        float(np.max(np.abs(before - after))) if before.size else 0.0, op=MPI.MAX
    )
    assert diff > 1e-12


@pytest.mark.skipif(SIZE == 1, reason="needs several ranks")
def test_split_patches_give_the_composite_nodes() -> None:
    mesh = AMRHierarchy(base_shape=(16, 12), periodic=(False, True), comm=WORLD)
    mesh.add_patch(level=1, box=((0, 32), (0, 24)), ranks=tuple(range(SIZE)))
    mesh.allocate_field("q", centering="node", halo=1)
    rng = np.random.default_rng(4)
    x = rng.uniform(0.0, 1.0, 200)
    y = rng.uniform(0.0, 1.0, 200)
    q = rng.normal(size=200)
    mine = np.arange(q.size) % SIZE == WORLD.Get_rank()
    nx, ny, nq = mesh.migrate(x[mine], y[mine], q[mine], name="q")
    nodes = CompositeNodes(mesh)
    expected = nodes.deposit(np.array([x, y]), q)
    mesh.deposit(nx, ny, nq, "q")
    mesh.accumulate_halos("q")
    np.testing.assert_allclose(
        nodes.from_patches("q"), expected, rtol=1e-14, atol=1e-14
    )
    own = sum(float(p.field("q").local.sum()) for p in mesh.local_patches)
    total = WORLD.allreduce(own, op=MPI.SUM)
    assert total == pytest.approx(float(q.sum()), rel=1e-12, abs=1e-10)


def test_point_matrix_reads_a_pooled_column_view_without_a_copy() -> None:
    """Only ordered contiguous columns of one buffer take the no-copy path."""
    buffer = np.frombuffer(memoryview(bytearray(2 * 64 * 8)), dtype=np.float64)
    positions = buffer.reshape(2, 64)
    positions[0] = np.linspace(0.0, 1.0, 64)
    positions[1] = np.linspace(1.0, 2.0, 64)
    mesh = AMRHierarchy(base_shape=(8, 8))
    points = mesh._point_matrix((positions[0], positions[1]))
    assert np.shares_memory(points, positions)
    np.testing.assert_array_equal(points, positions)
    reversed_points = mesh._point_matrix((positions[1], positions[0]))
    assert not np.shares_memory(reversed_points, positions)
    np.testing.assert_array_equal(
        reversed_points, np.stack([positions[1], positions[0]])
    )
    values = np.linspace(0.0, 1.0, 2 * 64)
    strided = (values[::2], values[1::2])
    strided_points = mesh._point_matrix(strided)
    assert not np.shares_memory(strided_points, values)
    np.testing.assert_array_equal(strided_points, np.stack(strided))


def _uneven_hierarchy(periodic: bool, notch: bool, uneven: bool) -> AMRHierarchy:
    """A small hierarchy with every patch on some ranks, and one rank holding most."""
    boxes = [
        ((0, 8), (0, 8)),
        ((8, 16), (0, 8)),
        ((0, 8), (8, 16)),
        ((8, 16), (8, 16)),
    ]
    if notch:
        boxes = boxes[:3]
    if uneven:
        ranks = [0 if i < len(boxes) - 1 else SIZE - 1 for i in range(len(boxes))]
        fine_rank = 0
    else:
        ranks = [i % SIZE for i in range(len(boxes))]
        fine_rank = SIZE - 1
    mesh = AMRHierarchy(
        base_shape=(16, 16),
        periodic=(False, periodic),
        base_boxes=boxes,
        base_ranks=ranks,
        comm=WORLD,
    )
    box = ((2, 6), (2, 6)) if notch else ((4, 12), (24, 32))
    mesh.add_patch(level=1, box=box, ranks=fine_rank)
    mesh.allocate_field("q", centering="node", halo=1)
    return mesh


@pytest.mark.parametrize(("periodic", "notch"), [(True, False), (False, True)])
@pytest.mark.parametrize("uneven", [True, False], ids=["uneven", "equal"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["f32", "f64"])
def test_uneven_markers_and_patches_give_the_composite_deposit_and_gather(
    periodic: bool, notch: bool, uneven: bool, dtype
) -> None:
    """One rank holds most markers; every rank still joins the deposit and gather."""
    mesh = _uneven_hierarchy(periodic, notch, uneven)
    rng = np.random.default_rng(29)
    x = rng.uniform(0.02, 0.48, 650)
    y = rng.uniform(0.02, 0.48, 650)
    # a dense cluster and a few markers in the other base boxes, with nodes,
    # edges and (for the periodic plane) points one period outside the seam
    x[:500] = rng.normal(0.25, 0.05, 500).clip(0.01, 0.49)
    y[:500] = rng.normal(0.25, 0.05, 500).clip(0.01, 0.49)
    if notch:
        x[500:] = rng.uniform(0.02, 0.48, 150)
        y[500:] = rng.uniform(0.52, 0.98, 150)
    else:
        x[500:] = 0.25
        y[500:] = np.linspace(0.52, 0.98, 150)
        x[-6:] = 0.25
        y[-6:] = [1.0, 1.0 - 1e-12, 1e-12, 0.0, y[-7], 0.5]
        y[-4] = y[-5] + 1.0  # periodic: wraps back into the domain
    charges = rng.normal(0.5, 1.0, x.size).astype(dtype)
    charges[::17] = 0.0
    charges64 = charges.astype(np.float64)
    owners = mesh.owner(x, y, "q")
    mine = owners == WORLD.Get_rank()
    lx, ly, lq = x[mine], y[mine], charges[mine]
    if lx.size:
        assert np.array_equal(
            mesh.owner(lx, ly, "q"), np.full(lx.size, WORLD.Get_rank())
        )
    counts = WORLD.allgather(int(lx.size))
    assert max(counts) > charges.size // 2
    nodes = CompositeNodes(mesh)
    expected = nodes.deposit(np.array([x, y]), charges64)
    mesh.deposit(lx, ly, lq, "q")
    mesh.accumulate_halos("q")
    deposited = nodes.from_patches("q")
    np.testing.assert_allclose(deposited, expected, rtol=1e-13, atol=1e-13)
    assert float(deposited.sum()) == pytest.approx(
        float(charges64.sum()), rel=1e-12, abs=1e-10
    )

    values = np.random.default_rng(31).normal(size=nodes.num_nodes)
    nodes.to_patches(values, "q")
    mesh.exchange_halos("q")
    found = mesh.interpolate(lx, ly, "q")
    if lx.size:
        expected_gather = nodes.evaluation(np.array([lx, ly])) @ values
        np.testing.assert_allclose(found, expected_gather, rtol=1e-13, atol=1e-13)
    else:
        assert found.shape == (0,)
    work = WORLD.allreduce(float(lq.astype(np.float64) @ found), op=MPI.SUM)
    assert work == pytest.approx(float(expected @ values), rel=1e-12, abs=1e-10)


@pytest.mark.parametrize("periodic", [False, True], ids=["nonperiodic", "periodic"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["f32", "f64"])
def test_distributed_3d_deposit_and_gather_keep_the_charge(periodic, dtype) -> None:
    """Ranks with no patches join 3D deposit, accumulation and gather; charge is kept."""
    boxes = [
        ((0, 4), (0, 4), (0, 4)),
        ((4, 8), (0, 4), (0, 4)),
        ((0, 4), (4, 8), (0, 4)),
        ((4, 8), (4, 8), (0, 4)),
        ((0, 4), (0, 4), (4, 8)),
        ((4, 8), (0, 4), (4, 8)),
        ((0, 4), (4, 8), (4, 8)),
        ((4, 8), (4, 8), (4, 8)),
    ]
    ranks = [0, 0, 0, SIZE - 1, 0, 0, 0, SIZE - 1]
    mesh = AMRHierarchy(
        base_shape=(8, 8, 8),
        periodic=(False, periodic, False),
        base_boxes=boxes,
        base_ranks=ranks,
        comm=WORLD,
    )
    box = ((2, 6), (12, 16), (2, 6)) if periodic else ((2, 6), (2, 6), (2, 6))
    mesh.add_patch(level=1, box=box, ranks=0)
    field = "q32" if dtype == np.float32 else "q64"
    mesh.allocate_field(field, centering="node", halo=1, dtype=dtype)
    rng = np.random.default_rng(41)
    x = rng.uniform(0.01, 0.99, 800)
    y = rng.uniform(0.01, 0.99, 800)
    z = rng.uniform(0.01, 0.99, 800)
    x[:500] = rng.normal(0.25, 0.05, 500).clip(0.01, 0.49)
    y[:500] = rng.normal(0.25, 0.05, 500).clip(0.01, 0.49)
    z[:500] = rng.normal(0.25, 0.05, 500).clip(0.01, 0.49)
    if periodic:
        y[-5:] = [1.0, 1.0 - 1e-12, 1e-12, 0.0, 0.5 + 1.0]
    charges = rng.normal(0.5, 1.0, x.size).astype(dtype)
    charges[::17] = 0.0
    owners = mesh.owner(x, y, z, field)
    mine = owners == WORLD.Get_rank()
    lx, ly, lz, lq = x[mine], y[mine], z[mine], charges[mine]
    counts = WORLD.allgather(int(lx.size))
    assert max(counts) > charges.size // 2
    nodes = CompositeNodes(mesh)
    charges64 = charges.astype(np.float64)
    expected = nodes.deposit(np.array([x, y, z]), charges64)
    mesh.deposit(lx, ly, lz, lq, field)
    mesh.accumulate_halos(field)
    deposited = nodes.from_patches(field)
    tol = 1e-5 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(deposited, expected, rtol=tol, atol=tol * 1e-3)
    assert float(deposited.sum()) == pytest.approx(
        float(charges64.sum()), rel=tol, abs=tol
    )
    values = np.random.default_rng(43).normal(size=nodes.num_nodes).astype(dtype)
    values64 = values.astype(np.float64)
    nodes.to_patches(values, field)
    mesh.exchange_halos(field)
    found = mesh.interpolate(lx, ly, lz, field)
    if lx.size:
        expected_gather = nodes.evaluation(np.array([lx, ly, lz])) @ values64
        np.testing.assert_allclose(found, expected_gather, rtol=tol, atol=tol * 1e-3)
    else:
        assert found.shape == (0,)
    work = WORLD.allreduce(float(lq.astype(np.float64) @ found), op=MPI.SUM)
    expected_work = float(expected @ values64)
    assert work == pytest.approx(expected_work, rel=tol, abs=tol)


def test_remote_rows_keep_every_value_and_report_memory_errors(monkeypatch) -> None:
    """Remote rows keep (owner, indices, charge) and oversized allocations raise."""
    from patchwork.mesh import accumulate

    rows = accumulate._remote_rows(7, 3)
    assert rows.shape == (7, 5)
    assert rows.dtype == np.float64
    assert rows.nbytes == 7 * 5 * 8

    def fail(shape, dtype=None):
        raise MemoryError

    monkeypatch.setattr(accumulate.np, "empty", fail)
    with pytest.raises(MemoryError, match="remote rows of 5 float64"):
        accumulate._remote_rows(123, 3)


@pytest.mark.parametrize("placement", ["balanced", "morton"])
def test_rebalance_moves_markers_and_fields_before_deposit(placement) -> None:
    """The marker-weighted rebalance moves fields and markers; deposit sees each once."""
    mesh = AMRHierarchy(base_shape=(16, 16), placement="balanced")
    mesh.allocate_field("u", centering="node")
    mesh.allocate_field("rho", centering="node", halo=1)

    def ring(x, y):
        return np.abs(np.hypot(x - 0.5, y - 0.5) - 0.32) < 0.04

    mesh = mesh.regrid(
        function_tags(mesh, ring, levels=2), method="quadtree", block_size=4
    )

    def plane(x, y):
        return 1.0 + 2.0 * x - 3.0 * y

    for patch in mesh.local_patches:
        patch.field("u").local[...] = plane(*patch.local_node_coordinates(mesh, "u"))
    rng = np.random.default_rng(37)
    x = np.concatenate([rng.normal(0.22, 0.04, 900), rng.uniform(0.0, 1.0, 100)])
    y = np.concatenate([rng.normal(0.22, 0.04, 900), rng.uniform(0.0, 1.0, 100)])
    x = x.clip(1e-9, 1 - 1e-9)
    y = y.clip(1e-9, 1 - 1e-9)
    q = rng.normal(1.0, 0.5, x.size)
    mine = np.arange(x.size) % SIZE == WORLD.Get_rank()
    cost = marker_counts(mesh, x[mine], y[mine], levels=mesh.max_level + 1)
    moved = mesh.rebalance(cost, placement=placement)
    assert moved.placement == placement
    if SIZE > 1:
        zero = {level: np.zeros_like(values) for level, values in cost.items()}
        by_cells = mesh.rebalance(zero, placement=placement)
        weighted = [(p.level, p.box, tuple(p.ranks)) for p in moved.patches]
        unweighted = [(p.level, p.box, tuple(p.ranks)) for p in by_cells.patches]
        assert weighted != unweighted
    for patch in moved.local_patches:
        np.testing.assert_allclose(
            patch.field("u").local,
            plane(*patch.local_node_coordinates(moved, "u")),
            atol=1e-12,
        )
    nx, ny, nq = moved.migrate(x[mine], y[mine], q[mine], name="rho")
    assert np.array_equal(
        moved.owner(nx, ny, "rho"), np.full(nx.size, WORLD.Get_rank())
    )
    nodes = CompositeNodes(moved)
    expected = nodes.deposit(np.array([x, y]), q)
    moved.deposit(nx, ny, nq, "rho")
    moved.accumulate_halos("rho")
    deposited = nodes.from_patches("rho")
    np.testing.assert_allclose(deposited, expected, rtol=1e-13, atol=1e-13)
    assert float(deposited.sum()) == pytest.approx(float(q.sum()), rel=1e-12, abs=1e-10)


@pytest.mark.skipif(SIZE == 1, reason="a replicated field needs several ranks")
def test_a_replicated_field_is_refused_by_the_fused_deposit() -> None:
    mesh = AMRHierarchy(base_shape=(8, 8), comm=WORLD)
    mesh.add_patch(level=1, box=((2, 6), (2, 6)), ranks=(0, 1))
    mesh.allocate_field("q", centering="node", halo=1, split=None)
    point = np.array([[0.3], [0.4]])
    with pytest.raises(ValueError, match="replicated"):
        mesh.deposit(*point, np.ones(1), "q")
    with pytest.raises(ValueError, match="replicated"):
        mesh.interpolate(point[0], point[1], "q")
