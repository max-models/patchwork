"""Fields with components on a hierarchy: every operation, against scalar fields."""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
from cunumpy import kernel_testing

from patchwork import (
    AMRHierarchy,
    CompositeCells,
    CompositeNodes,
    gradient_tags,
    plot_patches,
)
from patchwork.mesh import halos
from patchwork.mesh.schedules import HierarchyStorage
from patchwork.tests.unit._components_job import (
    CASES,
    COMPONENTS,
    RATIO_CASES,
    allocate,
    assert_same,
    compare,
    mesh_of,
    names,
    ratio_mesh,
    storages,
)

JOB = Path(__file__).with_name("_components_job.py")


@pytest.mark.parametrize(("operation", "ndim", "centering"), CASES)
def test_components_are_scalar_fields_to_the_last_bit(
    operation: str, ndim: int, centering: str
) -> None:
    compare(operation, mesh_of(ndim), centering)


@pytest.mark.parametrize(("operation", "ratio", "centering"), RATIO_CASES, ids=str)
def test_components_with_a_ratio_per_axis_and_level(
    operation: str, ratio: object, centering: str
) -> None:
    compare(operation, ratio_mesh(ratio), centering)


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("operation", ["halo", "restrict", "regrid"])
def test_the_paths_without_the_compiled_schedules(
    monkeypatch: pytest.MonkeyPatch, operation: str, ndim: int
) -> None:
    monkeypatch.setattr(halos, "fast_capable", lambda hierarchy: False)
    for centering in ("cell", "node"):
        compare(operation, mesh_of(ndim, periodic=False), centering)


@pytest.mark.parametrize("operation", ["halo", "restrict", "regrid", "rebalance"])
@pytest.mark.parametrize(
    "options",
    [{"conservative": True}, {"dtype": np.float32}, {"halo": 1}, {"halo": 0}],
    ids=["conservative", "float32", "halo1", "halo0"],
)
def test_the_options_of_a_field(operation: str, options: dict) -> None:
    compare(operation, mesh_of(2), "cell", **options)


@pytest.mark.parametrize("ndim", [2, 3])
def test_many_exchanges(ndim: int) -> None:
    """The plan that a schedule makes after a number of exchanges."""
    mesh = mesh_of(ndim)
    allocate(mesh, halo=1)
    for _ in range(25):
        for name in ("v", *names()):
            mesh.restrict(name)
            mesh.exchange_halos(name)
        assert_same(mesh)


@pytest.mark.skipif(
    shutil.which("mpirun") is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)
@pytest.mark.parametrize("ranks", [2, pytest.param(4, marks=pytest.mark.slow)])
def test_the_same_on_several_ranks(ranks: int) -> None:
    """All cases, with split patches, an idle rank and the message count (see the job)."""
    # ranks that wait let the others run where there are fewer cores than ranks
    idle = {"OMPI_MCA_mpi_yield_when_idle": "1"}
    env = {**os.environ, "OMP_NUM_THREADS": "1", **idle}
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    result = subprocess.run(
        ["mpirun", "-n", str(ranks), "--oversubscribe", sys.executable, str(JOB)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    assert "MPI_JOB_OK" in result.stdout, result.stdout[-2000:] + result.stderr[-4000:]


DEVICE_JOB = """
import cunumpy as xp
from cunumpy import kernel_testing
from patchwork.tests.unit._components_job import device

with (
    kernel_testing.fake_cupy_session(),
    xp.kernels.use_device_kernel_implementation("cuda"),
):
    device()
"""


@pytest.mark.skipif(shutil.which("c++") is None, reason="no C++ compiler")
def test_the_same_on_the_fake_cupy() -> None:
    done = kernel_testing.run_in_fake_cupy_subprocess(DEVICE_JOB, timeout=300)
    assert f"DEVICE_COMPONENTS_OK {len(CASES)}" in done.stdout


def test_the_shape_of_the_arrays() -> None:
    mesh = mesh_of(2)
    mesh.allocate_field("scalar", halo=1)
    mesh.allocate_field("one", halo=1, num_components=1)
    mesh.allocate_field("three", halo=1, num_components=np.int64(3))
    for patch in mesh.local_patches:
        shape = patch.field("scalar").shape
        assert len(shape) == 2
        assert patch.field("one").shape == (*shape, 1)
        three = patch.field("three")
        assert three.shape == (*shape, 3)
        assert three.layout.halo == (1, 1, 0)
        assert (
            three.layout.split in ((), (0,), (0, 1), None)
            or 2 not in three.layout.split
        )
        assert mesh.gather(patch, "three").shape == (*shape, 3)
        assert len(patch.local_cell_centers(mesh)) == 2
    assert [mesh.num_components(n) for n in ("scalar", "one", "three")] == [None, 1, 3]
    mesh.add_patch(level=1, box=((0, 4), (0, 4)))
    assert mesh.patches[-1].field("three").shape[-1] == 3


@pytest.mark.parametrize("count", [0, -1, 2.0, 1.5, "3", True])
def test_a_wrong_number_of_components(count) -> None:
    mesh = mesh_of(1)
    with pytest.raises(ValueError, match="num_components"):
        mesh.allocate_field("v", num_components=count)
    assert mesh.field_names == ()


def test_one_component_gives_the_scalar_values() -> None:
    mesh = mesh_of(2)
    for name, count in (("u", None), ("one", 1)):
        mesh.allocate_field(name, centering="node", halo=1, num_components=count)
        storage = mesh.storage(name)
        rng = np.random.default_rng(3)
        storage.data[...] = rng.normal(size=storage.data.shape)
        mesh.restrict(name)
        mesh.exchange_halos(name)
        mesh.accumulate_halos(name)
    assert np.array_equal(mesh.storage("one").values, mesh.storage("u").values)
    assert mesh.integral("one").tolist() == [mesh.integral("u")]
    x, y, q = np.random.default_rng(4).uniform(0.1, 0.9, (3, 50))
    assert mesh.interpolate(x, y, "one").shape == (1, 50)
    assert np.array_equal(mesh.interpolate(x, y, "one")[0], mesh.interpolate(x, y, "u"))
    for charge in (q, q[None]):
        mesh.deposit(x, y, charge, "one")
        mesh.deposit(x, y, q, "u")
        assert np.array_equal(mesh.storage("one").values, mesh.storage("u").values)


def test_the_charges_of_a_deposit_have_a_row_per_component() -> None:
    mesh = mesh_of(2)
    mesh.allocate_field("j", centering="node", halo=1, num_components=3)
    x, y = np.random.default_rng(4).uniform(0.1, 0.9, (2, 50))
    for wrong in (np.ones(50), np.ones((2, 50)), np.ones((50, 3)), np.ones((3, 49))):
        with pytest.raises(ValueError, match="3 components"):
            mesh.deposit(x, y, wrong, "j")


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_a_regrid_keeps_the_integral_of_every_component(ndim: int) -> None:
    mesh = mesh_of(ndim)
    mesh.allocate_field("flux", conservative=True, num_components=3, halo=1)
    rng = np.random.default_rng(8)
    for patch in mesh.local_patches:
        array = patch.field("flux").local
        array[...] = rng.normal(size=array.shape) + np.array([1.0, 10.0, 100.0])
    mesh.restrict("flux")
    before = mesh.integral("flux")
    mask = np.zeros(mesh.level_shape(0), dtype=bool)
    mask[(slice(1, 5),) * ndim] = True
    after = mesh.regrid({0: mask}).integral("flux")
    np.testing.assert_allclose(after, before, rtol=1e-13)
    assert before[2] > 5 * before[1] > 5 * before[0]


# Files and datasets -----------------------------------------------------------------#
@pytest.mark.parametrize("centering", ["cell", "node", "x-face"])
def test_a_file_keeps_the_components(tmp_path: Path, centering: str) -> None:
    mesh = mesh_of(2)
    allocate(mesh, centering=centering, halo=1)
    mesh.save(tmp_path / "mesh.h5")
    loaded = AMRHierarchy.load(tmp_path / "mesh.h5")
    assert loaded.num_components("v") == COMPONENTS
    assert loaded.num_components("v0") is None
    for old, new in zip(mesh.patches, loaded.patches, strict=True):
        assert np.array_equal(old.field("v").local, new.field("v").local)
        for c, name in enumerate(names()):
            assert np.array_equal(new.field("v").local[..., c], new.field(name).local)


def test_a_file_from_before_the_components_loads(tmp_path: Path) -> None:
    """The header of an older file does not have the key."""
    path = tmp_path / "mesh.h5"
    mesh = mesh_of(2)
    mesh.allocate_field("u", halo=1)
    for patch in mesh.local_patches:
        patch.field("u").local[...] = patch.level + 0.5
    mesh.save(path)
    with h5py.File(path, "r+") as handle:
        header = json.loads(handle["hierarchy"][()].tobytes().decode())
        for field in header["fields"]:
            assert field.pop("num_components", "missing") is None
        del handle["hierarchy"]
        handle["hierarchy"] = np.frombuffer(json.dumps(header).encode(), dtype=np.uint8)
    loaded = AMRHierarchy.load(path, fill_halos=True)
    assert loaded.num_components("u") is None
    for old, new in zip(mesh.patches, loaded.patches, strict=True):
        assert np.array_equal(old.field("u").local, new.field("u").local)


@pytest.mark.parametrize("composite", [False, True])
def test_the_dataset_has_a_component_dimension(composite: bool) -> None:
    pytest.importorskip("xarray")
    mesh = mesh_of(2)
    allocate(mesh, halo=1)
    for level in (0, 1):  # patches that touch, and a level with holes
        data = mesh.to_xarray(level=level, composite=composite)
        assert data["v"].dims == ("x", "y", "component")
        for c, name in enumerate(names()):
            np.testing.assert_array_equal(data["v"][..., c], data[name])
    mesh.allocate_field("pair", num_components=2)
    data = mesh.to_xarray(patch=mesh.patches[0])
    assert data["v"].dims[-1] == "component_3"
    assert data["pair"].dims[-1] == "component_2"


# Storages ----------------------------------------------------------------------------#
def test_the_operations_take_a_storage() -> None:
    assert len(list(storages(mesh_of(2)))) == 3


def test_a_storage_is_the_field() -> None:
    mesh = mesh_of(2)
    allocate(mesh, centering="node", halo=1)
    held = mesh.storage("v")
    assert mesh.storage("v") is held and mesh.storage(held) is held
    held.values[...] = 7.0
    for patch in mesh.local_patches:
        assert (patch.field("v").local_with_halos == 7.0).all()
        assert held.array(patch) is patch.field("v")
    # every operation on an unregistered one gives what the name gives
    x, y = np.random.default_rng(6).uniform(0.1, 0.9, (2, 40))
    charge = np.random.default_rng(7).normal(size=(3, 40))
    other = held.like()
    assert not other.values.any() and other.name is None
    mesh.deposit(x, y, charge, other)
    mesh.deposit(x, y, charge, "v")
    assert np.array_equal(other.values, held.values)
    assert np.array_equal(mesh.interpolate(x, y, other), mesh.interpolate(x, y, "v"))
    assert np.array_equal(mesh.owner(x, y, other), mesh.owner(x, y, "v"))
    assert np.array_equal(
        mesh.gather(mesh.patches[1], other), mesh.gather(mesh.patches[1], "v")
    )
    scalar = other.component(1)
    assert scalar.num_components is None
    assert mesh.integral(scalar) == mesh.integral("v")[1]
    view = other.array(mesh.patches[0])
    view.local[...] = 3.0
    assert (other.values == 3.0).any()
    with pytest.raises(ValueError, match="have shape"):
        held.like(np.zeros(3))


def test_a_storage_after_a_patch_was_added() -> None:
    mesh = mesh_of(2)
    allocate(mesh, halo=1)
    held, temporary = mesh.storage("v"), mesh.storage("v").like()
    mesh.add_patch(level=1, box=((0, 4), (0, 4)))
    with pytest.raises(RuntimeError, match="before a patch was added"):
        mesh.exchange_halos(temporary)
    with pytest.raises(RuntimeError, match="before a patch was added"):
        temporary.array(mesh.patches[0])
    # that of a registered field stands for its name
    mesh.exchange_halos(held)
    assert mesh.storage(held).points > held.points
    with pytest.raises(ValueError, match="another hierarchy"):
        mesh_of(2).exchange_halos(held)


def test_unregistered_storages_leave_nothing_behind() -> None:
    mesh = mesh_of(2)
    allocate(mesh, centering="node", halo=1)
    held = mesh.storage("v")

    def use() -> None:
        one = held.like(held.values * 2.0)
        mesh.restrict(one)
        mesh.exchange_halos(one)
        mesh.accumulate_halos(one)
        mesh.interpolate(np.array([0.3]), np.array([0.4]), one)
        one.array(mesh.patches[0])

    use()
    sizes = [len(x) for x in (mesh._flats, mesh._schedules, mesh._marker_cache)]
    for _ in range(20):
        use()
    assert sizes == [len(x) for x in (mesh._flats, mesh._schedules, mesh._marker_cache)]
    gc.collect()
    alive = [
        x
        for x in gc.get_objects()
        if type(x) is HierarchyStorage and x.name is None and x._mesh() is mesh
    ]
    assert not alive


def test_a_field_and_the_level_below_have_the_same_components() -> None:
    mesh = mesh_of(2)
    allocate(mesh, halo=1)
    with pytest.raises(ValueError, match="component"):
        mesh.exchange_halos("v", below="v0")


# Other users of fields ---------------------------------------------------------------#
def test_the_leaf_spaces_read_and_write_components() -> None:
    mesh = mesh_of(2)
    for space, centering in (
        (CompositeNodes(mesh), "node"),
        (CompositeCells(mesh), "cell"),
    ):
        allocate(mesh, centering, centering=centering, halo=1)
        values = space.from_patches(centering)
        for c, name in enumerate(names(centering)):
            assert np.array_equal(values[:, c], space.from_patches(name))
            space.to_patches(2.0 * values[:, c], name)
        space.to_patches(2.0 * values, centering)
        for patch in mesh.local_patches:
            for c, name in enumerate(names(centering)):
                assert np.array_equal(
                    patch.field(centering).local[..., c], patch.field(name).local
                )


def test_what_takes_scalar_fields_says_so() -> None:
    mesh = mesh_of(2)
    allocate(mesh, halo=1)
    with pytest.raises(NotImplementedError, match="num_components=3"):
        gradient_tags(mesh, "v", 0.1)
    with pytest.raises(NotImplementedError, match="num_components=3"):
        plot_patches(mesh, field="v")
    assert gradient_tags(mesh, "v0", 0.1)
