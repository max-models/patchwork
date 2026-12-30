"""Hierarchies in HDF5 files, and their fields as xarray datasets.

The tests also run under ``mpirun`` (`test_mpi`): the file is then in one folder that every
rank uses, and the hierarchies are on all the ranks.
"""

from __future__ import annotations

import builtins
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import h5py
import mpiarray as mpa
import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    AnnulusMap,
    ColellaMap,
    CoordinateMap,
    CoreDiscMap,
    FluxSurfaceMap,
    FluxSurfaceTorus,
    MillerMap,
    SquareRingMap,
    TableMap,
    TokamakMap,
    register_map,
)
from patchwork.maps import MAPS
from patchwork.mesh import output
from patchwork.tests.unit._mpi_output_job import FIELDS, build, differences

COMM = mpa.default_comm()
SIZE = COMM.Get_size()
RANK = COMM.Get_rank()


@pytest.fixture
def path():
    """A file in a new folder, the same on every rank."""
    folder = tempfile.mkdtemp(prefix="patchwork-") if RANK == 0 else None
    if SIZE > 1:
        folder = COMM.bcast(folder, root=0)
    yield Path(folder) / "mesh.h5"
    if SIZE > 1:
        COMM.Barrier()
    if RANK == 0:
        shutil.rmtree(folder)


def edit(path: Path, change) -> None:
    """Change the file on one rank."""
    if RANK == 0:
        with h5py.File(path, "r+") as handle:
            change(handle)
    if SIZE > 1:
        COMM.Barrier()


def fill(mesh: AMRHierarchy) -> None:
    """Fill every field with numbers that differ from point to point."""
    for number, patch in enumerate(mesh.patches):
        if not patch.is_local:
            continue
        for name in mesh.field_names:
            array = patch.field(name)
            count = np.arange(np.prod(array.shape)).reshape(array.shape)
            values = np.sin(1.0 + number + count) / 3.0
            array.local[...] = values[array.layout.global_slices()]


def assert_same(new: AMRHierarchy, old: AMRHierarchy) -> None:
    """The two hierarchies have the same patches, geometry and fields, exactly."""
    assert [(p.level, p.box, p.ranks) for p in new.patches] == [
        (p.level, p.box, p.ranks) for p in old.patches
    ]
    for name in ("base_shape", "bounds", "periodic", "refinement_ratio", "geometry"):
        assert getattr(new, name) == getattr(old, name)
    assert new._field_specs.keys() == old._field_specs.keys()
    for level in range(old.max_level + 1):
        for axis in range(old.ndim):
            np.testing.assert_array_equal(
                new.node_positions(level, axis), old.node_positions(level, axis)
            )
    for ours, theirs in zip(new.patches, old.patches, strict=True):
        for name in old.field_names:
            a, b = new.gather(ours, name), old.gather(theirs, name)
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(a, b)


def test_fields_of_every_kind_come_back_exactly(path) -> None:
    """Values, types, halos, splits, labels, attributes and ranks of the patches."""
    mesh = build(COMM)
    mesh.save(path)
    new = AMRHierarchy.load(path)
    assert differences(new) == []
    assert_same(new, mesh)
    for name, spec in mesh._field_specs.items():
        assert new._field_specs[name] == {**spec, "dtype": np.dtype(spec["dtype"]).str}
    assert isinstance(new.attrs["step"], int)
    np.testing.assert_array_equal(new.attrs["drift"], np.arange(3.0))


def test_a_loaded_hierarchy_goes_on_as_the_saved_one(path) -> None:
    """Halos, restriction and a regrid give the same after a restart."""

    def step(mesh: AMRHierarchy) -> AMRHierarchy:
        for name in mesh.field_names:
            mesh.exchange_halos(name)
            mesh.restrict(name)
        tags = {0: np.zeros((16, 16), dtype=bool)}
        tags[0][2:6, 3:9] = True
        return mesh.regrid(tags)

    mesh = AMRHierarchy((16, 16), base_ranks=[0], placement="balanced", comm=COMM)
    mesh.add_patch(1, ((8, 16), (8, 24)))
    mesh.allocate_field("n", conservative=True)
    mesh.allocate_field("phi", centering="node")
    fill(mesh)
    mesh.attrs["time"] = 0.25
    mesh.save(path)
    new, old = step(AMRHierarchy.load(path)), step(mesh)
    assert_same(new, old)
    assert new.attrs == old.attrs == {"time": 0.25}


def test_the_halos_are_filled_on_request(path) -> None:
    mesh = AMRHierarchy((8, 8), periodic=(True, True), comm=COMM)
    mesh.allocate_field("n")
    fill(mesh)
    mesh.exchange_halos("n")
    mesh.save(path)
    storage = mesh.patches[0].field("n").local_with_halos
    filled = AMRHierarchy.load(path, fill_halos=True).patches[0].field("n")
    np.testing.assert_array_equal(filled.local_with_halos, storage)
    empty = AMRHierarchy.load(path).patches[0].field("n")
    assert np.all(empty.local_with_halos[0] == 0.0)
    np.testing.assert_array_equal(empty.local, filled.local)


GEOMETRIES = {
    "line": {"base_shape": (12,), "bounds": ((0.1, 0.7),)},
    "box": {"base_shape": (8, 8, 8), "refinement_ratio": 3},
    "rz": {
        "base_shape": (8, 8),
        "bounds": ((0.0, 0.3), (-1.0, 1.0)),
        "geometry": "cylindrical",
    },
    "graded": {
        "base_shape": (8, 12),
        "axis_nodes": (np.linspace(0.0, 1.0, 9) ** 2 / 3.0, None),
    },
    "annulus": {
        "base_shape": (8, 12),
        "bounds": ((1.0, 2.0), (0.0, 2.0 * np.pi)),
        "periodic": (False, True),
        "map": "annulus",
    },
    "colella": {
        "base_shape": (8, 8, 8),
        "map": ColellaMap(3, amplitude=0.1 / 3.0, lengths=(2.0, 0.7)),
    },
    "core disc": {"base_shape": (12, 12), "map": CoreDiscMap(radius=2.0 / 3.0)},
    "tokamak": {
        "base_shape": (12, 12),
        "map": TokamakMap(major_radius=1.7, minor_radius=0.5, triangularity=0.4),
    },
    "identity": {"base_shape": (8, 8), "map": "identity"},
}


@pytest.mark.parametrize("kind", GEOMETRIES)
def test_every_geometry_comes_back(path, kind: str) -> None:
    """The nodes, volumes and physical points are the same to the last bit."""
    mesh = AMRHierarchy(**GEOMETRIES[kind], comm=COMM)
    ratio = mesh.refinement_ratio
    mesh.add_patch(1, ((2 * ratio, 6 * ratio),) * mesh.ndim)
    mesh.allocate_field("n")
    mesh.allocate_field("phi", centering="node")
    fill(mesh)
    mesh.save(path)
    new = AMRHierarchy.load(path)
    assert_same(new, mesh)
    assert type(new.map) is type(mesh.map)
    cells = tuple(np.arange(8) for _ in range(mesh.ndim))
    np.testing.assert_array_equal(
        new.cell_volumes(1, *cells), mesh.cell_volumes(1, *cells)
    )
    points = tuple(np.linspace(lo, hi, 7) for lo, hi in mesh.bounds)
    np.testing.assert_array_equal(
        new.physical_points(points), mesh.physical_points(points)
    )


def flux_surfaces(ndim: int = 2):
    """Shifted ellipses, from a table with no round numbers in it."""
    labels = np.linspace(0.1, 1.0, 7)[:, None]
    angle = 2.0 * np.pi * np.arange(16) / 16
    radius = 3.0 - 0.1 * labels**2 + labels * np.cos(angle) / 3.0
    plane = FluxSurfaceMap(labels[:, 0], radius, 0.7 * labels * np.sin(angle))
    return plane if ndim == 2 else FluxSurfaceTorus(plane)


@register_map("test_miller")
class Miller(CoordinateMap):
    """A map of one formula, registered by its user."""

    ndim, periodic = 2, (False, True)
    bounds = ((0.3, 1.0), (0.0, 2.0 * np.pi))

    def __init__(self, elongation: float = 1.6) -> None:
        self.elongation = elongation

    def physical(self, logical):
        r, t = logical
        return (
            3.0 + r * np.cos(t + 0.4 * r * np.sin(t)),
            self.elongation * r * np.sin(t),
        )


@register_map("test_moved")
class Moved(CoordinateMap):
    """A map inside a map, with a tuple and an array among its parameters."""

    def __init__(self, inner: CoordinateMap, by: np.ndarray, names: tuple) -> None:
        self.inner, self.by, self.names = inner, by, names
        self.ndim, self.bounds, self.periodic = 2, inner.bounds, inner.periodic

    def physical(self, logical):
        x, y = self.inner.physical(logical)
        return x + self.by[0], y + self.by[1]


REGISTERED = {
    "flux surfaces": flux_surfaces,
    "torus of flux surfaces": lambda: flux_surfaces(3),
    "square ring": lambda: SquareRingMap(center=(0.1, 1.0 / 3.0)),
    "miller ring": lambda: MillerMap(
        2, major_radius=1.7, minor_radius=0.5, elongation=1.6, inner=0.3
    ),
    "miller torus": lambda: MillerMap(
        3, major_radius=1.7, minor_radius=0.5, triangularity=0.4, inner=0.3
    ),
    "table of a map": lambda: TableMap(CoreDiscMap(2), (24, 24)),
    "table of a function": lambda: TableMap(
        Miller(1.7).physical, (12, 16), bounds=Miller.bounds, periodic=(False, True)
    ),
    "a formula": lambda: Miller(5.0 / 3.0),
    "a map in a map": lambda: Moved(
        TableMap(flux_surfaces(), 16), np.array([0.1, 0.2]), ("a", 1, (2.5, None))
    ),
}


@pytest.mark.parametrize("kind", REGISTERED)
def test_every_registered_map_comes_back(path, kind: str) -> None:
    """The map, its derivative and its inverse are the same to the last bit, without ``map=``."""
    given = REGISTERED[kind]()
    mesh = AMRHierarchy((12, 12, 4)[: given.ndim], map=given, comm=COMM)
    mesh.save(path)
    new = AMRHierarchy.load(path)
    assert type(new.map) is type(given)
    assert new.bounds == mesh.bounds and new.periodic == mesh.periodic
    random = np.random.default_rng(3)
    points = tuple(random.uniform(lo, hi, 50) for lo, hi in mesh.bounds)
    there = given.physical(points)
    np.testing.assert_array_equal(new.map.physical(points), there)
    np.testing.assert_array_equal(new.map.jacobian(points), given.jacobian(points))
    np.testing.assert_array_equal(new.map.inverse(there), given.inverse(there))
    if kind == "a map in a map":
        assert new.map.names == given.names


def test_a_map_registered_only_where_it_was_saved(path, monkeypatch) -> None:
    AMRHierarchy((8, 8), map=Miller(), comm=COMM).save(path)
    monkeypatch.delitem(MAPS, "test_miller")
    with pytest.raises(ValueError, match="'test_miller'.*import the module"):
        AMRHierarchy.load(path)


class OwnMap(AnnulusMap):
    """A map that is not registered, so the file cannot hold it."""


def raises_everywhere(mesh: AMRHierarchy, path: Path, message: str) -> None:
    """The save raises on every rank: none ends the job or waits."""
    with pytest.raises((OSError, RuntimeError, TypeError, ValueError), match=message):
        mesh.save(path)
    if SIZE > 1:
        assert COMM.allgather(RANK) == list(range(SIZE))


def test_a_map_that_the_file_cannot_hold(path) -> None:
    """An unregistered map inside a registered one, an argument not kept, an odd array."""
    odd = Moved(OwnMap(2), np.zeros(2), ())
    odd.bounds = ((1.0, 2.0), (0.0, 2.0 * np.pi))
    mesh = AMRHierarchy((8, 8), map=odd, comm=COMM)
    raises_everywhere(mesh, path, "OwnMap inside another one")
    lost = Miller()
    del lost.elongation
    with pytest.raises(
        TypeError, match=r"does not keep its arguments \['elongation'\]"
    ):
        lost.parameters()
    strange = Moved(Miller(), np.zeros(2), (np.array(["a"]),))
    mesh = AMRHierarchy((8, 8), map=strange, comm=COMM)
    raises_everywhere(mesh, path, "'names/0' of the map has the type")
    assert not path.exists()


def test_a_registered_map_by_its_name(monkeypatch) -> None:
    assert isinstance(AMRHierarchy((8, 8), map="test_miller", comm=COMM).map, Miller)
    with pytest.raises(ValueError, match="'flux_surface' has no default for"):
        AMRHierarchy((8, 8), map="flux_surface", comm=COMM)
    with pytest.raises(ValueError, match="'annulus' is taken by the map AnnulusMap"):
        register_map("annulus")(Miller)
    with pytest.raises(TypeError, match="only a CoordinateMap"):
        register_map("number")(int)  # type: ignore[type-var]
    with pytest.raises(ValueError, match="under a name"):
        register_map("")
    monkeypatch.setitem(MAPS, "test_miller", Miller)
    assert register_map("test_miller")(Miller) is Miller  # a cell that runs again


def test_a_table_with_missing_coefficients_is_refused() -> None:
    parameters = TableMap(CoreDiscMap(2), 12).parameters()
    parameters["table"] = parameters["table"][:-1]
    with pytest.raises(ValueError, match="12 x 12 cells are incomplete"):
        TableMap.from_parameters(parameters)


def test_a_map_of_your_own_is_passed_again(path) -> None:
    options = GEOMETRIES["annulus"]
    mesh = AMRHierarchy(**{**options, "map": OwnMap(2)}, comm=COMM)
    mesh.save(path)
    with pytest.raises(ValueError, match="OwnMap.*pass it as map"):
        AMRHierarchy.load(path)
    with pytest.raises(ValueError, match="OwnMap, not AnnulusMap"):
        AMRHierarchy.load(path, map=AnnulusMap(2))
    assert isinstance(AMRHierarchy.load(path, map=OwnMap(2)).map, OwnMap)
    AMRHierarchy(**options, comm=COMM).save(path)
    with pytest.raises(ValueError, match="its own coordinate map"):
        AMRHierarchy.load(path, map=OwnMap(2))


def test_a_placement_function_is_passed_again(path) -> None:
    def last(level, box):
        return SIZE - 1

    mesh = AMRHierarchy((8, 8), placement=last, comm=COMM)
    mesh.allocate_field("n")
    fill(mesh)
    mesh.save(path)
    assert_same(AMRHierarchy.load(path, placement=last), mesh)
    if SIZE == 1:  # nothing to place
        assert AMRHierarchy.load(path).placement == "all"
    else:
        with pytest.raises(ValueError, match="pass placement"):
            AMRHierarchy.load(path)


@pytest.mark.parametrize("placement", ["all", "balanced", "morton", "hilbert"])
def test_a_placement_given_places_the_patches_again(path, placement: str) -> None:
    build(COMM).save(path)
    mesh = AMRHierarchy.load(path, placement=placement)
    assert mesh.placement == placement
    assert differences(mesh) == []
    if placement == "all":
        assert all(len(patch.ranks) == SIZE for patch in mesh.patches)
    else:
        assert all(len(patch.ranks) == 1 for patch in mesh.patches)


def test_some_fields_are_read(path) -> None:
    build(COMM).save(path)
    assert AMRHierarchy.load(path, fields=["phi"]).field_names == ("phi",)
    assert AMRHierarchy.load(path, fields=[]).field_names == ()
    with pytest.raises(KeyError, match="no field 'psi', it has .*'phi'"):
        AMRHierarchy.load(path, fields=["psi"])


def test_field_names_with_the_signs_of_hdf5_paths(path) -> None:
    mesh = AMRHierarchy((4, 4), comm=COMM)
    names = ("a/b", "a", ".", "..", "a%2Fb", "/", "n e", "φ")
    for name in names:
        mesh.allocate_field(name)
    fill(mesh)
    for number, name in enumerate(names):
        mesh.patches[0].field(name).local[...] += number
    mesh.save(path)
    new = AMRHierarchy.load(path)
    assert new.field_names == names
    assert_same(new, mesh)


def test_a_hierarchy_without_fields(path) -> None:
    mesh = AMRHierarchy((4, 4), comm=COMM)
    mesh.save(path)
    assert_same(AMRHierarchy.load(path), mesh)


def test_files_that_cannot_be_read(path) -> None:
    """Another file, another version and missing or wrong values name the reason."""
    with pytest.raises(FileNotFoundError):
        AMRHierarchy.load(path)
    mesh = build(COMM)
    mesh.save(path)
    for other in (1, 3):
        edit(path, lambda handle, v=other: handle.attrs.modify("format_version", v))
        with pytest.raises(ValueError, match=f"version {other} .* reads version 2"):
            AMRHierarchy.load(path)

    def replace(name, change):
        def edited(handle):
            values = change(handle[name][()])
            del handle[name]
            handle[name] = values

        mesh.save(path)
        edit(path, edited)

    replace("fields/phi", lambda values: values[:-1])
    with pytest.raises(ValueError, match=r"has \(\d+,\) values of field 'phi' and"):
        AMRHierarchy.load(path)
    replace("offsets/n", lambda starts: starts[:-1])
    with pytest.raises(
        ValueError, match=r"and \(4,\) offsets, not \(\d+,\) and \(5,\)"
    ):
        AMRHierarchy.load(path)
    # only the ranks of this patch find it, and every rank raises
    replace("offsets/n", lambda starts: np.append(starts[:-1], 10**6))
    with pytest.raises(
        (RuntimeError, ValueError), match="wrong offset of field 'n' on"
    ):
        AMRHierarchy.load(path)
    assert AMRHierarchy.load(path, fields=["phi"]).field_names == ("phi",)
    for part in ("fields", "offsets"):
        mesh.save(path)
        edit(path, lambda handle, p=part: handle.__delitem__(f"{p}/n"))
        with pytest.raises((KeyError, RuntimeError), match="no values of field 'n'"):
            AMRHierarchy.load(path)
        assert AMRHierarchy.load(path, fields=["phi"]).field_names == ("phi",)
    edit(path, lambda handle: handle.attrs.__delitem__("format"))
    with pytest.raises(ValueError, match="not a file written by AMRHierarchy.save"):
        AMRHierarchy.load(path)


@pytest.mark.parametrize("share", [0.0, 0.01, 0.5, 0.999])
def test_a_file_cut_short(path, share: float) -> None:
    """A copy that stopped, say: every rank raises an error with the name of the file."""
    build(COMM).save(path)
    if RANK == 0:
        content = path.read_bytes()
        path.write_bytes(content[: int(share * len(content))])
    if SIZE > 1:
        COMM.Barrier()
    with pytest.raises(OSError, match="mesh.h5 is not an HDF5 file, or it is damaged"):
        AMRHierarchy.load(path)


@pytest.mark.parametrize("damage", ["cut", "bytes", "missing"])
def test_a_damaged_header(path, damage: str) -> None:
    def change(handle):
        header = handle["hierarchy"][()]
        del handle["hierarchy"]
        if damage != "missing":
            handle["hierarchy"] = header[:-9] if damage == "cut" else header | 0x80

    build(COMM).save(path)
    edit(path, change)
    with pytest.raises(ValueError, match="the header of .*mesh.h5 is damaged"):
        AMRHierarchy.load(path)


def test_what_a_user_adds_to_the_file_is_ignored(path) -> None:
    def add(handle):
        handle["notes/probe"] = np.arange(5.0)
        handle["fields/other"] = np.arange(3)
        handle.attrs["author"] = "me"

    build(COMM).save(path)
    edit(path, add)
    assert differences(AMRHierarchy.load(path)) == []


def test_a_folder_that_cannot_be_written(path) -> None:
    """Every rank raises, and the older file stays."""
    mesh = build(COMM)
    mesh.save(path)
    if RANK == 0:
        path.parent.chmod(0o500)
    if SIZE > 1:
        COMM.Barrier()
    try:
        if os.access(path.parent, os.W_OK):
            pytest.skip("this user (root) can write everywhere")
        with pytest.raises((OSError, RuntimeError), match="[Pp]ermission denied"):
            mesh.save(path)
        assert [file.name for file in path.parent.iterdir()] == ["mesh.h5"]
        assert differences(AMRHierarchy.load(path)) == []
    finally:
        if SIZE > 1:
            COMM.Barrier()
        if RANK == 0:
            path.parent.chmod(0o700)


def ordinary_h5py(monkeypatch) -> None:
    """Take h5py for a build without MPI: rank 0 writes the file."""
    config = SimpleNamespace(mpi=False)
    monkeypatch.setattr(h5py, "get_config", lambda: config)


@pytest.mark.parametrize("ordinary", [False, True])
@pytest.mark.parametrize("cells", [1, 6])
def test_ranks_without_a_patch(path, monkeypatch, cells: int, ordinary: bool) -> None:
    """One patch, on the last rank and then on the first; of one cell, too."""
    if ordinary:
        ordinary_h5py(monkeypatch)
    mesh = AMRHierarchy(
        (cells, cells), base_ranks=[SIZE - 1], placement="balanced", comm=COMM
    )
    mesh.allocate_field("n", halo=0)
    mesh.allocate_field("phi", centering="node")
    fill(mesh)
    mesh.save(path)
    assert_same(AMRHierarchy.load(path), mesh)
    new = AMRHierarchy.load(path, placement="balanced")
    assert new.patches[0].ranks == (0,)
    for name in mesh.field_names:
        np.testing.assert_array_equal(
            new.gather(new.patches[0], name), mesh.gather(mesh.patches[0], name)
        )


@pytest.mark.parametrize("ordinary", [False, True])
@pytest.mark.parametrize("placement", ["all", "balanced"])
@pytest.mark.parametrize("size", [1, 100, 1000])
def test_runs_of_any_length(path, monkeypatch, size, placement, ordinary) -> None:
    """The values pass in pieces of a few MB: here of one value, a row and some rows."""
    if ordinary:
        ordinary_h5py(monkeypatch)
    monkeypatch.setattr(output, "_RUN_BYTES", size)
    build(COMM, placement).save(path)
    assert differences(AMRHierarchy.load(path)) == []
    monkeypatch.undo()
    assert differences(AMRHierarchy.load(path)) == []


def test_the_file_read_without_patchwork(path) -> None:
    """The offsets say where the values of a patch start in the dataset of a field."""
    mesh = build(COMM)
    mesh.save(path)
    with h5py.File(path, "r", locking=False) as handle:
        boxes = handle["boxes"][()]
        stored_names = {"n": "n", "phi": "phi", "flux/x": "flux%2Fx", "e": "e"}
        for name, stored in stored_names.items():
            assert handle[f"fields/{stored}"].ndim == 1
            for number, start in enumerate(handle[f"offsets/{stored}"][()]):
                patch = next(
                    p for p in mesh.patches if np.array_equal(p.box, boxes[number])
                )
                expected = mesh.gather(patch, name)
                values = handle[f"fields/{stored}"][start : start + expected.size]
                np.testing.assert_array_equal(values.reshape(expected.shape), expected)


def test_many_patches_make_no_more_datasets(path) -> None:
    """One dataset per field, not per patch: HDF5 opens some 20,000 in a second."""
    mesh = AMRHierarchy((32, 32), placement="balanced", comm=COMM)
    for i in range(0, 64, 8):
        for j in range(0, 64, 8):
            mesh.add_patch(1, ((i, i + 8), (j, j + 8)))
    mesh.allocate_field("n")
    fill(mesh)
    mesh.save(path)
    assert_same(AMRHierarchy.load(path), mesh)
    names = []
    with h5py.File(path, "r", locking=False) as handle:
        handle.visit(names.append)
    assert len(names) < 12


@pytest.mark.parametrize("ordinary", [False, True])
def test_a_failed_save_keeps_the_older_file(path, monkeypatch, ordinary) -> None:
    mesh = build(COMM)
    mesh.save(path)
    mesh.attrs["bad"] = {"a": 1}
    with pytest.raises(TypeError, match=r"attrs\['bad'\]"):
        mesh.save(path)
    assert differences(AMRHierarchy.load(path)) == []
    if SIZE > 1:
        COMM.Barrier()
    if ordinary:
        ordinary_h5py(monkeypatch)

    def full(self, name, value):
        raise OSError("No space left on device")

    monkeypatch.setattr(h5py.Group, "__setitem__", full)
    with pytest.raises((OSError, RuntimeError), match="No space left"):
        build(COMM).save(path)
    monkeypatch.undo()
    assert differences(AMRHierarchy.load(path)) == []
    if SIZE > 1:
        COMM.Barrier()
    assert [file.name for file in path.parent.iterdir()] == ["mesh.h5"]
    with pytest.raises((OSError, RuntimeError)):
        build(COMM).save(path.parent / "missing" / "mesh.h5")


def older_file_stays(path: Path) -> None:
    """The file of `build` is complete, and the only one in the folder."""
    assert [file.name for file in path.parent.iterdir()] == ["mesh.h5"]
    assert differences(AMRHierarchy.load(path)) == []
    if SIZE > 1:
        COMM.Barrier()


@pytest.mark.parametrize("ordinary", [False, True])
@pytest.mark.parametrize("place", ["create_group", "open", "close", "limit"])
def test_a_description_that_cannot_be_written(
    path, monkeypatch, place: str, ordinary: bool
) -> None:
    """Rank 0 writes it before the ranks open the file together: each raises, none aborts."""
    if place == "limit" and (ordinary or SIZE == 1 or not h5py.get_config().mpi):
        pytest.skip(
            "HDF5 2.0 writes this file itself, and can crash after such an error"
        )
    build(COMM).save(path)
    mesh = build(COMM)
    if ordinary:
        ordinary_h5py(monkeypatch)

    def full(*args, **kwargs):
        raise OSError("No space left on device")

    if RANK == 0:
        if place == "limit":  # the system refuses the file, not a function of ours
            resource = pytest.importorskip("resource")
            limits = resource.getrlimit(resource.RLIMIT_FSIZE)
            resource.setrlimit(resource.RLIMIT_FSIZE, (3000, limits[1]))
        elif place == "close":
            close = h5py.File.close

            def closing(self):
                close(self)
                full()

            monkeypatch.setattr(h5py.File, "close", closing)
        elif place == "open":
            monkeypatch.setattr(h5py.File, "__init__", full)
        else:
            monkeypatch.setattr(h5py.Group, place, full)
    try:
        raises_everywhere(
            mesh, path, "too large" if place == "limit" else "No space left"
        )
    finally:
        if place == "limit" and RANK == 0:
            resource.setrlimit(resource.RLIMIT_FSIZE, limits)
    monkeypatch.undo()
    older_file_stays(path)


@pytest.mark.parametrize("ordinary", [False, True])
@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        ("attribute", "NULL"),
        ("large attribute", "too large"),
        ("map", "int\\(\\) argument"),
        ("field", "already exists"),
    ],
)
def test_a_value_that_the_description_cannot_hold(
    path, monkeypatch, wrong: str, message: str, ordinary: bool
) -> None:
    """An attribute, a map's parameter or a field's name: an error, and no partial file."""
    build(COMM).save(path)
    mesh = build(COMM)
    if ordinary:
        ordinary_h5py(monkeypatch)
    if wrong == "attribute":
        mesh.attrs["odd"] = "a\0b"
    elif wrong == "large attribute":
        mesh.attrs["odd"] = ["Ar+"] * 5_000
    elif wrong == "map":
        mesh = AMRHierarchy((4, 4), map=ColellaMap(2), comm=COMM)
        mesh.map.amplitude = {1.0, 2.0}  # a set is nothing that JSON has
    else:
        mesh.allocate_field(
            "a\0b"
        )  # HDF5 ends the name at the NUL: "a" is there already
    raises_everywhere(mesh, path, message)
    older_file_stays(path)


@pytest.mark.parametrize("rank", range(SIZE))
def test_a_rank_that_cannot_open_the_new_file(path, monkeypatch, rank: int) -> None:
    """A folder of its own, say: found before the ranks open the file together."""
    if SIZE == 1 or not h5py.get_config().mpi:
        pytest.skip("rank 0 alone opens the file")
    build(COMM).save(path)

    def refused(*args, **kwargs):
        raise FileNotFoundError("a rank's own folder")

    if RANK == rank:
        monkeypatch.setattr(output, "open", refused, raising=False)
    raises_everywhere(build(COMM), path, "a rank's own folder")
    monkeypatch.undo()
    older_file_stays(path)


@pytest.mark.parametrize("ordinary", [False, True])
def test_a_partial_file_that_cannot_be_removed(path, monkeypatch, ordinary) -> None:
    """Every rank raises, not rank 0 alone at the clean-up."""
    if ordinary:
        ordinary_h5py(monkeypatch)
    if RANK == 0:
        path.with_name("mesh.h5.partial").mkdir()
    if SIZE > 1:
        COMM.Barrier()
    with pytest.raises((OSError, RuntimeError), match="saving|directory|unable"):
        build(COMM).save(path)
    if SIZE > 1:
        COMM.Barrier()
    assert not path.exists()


def test_rank_zero_writes_the_same_file(path, monkeypatch) -> None:
    """Both ways to write give the same datasets (they differ with an MPI h5py)."""

    def content(file):
        found = {}
        with h5py.File(file, "r", locking=False) as handle:
            handle.visititems(
                lambda name, item: (
                    found.update({name: item[()]})
                    if isinstance(item, h5py.Dataset)
                    else None
                )
            )
        return found

    mesh = build(COMM)
    mesh.save(path)
    ordinary_h5py(monkeypatch)
    other = path.with_name("other.h5")
    mesh.save(other)
    assert differences(AMRHierarchy.load(other)) == []
    first, second = content(path), content(other)
    assert first.keys() == second.keys()
    for name, values in first.items():
        assert values.dtype == second[name].dtype
        np.testing.assert_array_equal(values, second[name])


def test_a_write_that_fails_raises_on_every_rank(path, monkeypatch) -> None:
    """A full disk, say: rank 0 cannot write a field, and no rank waits for it."""
    ordinary_h5py(monkeypatch)
    write = h5py.Dataset.__setitem__

    def full(self, place, value):
        if self.name == "/fields/phi":
            raise OSError("No space left on device")
        write(self, place, value)

    monkeypatch.setattr(h5py.Dataset, "__setitem__", full)
    with pytest.raises((OSError, RuntimeError), match="No space left"):
        build(COMM).save(path)
    assert not path.exists()


@pytest.mark.parametrize("rank", range(SIZE))
def test_a_file_that_one_rank_does_not_see(path, rank: int) -> None:
    """Every rank raises, not that one alone."""
    build(COMM).save(path)
    if SIZE > 1:
        COMM.Barrier()
    mine = path.with_name("none.h5") if RANK == rank else path
    with pytest.raises((FileNotFoundError, RuntimeError), match="none.h5"):
        AMRHierarchy.load(mine)


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        (lambda: 0, TypeError, "is not a number"),
        (None, TypeError, "is not a number"),
        ([1, [2, 3]], TypeError, "is not a number"),
        (np.zeros(20_000), ValueError, "has 160000 bytes"),
    ],
)
def test_attributes_that_the_file_cannot_keep(path, value, error, message) -> None:
    mesh = AMRHierarchy((4, 4), comm=COMM)
    mesh.attrs["odd"] = value
    with pytest.raises(error, match=rf"attrs\['odd'\] .*{message}|.*{message}"):
        mesh.save(path)
    assert not path.exists()


@pytest.mark.parametrize(
    ("value", "message"),
    [(["Ar+"] * 5_000, "too large"), ("a\0b", "NULL")],
)
def test_attributes_that_hdf5_refuses(path, value, message) -> None:
    """Every rank raises, also where an error while the file is open ends the job."""
    mesh = AMRHierarchy((4, 4), comm=COMM)
    mesh.attrs["odd"] = value
    with pytest.raises((OSError, RuntimeError, ValueError), match=message):
        mesh.save(path)
    if SIZE > 1:
        COMM.Barrier()
    assert list(path.parent.iterdir()) == []


@pytest.mark.parametrize("ordinary", [False, True])
def test_a_long_string_as_an_attribute(path, monkeypatch, ordinary: bool) -> None:
    """A parameter file, say: the limit of the arrays is not one for strings."""
    if ordinary:
        ordinary_h5py(monkeypatch)
    mesh = AMRHierarchy((4, 4), comm=COMM)
    mesh.attrs["parameters"] = "density: 1e18 m⁻³\n" * 20_000
    mesh.save(path)
    assert AMRHierarchy.load(path).attrs == mesh.attrs


def test_attributes_of_every_type_come_back(path) -> None:
    mesh = AMRHierarchy((4, 4), comm=COMM)
    attrs = {"flag": True, "z": 1.5 - 2j, "name": "φ", "species": ["e", "Ar+"]}
    mesh.attrs = {**attrs, "matrix": np.arange(6).reshape(2, 3)}
    mesh.save(path)
    new = AMRHierarchy.load(path).attrs
    assert {key: new[key] for key in ("flag", "z", "name")} == {
        key: attrs[key] for key in ("flag", "z", "name")
    }
    assert list(new["species"]) == ["e", "Ar+"]
    np.testing.assert_array_equal(new["matrix"], mesh.attrs["matrix"])


def test_a_link_stays_a_link(path) -> None:
    link = path.with_name("latest.h5")
    if RANK == 0:
        link.symlink_to(path)
    if SIZE > 1:
        COMM.Barrier()
    mesh = AMRHierarchy((4, 4), comm=COMM)
    mesh.save(link)
    assert link.is_symlink()
    assert_same(AMRHierarchy.load(path), mesh)


def test_one_field_name_as_a_string(path) -> None:
    mesh = AMRHierarchy((4, 4), comm=COMM)
    for name in ("ne", "n", "e"):
        mesh.allocate_field(name)
    mesh.save(path)
    assert AMRHierarchy.load(path, fields="ne").field_names == ("ne",)
    assert list(mesh.to_xarray(level=0, fields="ne").data_vars) == ["ne"]


def test_the_limit_of_cells_per_rank_comes_back(path) -> None:
    """The base box is on as many ranks as before, and so are the patches of a regrid."""
    mesh = AMRHierarchy((8, 8), placement="balanced", max_cells_per_rank=32, comm=COMM)
    mesh.allocate_field("n")
    fill(mesh)
    mesh.save(path)
    new = AMRHierarchy.load(path)
    assert new.max_cells_per_rank == 32
    assert_same(new, mesh)


def test_base_boxes_return_to_their_ranks(path) -> None:
    """Ranks that the placement rule would not choose."""
    boxes = [((0, 4), (0, 8)), ((4, 8), (0, 8))]
    mesh = AMRHierarchy(
        (8, 8), base_boxes=boxes, base_ranks=[SIZE - 1, SIZE - 1], comm=COMM
    )
    mesh.save(path)
    new = AMRHierarchy.load(path)
    assert [patch.ranks for patch in new.patches] == [(SIZE - 1,)] * 2


def test_a_patch_as_a_dataset() -> None:
    mesh = build(COMM)
    patch = mesh.patches_at_level(2)[0]
    data = mesh.to_xarray(patch=patch, length_units="m")
    assert set(data.data_vars) == set(FIELDS)
    assert data["n"].dims == ("x", "y")
    assert data["phi"].dims == ("x_node", "y_node")
    assert data["flux/x"].dims == ("x_node", "y")
    assert data["a"].dims == ("x", "y_node")
    assert data["velocity"].dims == ("x", "y", "component_3")
    assert data["e"].dims == ("x_node", "y_node", "component_2")
    for name in data.data_vars:
        np.testing.assert_array_equal(data[name], mesh.gather(patch, name))
        assert data[name].dtype == mesh.gather(patch, name).dtype
    assert data["n"].attrs["units"] == "m^-3"
    assert data["n"].attrs["long_name"] == "Density"
    assert data["phi"].attrs["long_name"] == "phi"
    assert "units" not in data["phi"].attrs
    x, y = patch.node_coordinates(mesh)
    np.testing.assert_array_equal(data["x_node"], x)
    np.testing.assert_array_equal(data["y"], 0.5 * (y[1:] + y[:-1]))
    assert data["y"].attrs == {"long_name": "y", "units": "m"}
    assert data.attrs["time"] == 0.1
    assert data.attrs["level"] == 2
    assert data.attrs["box"].tolist() == [20, 44, 20, 36]
    only = mesh.to_xarray(patch=patch, fields=["n"], root=0)
    assert (only is None) == (RANK != 0)
    if only is not None:
        assert list(only.data_vars) == ["n"]
        assert "units" not in only["x"].attrs


def test_a_level_as_a_dataset() -> None:
    """The patches side by side in one array, NaN where the level has none."""
    mesh = build(COMM)
    data = mesh.to_xarray(level=0)
    # an L: the box around it is the base, without the corner
    assert data["n"].shape == (16, 16)
    outside = np.zeros((16, 16), dtype=bool)
    outside[8:, 12:] = True
    np.testing.assert_array_equal(np.isnan(data["n"]), outside)
    assert data["count"].dtype == float  # integers have no NaN
    assert data["phi"].dtype == np.float32
    first, second = mesh.patches_at_level(0)
    np.testing.assert_array_equal(data["n"][:8], mesh.gather(first, "n"))
    np.testing.assert_array_equal(data["n"][8:, :12], mesh.gather(second, "n"))
    # the nodes that both have: those of the first patch
    np.testing.assert_array_equal(data["phi"][:9], mesh.gather(first, "phi"))
    np.testing.assert_array_equal(data["phi"][9:, :13], mesh.gather(second, "phi")[1:])
    assert np.isnan(data["phi"][9:, 13:]).all()
    # one patch over its box keeps the integers
    assert mesh.to_xarray(level=2)["count"].dtype == np.int64
    data = mesh.to_xarray(level=1)
    assert data.attrs["box"].tolist() == [8, 28, 8, 24]
    np.testing.assert_allclose(
        data["x"], -0.1 + (np.arange(8, 28) + 0.5) * 0.8 / 32, rtol=1e-13
    )


def test_the_whole_domain_from_the_finest_cells() -> None:
    """Every cell has the value of the finest patch around it, up to the level asked for."""
    mesh = build(COMM)
    expected = np.full(mesh.level_shape(2), np.nan)
    for patch in sorted(mesh.patches, key=lambda patch: patch.level):
        for index, value in np.ndenumerate(mesh.gather(patch, "n")):
            scale = 2 ** (2 - patch.level)
            cell = [
                (lo + i) * scale for (lo, _), i in zip(patch.box, index, strict=True)
            ]
            expected[tuple(slice(c, c + scale) for c in cell)] = value
    data = mesh.to_xarray(level=2, fields=["n", "count"], composite=True)
    np.testing.assert_array_equal(data["n"], expected)
    assert np.isnan(expected).any()  # the corner that the base leaves out
    assert data["count"].dtype == float
    assert data["n"].attrs == mesh.to_xarray(level=2, fields="n")["n"].attrs
    # a coarser picture leaves the finer patches out, a finer one needs none there
    coarse = mesh.to_xarray(level=1, fields="n", composite=True)["n"]
    fine = mesh.to_xarray(level=1, fields="n")["n"]
    np.testing.assert_array_equal(
        coarse.sel(x=fine.x, y=fine.y).where(fine.notnull()), fine
    )
    assert mesh.to_xarray(level=4, fields="n", composite=True).sizes["x"] == 256
    if SIZE > 1:
        only = mesh.to_xarray(level=2, fields="n", composite=True, root=0)
        assert (only is None) == (RANK != 0)
    with pytest.raises(ValueError, match="'phi' has the centering 'node'"):
        mesh.to_xarray(level=1, fields="phi", composite=True)
    with pytest.raises(ValueError, match="needs a level"):
        mesh.to_xarray(patch=mesh.patches[0], fields="n", composite=True)


def test_the_corners_of_the_patches() -> None:
    mesh = AMRHierarchy((4, 8), bounds=((-1.0, 1.0), (0.0, 2.0)), comm=COMM)
    mesh.add_patch(1, ((2, 6), (4, 12)))
    np.testing.assert_allclose(mesh.corners(), [[-1, 0, 1, 2], [-0.5, 0.5, 0.5, 1.5]])
    assert AMRHierarchy((4,), comm=COMM).corners().shape == (1, 2)


def test_a_patch_deep_down_needs_only_its_own_nodes() -> None:
    """All nodes of level 40 would be 128 TB."""
    mesh = AMRHierarchy((16,), comm=COMM)
    for level in range(1, 41):
        mesh.add_patch(level, ((0, 16),))
    mesh.allocate_field("n")
    mesh.allocate_field("phi", centering="node")
    patch, h = mesh.patches_at_level(40)[0], 2.0**-44
    data = mesh.to_xarray(patch=patch)
    np.testing.assert_allclose(data["x"], (np.arange(16) + 0.5) * h, rtol=1e-13)
    np.testing.assert_allclose(data["x_node"], np.arange(17) * h, rtol=1e-13)
    assert mesh.corners()[-1].tolist() == [0.0, 16 * h]
    if patch.is_local:
        (x,) = patch.local_cell_centers(mesh, "n")
        assert set(x) <= set(data["x"].values)


@pytest.mark.parametrize("cached", [False, True])
def test_the_nodes_of_a_patch_are_those_of_its_level(cached: bool) -> None:
    nodes = np.array([0.0, 0.1, 0.3, 0.7, 1.5])
    mesh = AMRHierarchy((4, 4), axis_nodes=(nodes, None), comm=COMM)
    mesh.add_patch(1, ((0, 8), (2, 6)))
    patch = mesh.add_patch(2, ((4, 14), (6, 10)))
    if cached:
        for axis in range(2):
            mesh.node_positions(2, axis)
    own = patch.node_coordinates(mesh)
    for axis, (low, high) in enumerate(patch.box):
        np.testing.assert_array_equal(
            own[axis], mesh.node_positions(2, axis)[low : high + 1]
        )
    assert own[0][0] == nodes[1]


def test_datasets_of_other_geometries() -> None:
    mesh = AMRHierarchy(**GEOMETRIES["rz"], comm=COMM)
    mesh.allocate_field("n")
    data = mesh.to_xarray(level=0, length_units="m")
    assert data["n"].dims == ("r", "z")
    assert data.attrs["geometry"] == "cylindrical"

    nodes = np.linspace(0.0, 1.0, 9) ** 2
    mesh = AMRHierarchy((8,), axis_nodes=(nodes,), comm=COMM)
    mesh.allocate_field("phi", centering="node")
    np.testing.assert_array_equal(mesh.to_xarray(level=0)["x_node"], nodes)

    mesh = AMRHierarchy(**GEOMETRIES["annulus"], comm=COMM)
    mesh.allocate_field("n")
    mesh.allocate_field("phi", centering="node")
    data = mesh.to_xarray(level=0, length_units="m")
    assert data["n"].dims == ("xi", "eta")
    assert "units" not in data["xi"].attrs
    assert data["x"].attrs == {"long_name": "x", "units": "m"}
    assert data.attrs["geometry"] == "mapped"
    np.testing.assert_allclose(
        data["y_node"], np.outer(data["xi_node"], np.sin(data["eta_node"])), atol=1e-15
    )
    radius = np.hypot(data["x"].values, data["y"].values)
    np.testing.assert_allclose(radius[:, 0], data["xi"])


@pytest.mark.parametrize("geometry", ["rz", "annulus"])
@pytest.mark.parametrize("composite", [False, True])
def test_the_nodes_are_there_without_a_nodal_field(
    geometry: str, composite: bool
) -> None:
    """The corners of the cells, the same as with a nodal field, on the root only."""
    mesh = AMRHierarchy(**GEOMETRIES[geometry], comm=COMM)
    mesh.allocate_field("n")
    mesh.allocate_field("phi", centering="node")
    data = mesh.to_xarray(level=0, fields="n", length_units="m", composite=composite)
    both = mesh.to_xarray(level=0, length_units="m")
    assert list(data.data_vars) == ["n"]
    assert set(data.coords) == set(both.coords)
    for name in both.coords:
        assert data[name].identical(both[name])
    only = mesh.to_xarray(level=0, fields="n", root=0)
    assert (only is None) == (RANK != 0)


def test_every_centering_on_a_mapped_hierarchy() -> None:
    """The physical position of every point, under a name of its own per centering."""
    mesh = AMRHierarchy(**GEOMETRIES["annulus"], comm=COMM)
    centerings = ("cell", "node", "x-face", "y-face", "x-edge", "y-edge")
    for centering in centerings:
        mesh.allocate_field(centering, centering=centering)
    data = mesh.to_xarray(level=0)
    assert data["xi"].attrs == data["xi_node"].attrs == {"long_name": r"$\xi$"}
    assert data["eta"].attrs == data["eta_node"].attrs == {"long_name": r"$\eta$"}
    for centering in centerings:
        suffix = "" if centering == "cell" else "_" + centering.replace("-", "_")
        field = data[centering]
        radius, angle = (field[dim].values for dim in field.dims)
        x, y = data["x" + suffix], data["y" + suffix]
        assert x.dims == y.dims == field.dims
        np.testing.assert_allclose(x, np.outer(radius, np.cos(angle)), atol=1e-14)
        np.testing.assert_allclose(y, np.outer(radius, np.sin(angle)), atol=1e-14)
        nodal = {"node": (1, 1), "x-face": (1, 0), "y-face": (0, 1)} | {
            "x-edge": (0, 1),
            "y-edge": (1, 0),
        }
        extra = nodal.get(centering, (0, 0))
        assert field.shape == (8 + extra[0], 12 + extra[1])


def test_a_field_named_like_a_coordinate() -> None:
    mesh = AMRHierarchy((4, 4), comm=COMM)
    mesh.allocate_field("x")
    with pytest.raises(ValueError, match="field 'x' has the name of a coordinate"):
        mesh.to_xarray(level=0)


def test_what_a_dataset_is_made_of() -> None:
    mesh = build(COMM)
    for wrong in ({}, {"level": 0, "patch": mesh.patches[0]}):
        with pytest.raises(ValueError, match="either a level or a patch"):
            mesh.to_xarray(**wrong)
    with pytest.raises(ValueError, match="no level 3"):
        mesh.to_xarray(level=3)
    with pytest.raises(KeyError, match="no field 'psi'"):
        mesh.to_xarray(level=0, fields=["psi"])


@pytest.mark.parametrize("missing", ["h5py", "xarray"])
def test_a_missing_package_is_named(path, monkeypatch, missing: str) -> None:
    real = builtins.__import__

    def without(name, *args, **kwargs):
        if name == missing:
            raise ImportError(name)
        return real(name, *args, **kwargs)

    mesh = build(COMM)
    monkeypatch.setattr(builtins, "__import__", without)
    with pytest.raises(ImportError, match="uv add"):
        mesh.save(path) if missing == "h5py" else mesh.to_xarray(level=0)
