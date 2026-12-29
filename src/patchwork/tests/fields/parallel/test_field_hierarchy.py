"""A `Field` on a hierarchy: handles, temporaries, regrids and what does not combine.

Rank-count agnostic, as `test_field_algebra`, which has the operations themselves.
"""

from __future__ import annotations

import gc
import operator
import time
import tracemalloc
import weakref
from typing import Any

import cunumpy as xp
import numpy as np
import pytest
from maybempi import MPI

from patchwork import AMRHierarchy, Field, UniformMesh
from patchwork.fields.mesh import Mesh
from patchwork.tests.unit._components_job import mesh_of, tags_of

SIZE = MPI.COMM_WORLD.Get_size()


def filled(field: Field, seed: int = 0) -> Field:
    """Random values on the patches' own nodes."""
    rng = np.random.default_rng([seed, MPI.COMM_WORLD.Get_rank()])
    for patch in field.mesh.local_patches:
        local = field.on_patch(patch).local
        local[...] = xp.asarray(rng.uniform(0.5, 2.0, local.shape))
    return field


def arrays(field: Field) -> list[np.ndarray]:
    return [
        xp.to_numpy(field.on_patch(p).local).copy() for p in field.mesh.local_patches
    ]


def assert_equal(mine: list[np.ndarray], theirs: list[np.ndarray]) -> None:
    for a, b in zip(mine, theirs, strict=True):
        np.testing.assert_array_equal(a, b)


# Handles and temporaries ------------------------------------------------------#


def test_a_name_registers_the_field_and_the_handles_share_it() -> None:
    mesh = mesh_of(2)
    assert isinstance(mesh, Mesh)
    field = Field(mesh, name="E", num_components=3)
    phi = Field(mesh, name="phi", dtype=np.float32)
    assert (field.name, phi.name) == ("E", "phi")
    assert mesh.field_names == ("E", "phi")
    assert mesh.num_components("E") == 3
    assert mesh.num_components("phi") is None  # a scalar field, for the solvers
    assert mesh.centering("E") == "node" and phi.dtype == np.float32
    handle = mesh.field("E")
    filled(field)
    assert handle.mesh is mesh and handle.name == "E"
    assert_equal(arrays(handle), arrays(field))
    for patch in mesh.local_patches:
        assert phi.on_patch(patch).shape == (*patch.node_shape, 1)
        assert np.shares_memory(
            handle.on_patch(patch).local, patch.field("E").local_with_halos
        )
        assert np.shares_memory(
            phi.on_patch(patch).local, patch.field("phi").local_with_halos
        )


def test_the_results_are_not_registered() -> None:
    mesh = mesh_of(2)
    e, b = filled(Field(mesh, 3, name="E")), filled(Field(mesh, 3))
    for result in (b, e.cross(b), 2 * e, e.copy(), e.astype(np.float32), e.dot(b)):
        assert result.name is None
    assert e.astype(float, copy=False).name == "E"
    assert mesh.field_names == ("E",)


def test_names_that_are_unknown_or_taken() -> None:
    mesh = mesh_of(2)
    Field(mesh, name="E")
    with pytest.raises(KeyError, match="'B'"):
        mesh.field("B")
    with pytest.raises(ValueError, match="unique, got 'E'"):
        Field(mesh, name="E")
    with pytest.raises(ValueError, match="non-empty"):
        Field(mesh, name="")
    with pytest.raises(ValueError, match="num_components"):
        Field(mesh, 0)
    with pytest.raises(ValueError, match="keeps no fields by name"):
        Field(UniformMesh(1, (0.0,), (1.0,), 5), name="E")


def test_in_place_operations_write_into_the_registered_array() -> None:
    mesh = mesh_of(2)
    e, b = filled(Field(mesh, 3, name="E")), filled(Field(mesh, 3), 1)
    expected = [x + y for x, y in zip(arrays(e), arrays(b), strict=True)]
    registered = [patch.field("E") for patch in mesh.local_patches]
    e += b
    assert e.name == "E"
    for patch, array, values in zip(
        mesh.local_patches, registered, expected, strict=True
    ):
        assert patch.field("E") is array
        np.testing.assert_array_equal(xp.to_numpy(array.local), values)
    assert_equal(arrays(mesh.field("E")), expected)


def test_a_field_keeps_its_hierarchy_alive() -> None:
    field = Field(mesh_of(2), 3)
    gc.collect()
    assert len(arrays(field + 1.0)) == len(field.mesh.local_patches)


def test_many_evaluations_leave_nothing_behind() -> None:
    mesh = mesh_of(2)
    e, b = filled(Field(mesh, 3, name="E")), filled(Field(mesh, 3, name="B"))
    e.cross(b)
    kept = (len(mesh._flats), len(mesh._schedules), len(mesh._point_layouts))
    size = e.storage.data.nbytes
    gc.disable()  # a result is freed at once, not by the garbage collector
    try:
        gone = weakref.ref(e.cross(b).storage)
        assert gone() is None
    finally:
        gc.enable()
    tracemalloc.start()
    try:
        used = []
        for count in (10, 1000):
            for _ in range(count):
                e.cross(b)
            gc.collect()  # empties Python's own lists of free tuples
            used.append(tracemalloc.get_traced_memory()[0])
    finally:
        tracemalloc.stop()
    grown = used[1] - used[0]
    assert mesh.field_names == ("E", "B")
    assert kept == (len(mesh._flats), len(mesh._schedules), len(mesh._point_layouts))
    assert grown < max(size, 10_000)  # less than one result, of the 1000


# The hierarchy changes --------------------------------------------------------#


def test_regrid_moves_registered_fields_and_the_old_ones_stay() -> None:
    mesh = mesh_of(2)
    e, b = Field(mesh, 3, name="E"), filled(Field(mesh, 3))
    e.set_field_data(2.0)
    before = arrays(e)
    new = mesh.regrid(tags_of(mesh))
    assert new.field_names == ("E",)
    moved = new.field("E")
    assert all((a == 2.0).all() for a in arrays(moved))
    for combine in (operator.add, operator.iadd, np.maximum, Field.cross, Field.dot):
        with pytest.raises(ValueError, match=r"new\.field\('E'\)"):
            combine(e, moved)
        with pytest.raises(ValueError, match=r"new\.field\('E'\)"):
            combine(b, moved)
    # an old field works with the others of the old hierarchy, a new one with the new
    moved += Field(new, 3) + 1.0
    assert_equal(arrays(e), before)
    assert_equal(arrays(e + b), [2.0 + a for a in arrays(b)])
    assert all((a == 3.0).all() for a in arrays(moved))
    if new.local_patches:
        with pytest.raises(ValueError, match="after a regrid"):
            e.on_patch(new.local_patches[0])
        with pytest.raises(ValueError, match="after a regrid"):
            b.on_patch(new.local_patches[0])


def test_after_add_patch_a_handle_has_the_patch_and_a_temporary_raises() -> None:
    mesh = mesh_of(2)
    e, temporary = filled(Field(mesh, 3, name="E")), filled(Field(mesh, 3))
    before = arrays(e)
    patch = mesh.add_patch(level=1, box=((0, 4), (0, 4)), ranks=0)
    use: Any
    for use in (
        lambda: temporary + 1.0,
        lambda: e + temporary,
        lambda: np.sqrt(temporary),
        lambda: temporary.cross(e),
        lambda: temporary.fill_halos(),
        lambda: temporary.dtype,
        lambda: temporary.on_patch(patch),
        lambda: operator.iadd(temporary, 1.0),
    ):
        with pytest.raises(RuntimeError, match="before a patch was added"):
            use()
    assert "unregistered" in repr(temporary)
    if patch.is_local:
        assert (e.on_patch(patch).local == 0.0).all()
        e.on_patch(patch).local[...] = 4.0
    result = 2.0 * e
    kept = [p for p in mesh.local_patches if p is not patch]
    for old, values in zip(kept, before, strict=True):
        np.testing.assert_array_equal(
            xp.to_numpy(result.on_patch(old).local), 2.0 * values
        )
    if patch.is_local:
        assert (result.on_patch(patch).local == 8.0).all()
    result + Field(mesh, 3)  # both have the patch


# What does not combine --------------------------------------------------------#


@pytest.mark.parametrize("centering", ["cell", "x-face"])
def test_other_centerings_are_refused(centering: str) -> None:
    mesh = mesh_of(2)
    mesh.allocate_field("u", centering=centering)
    with pytest.raises(NotImplementedError, match=f"{centering}-centered"):
        mesh.field("u")
    mismatch = Field(mesh).storage.mismatch(mesh.storage("u"))
    assert mismatch == f"centering 'node' and {centering!r}"


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"halo": 2}, "halo widths 1 and 2"),
        ({"halo": 0}, "halo widths 1 and 0"),
        ({"split": None}, r"split along the axes \(0,\) and \(\)"),
        ({"split": (0, 1)}, r"split along the axes \(0,\) and \(0, 1\)"),
    ],
)
def test_other_halos_and_splits_are_refused(options: dict, match: str) -> None:
    mesh = mesh_of(2)
    mesh.allocate_field("u", centering="node", num_components=3, **options)
    other = mesh.field("u")
    for combine in (operator.add, operator.iadd, np.maximum, Field.cross, Field.dot):
        with pytest.raises(ValueError, match=match):
            combine(Field(mesh, 3), other)
    # the results of such a field have its options
    assert ((other + 1.0).cross(other) + other.copy(copy_data=False)).name is None


def test_the_same_split_written_in_another_way_combines() -> None:
    mesh = mesh_of(2)
    mesh.allocate_field("u", centering="node", split=(-2,))
    assert (mesh.field("u") + Field(mesh)).num_components == 1


def test_a_field_on_a_uniform_grid_does_not_combine() -> None:
    on_patches = Field(mesh_of(2), 3)
    uniform = Field(UniformMesh(2, (0.0, 0.0), (1.0, 1.0), 9), 3)
    for combine in (operator.add, operator.iadd, Field.cross, Field.dot):
        with pytest.raises(ValueError, match="AMRHierarchy and UniformMesh"):
            combine(on_patches, uniform)
        with pytest.raises(ValueError, match="UniformMesh and AMRHierarchy"):
            combine(uniform, on_patches)


def test_an_array_has_one_value_per_component() -> None:
    field = Field(mesh_of(2), 3)
    for wrong in (np.ones(2), np.ones((9, 9, 3)), np.ones((9, 9))):
        with pytest.raises(ValueError, match="one value per component"):
            field + wrong


# Patches and blocks -----------------------------------------------------------#


def test_one_patch_on_every_rank_has_a_local_array() -> None:
    boxes = [((4 * i, 4 * i + 4), (0, 6)) for i in range(SIZE)]
    each = AMRHierarchy(
        base_shape=(4 * SIZE, 6),
        base_boxes=boxes,
        base_ranks=list(range(SIZE)),
        comm=MPI.COMM_WORLD,
    )
    shared = AMRHierarchy(base_shape=(4 * SIZE, 6), comm=MPI.COMM_WORLD)
    for mesh in (each, shared):
        field = filled(Field(mesh, 3))
        (patch,) = mesh.local_patches
        assert np.shares_memory(field.local, field.on_patch(patch).local)
        assert field.field_data.shape == (*patch.node_shape, 3)
        halo = tuple(n + 2 for n in field.local.shape[:-1])
        assert field.local_with_halos.shape == (*halo, 3)
        np.testing.assert_array_equal(field.local, arrays(field)[0])


def test_several_patches_on_a_rank_have_none() -> None:
    field = Field(mesh_of(2), 3)
    for name in ("local", "local_with_halos", "field_data"):
        with pytest.raises(RuntimeError, match=r"use field\.on_patch\(patch\)"):
            getattr(field, name)
    with pytest.raises(TypeError, match="no patches"):
        Field(UniformMesh(1, (0.0,), (1.0,), 5)).on_patch(field.mesh.patches[0])


@pytest.mark.mpi(min_size=2)
def test_a_rank_without_patches_has_empty_fields() -> None:
    mesh = mesh_of(2, "idle")
    e, b = filled(Field(mesh, 3, name="E")), filled(Field(mesh, 3))
    results = [e.cross(b), e.dot(b), 2 * e + b, np.sqrt(e), e.magnitude(), e.copy()]
    e /= b
    if mesh.local_patches:
        return
    with pytest.raises(RuntimeError, match="holds no part"):
        b.on_patch(mesh.patches[0])
    for result in [*results, e]:
        assert result.storage.values.shape == (0, result.num_components)
        assert result.dtype == float


def test_what_needs_the_whole_grid_says_so() -> None:
    mesh = AMRHierarchy(base_shape=(8, 8), comm=MPI.COMM_WORLD)  # also with one patch
    field = Field(mesh)
    points = np.full((2, 1), 0.5)
    calls: list[Any] = [
        lambda: field.gather(points),
        lambda: field.scatter(points, np.ones(1)),
        lambda: field.deposit_density(points, np.ones(1)),
        lambda: field.set_field_data(np.zeros((9, 9))),
        lambda: field.get_field_data(gathered=True),
        lambda: field.set_value((0, 0), 1.0),
        lambda: field.get_value((0, 0)),
        lambda: field.component(0),
        lambda: field.set_node_cuts(None),
        lambda: field.distributed,
        lambda: field[0],
        lambda: np.asarray(field),
        lambda: field.export("field.nc"),
        *(getattr(field, name) for name in ("sum", "mean", "min", "max", "smooth")),
        *(getattr(field, name) for name in ("gradient", "node_volumes", "to_numpy")),
        *(getattr(field, name) for name in ("to_cupy", "evaluate", "plot")),
    ]
    for call in calls:
        with pytest.raises(NotImplementedError, match="UniformMesh|AMRHierarchy"):
            call()


# The storage and the hierarchy's operations -----------------------------------#


def test_the_operations_of_the_hierarchy_take_a_result() -> None:
    mesh = mesh_of(2)
    mesh.allocate_field("plane", centering="node")
    plane = mesh.field("plane")
    for patch in mesh.local_patches:
        x, y = patch.local_node_coordinates(mesh, "plane")
        plane.on_patch(patch).local[..., 0] = xp.asarray(1.0 + 2.0 * x - y)
    points = np.random.default_rng(3).uniform(0.05, 0.95, (2, 200))
    points = points[:, mesh.owner(*points, "plane") == mesh.comm.Get_rank()]
    values = mesh.interpolate(*points, (2.0 * plane).storage)
    exact = 2.0 * (1.0 + 2.0 * points[0] - points[1])
    np.testing.assert_allclose(xp.to_numpy(values), exact, atol=1e-13)


def test_the_halos_of_a_result_are_stale_until_they_are_filled() -> None:
    mesh = mesh_of(2, periodic=False)
    e = Field(mesh, 3, name="E")
    assert not e.storage.stale_halos and not Field(mesh).storage.stale_halos
    filled(e).fill_halos()
    assert not e.storage.stale_halos and not e.copy().storage.stale_halos
    result = e * e
    assert result.storage.stale_halos and not e.storage.stale_halos
    result.fill_halos()
    assert not result.storage.stale_halos
    e *= e
    assert e.storage.stale_halos and e.copy().storage.stale_halos
    e.fill_halos()
    assert not e.storage.stale_halos
    np.testing.assert_array_equal(e.storage.values, result.storage.values)
    for change in (mesh.restrict, mesh.accumulate_halos):
        change("E")
        assert mesh.field("E").storage.stale_halos
        mesh.exchange_halos("E", level=1)  # not all of them
        assert e.storage.stale_halos
        mesh.exchange_halos("E")
        assert not e.storage.stale_halos
    e.exchange_halos()  # the scatter-add of a deposit
    assert e.storage.stale_halos


@pytest.mark.parametrize("kind", ["r-z", "mapped"])
def test_other_geometries_work_on_the_stored_components(kind: str) -> None:
    options: dict[str, Any] = (
        {"bounds": ((0.0, 1.0), (0.0, 2.0)), "geometry": "cylindrical"}
        if kind == "r-z"
        else {"map": "annulus", "bounds": ((1.0, 2.0), (0.0, 1.0))}
    )
    mesh = AMRHierarchy(base_shape=(8, 8), comm=MPI.COMM_WORLD, **options)
    mesh.add_patch(level=1, box=((4, 12), (4, 12)))
    e, b = filled(Field(mesh, 3, name="E")), filled(Field(mesh, 3), 1)
    pairs = list(zip(arrays(e), arrays(b), strict=True))
    assert_equal(arrays(e.cross(b)), [np.cross(x, y) for x, y in pairs])
    assert_equal(arrays(e.dot(b)), [np.sum(x * y, -1)[..., None] for x, y in pairs])
    assert_equal(arrays(2 * e + b), [2 * x + y for x, y in pairs])
    assert_equal(arrays(np.sqrt(e)), [np.sqrt(x) for x, _ in pairs])


def test_the_repr_names_the_field() -> None:
    mesh = mesh_of(2)
    assert "'E'" in repr(Field(mesh, 3, name="E"))
    assert "num_components=3" in str(Field(mesh, 3))


@pytest.mark.skipif(SIZE > 1, reason="a timing on one rank")
def test_the_cross_product_on_1024_patches_costs_that_of_one_array() -> None:
    """No loop over the patches: the smallest time of alternating calls, within 1.2."""
    side = 16
    boxes = [
        ((i * side, (i + 1) * side), (j * side, (j + 1) * side))
        for i, j in np.ndindex(32, 32)
    ]
    mesh = AMRHierarchy(base_shape=(32 * side, 32 * side), base_boxes=boxes)
    assert len(mesh.patches) == 1024
    e, b = filled(Field(mesh, 3)), filled(Field(mesh, 3), 1)
    x, y = e.storage.values.copy(), b.storage.values.copy()
    times: list[list[float]] = [[], []]
    for _ in range(20):
        for seconds, call in zip(
            times, (lambda: e.cross(b), lambda: xp.cross(x, y)), strict=True
        ):
            start = time.perf_counter()
            call()
            seconds.append(time.perf_counter() - start)
    assert min(times[0]) <= 1.2 * min(times[1])
