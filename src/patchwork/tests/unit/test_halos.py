"""Halo exchange between patches and restriction to coarse patches.

The checks look at every point of every rank's storage, so the file runs
serially and under ``mpirun -n N python -m pytest`` (see ``test_mpi.py``), with
the patches spread over the ranks there are.
"""

from __future__ import annotations

import numpy as np
import pytest
from maybempi import MPI

from patchwork import AMRHierarchy
from patchwork.mesh import schedules
from patchwork.mesh.hierarchy import staggering

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
RANK = WORLD.Get_rank()
SENTINEL = 1.0e9
HALO = 2

#: Level, box and ranks of the fine patches, on a 16 x 12 base periodic in y.
PATCHES = (
    (1, ((4, 14), (0, 24)), tuple(sorted({0, SIZE - 1}))),  # along the periodic axis
    (1, ((14, 24), (6, 18)), 1 % SIZE),  # touches the one before
    (1, ((0, 4), (8, 16)), SIZE - 1),  # at the lower x wall
    (1, ((26, 32), (18, 24)), 0),  # at the upper x wall and the periodic face
    (2, ((12, 24), (8, 20)), None),  # every rank
    (2, ((24, 32), (16, 24)), (SIZE - 1,)),  # over two level-1 patches
)


def hierarchy(centering: str) -> AMRHierarchy:
    mesh = AMRHierarchy(base_shape=(16, 12), periodic=(False, True), comm=WORLD)
    for level, box, ranks in PATCHES:
        mesh.add_patch(level=level, box=box, ranks=ranks)
    mesh.allocate_field("u", halo=HALO, centering=centering)
    return mesh


def linear(x, y):
    return 1.0 + 2.0 * x


def periodic(x, y):
    return 1.0 + 2.0 * x + 0.3 * np.cos(2.0 * np.pi * y)


#: The centerings of the 2D checks: cells, nodes and the two kinds of faces (the
#: x-faces are the y-edges in 2D, the y-faces the x-edges).
CENTERINGS_2D = ["cell", "node", "x-face", "y-face"]


def own_points(mesh: AMRHierarchy, patch, nodal: tuple[bool, ...]):
    return tuple((lo, hi + on) for (lo, hi), on in zip(patch.box, nodal, strict=True))


def contains(mesh, level, i, j, nodal):
    """Whether level points (i, j), j taken modulo the period, are points of a patch."""
    n_y = mesh.level_shape(level)[1]
    found = np.zeros(i.shape, dtype=bool)
    for patch in mesh.patches_at_level(level):
        (x0, x1), (y0, y1) = own_points(mesh, patch, nodal)
        for jj in (j % n_y, j % n_y + n_y):
            found |= (i >= x0) & (i < x1) & (jj >= y0) & (jj < y1)
    return found


def storage_points(mesh, patch, nodal):
    """Level indices of every point of this rank's storage of field ``u``."""
    layout = patch.field("u").layout
    axes = [
        lo + np.arange(b0 - h, b1 + h)
        for (lo, _), (b0, b1), h in zip(
            patch.box, layout.index_bounds, layout.halo, strict=True
        )
    ]
    return np.meshgrid(*axes, indexing="ij")


def coordinates(mesh, level, i, j, nodal):
    dx, dy = mesh.spacing(level)
    return (i + 0.5 * (not nodal[0])) * dx, (j + 0.5 * (not nodal[1])) * dy


def fill(mesh, function, nodal, interior_only=True, name="u"):
    """``function`` on the patches' own points; the halos hold the sentinel."""
    for patch in mesh.local_patches:
        i, j = storage_points(mesh, patch, nodal)
        storage = patch.field(name).local_with_halos
        storage[...] = SENTINEL
        values = function(*coordinates(mesh, patch.level, i, j, nodal))
        storage[HALO:-HALO, HALO:-HALO] = values[HALO:-HALO, HALO:-HALO]


def complete_stencil(mesh, level, i, j, nodal):
    """Whether every coarse point with a weight is a point of the level below."""
    ratio = mesh.refinement_ratio
    ok = np.ones(i.shape, dtype=bool)
    stencil = []
    for values, on in zip((i, j), nodal, strict=True):
        position = values / ratio if on else (values + 0.5) / ratio - 0.5
        lower = np.floor(position).astype(int)
        stencil.append((lower, position - lower))
    (ci, wi), (cj, wj) = stencil
    n_x = mesh.level_shape(level - 1)[0]
    for a in (0, 1):
        for b in (0, 1):
            weight = (wi if a else 1 - wi) * (wj if b else 1 - wj)
            pi, pj = ci + a, cj + b
            inside = (pi >= 0) & (pi < n_x + nodal[0])
            there = contains(mesh, level - 1, np.clip(pi, 0, None), pj, nodal) & inside
            ok &= (weight == 0.0) | there
    return ok


@pytest.mark.parametrize("centering", CENTERINGS_2D)
@pytest.mark.parametrize("function", [linear, periodic], ids=["linear", "periodic"])
def test_every_halo_point_gets_its_value(centering, function) -> None:
    nodal = staggering(centering, 2)
    mesh = hierarchy(centering)
    fill(mesh, function, nodal)

    mesh.exchange_halos("u")

    counts = {"copied": 0, "interpolated": 0, "outside": 0}
    for patch in mesh.local_patches:
        level = patch.level
        i, j = storage_points(mesh, patch, nodal)
        storage = np.asarray(patch.field("u").local_with_halos)
        expected = function(*coordinates(mesh, level, i, j, nodal))
        (x0, x1), (y0, y1) = own_points(mesh, patch, nodal)
        ghost = ~((i >= x0) & (i < x1) & (j >= y0) & (j < y1))
        n_x = mesh.level_shape(level)[0]
        outside = (i < 0) | (i >= n_x + nodal[0])
        copied = ghost & ~outside & contains(mesh, level, i, j, nodal)
        rest = ghost & ~outside & ~copied

        np.testing.assert_array_equal(storage[~ghost], expected[~ghost])
        np.testing.assert_allclose(
            storage[copied], expected[copied], rtol=0, atol=1e-12
        )
        assert np.all(storage[ghost & outside] == SENTINEL)
        counts["copied"] += int(copied.sum())
        counts["outside"] += int((ghost & outside).sum())
        if level == 0:
            continue
        exact = rest & complete_stencil(mesh, level, i, j, nodal)
        tolerance = 1e-12 if function is linear else 0.02
        np.testing.assert_allclose(
            storage[exact], expected[exact], rtol=0, atol=tolerance
        )
        # a partial stencil: a mean of values of the function
        partial = rest & ~exact
        assert np.all((storage[partial] > 0.0) & (storage[partial] < 4.0))
        counts["interpolated"] += int(rest.sum())
    totals = {key: WORLD.allreduce(value, op=MPI.SUM) for key, value in counts.items()}
    assert all(totals.values()), totals  # every kind of halo point was seen


@pytest.mark.parametrize("centering", CENTERINGS_2D)
def test_restriction_goes_down_level_by_level(centering) -> None:
    nodal = staggering(centering, 2)
    mesh = hierarchy(centering)
    by_level = {
        0: lambda x, y: np.full_like(x, SENTINEL),
        1: lambda x, y: linear(x, y) + 100.0,
    }
    for patch in mesh.local_patches:
        i, j = storage_points(mesh, patch, nodal)
        function = by_level.get(patch.level, linear)
        patch.field("u").local_with_halos[...] = function(
            *coordinates(mesh, patch.level, i, j, nodal)
        )

    mesh.restrict("u")

    ratio = mesh.refinement_ratio

    def children(i, j, scale):
        """The fine points a coarse point takes: coinciding along node axes, all along cell axes."""
        offsets = [(0,) if on else range(scale) for on in nodal]
        return [(i * scale + a, j * scale + b) for a in offsets[0] for b in offsets[1]]

    def under(level, i, j):
        """Whether all the points of ``level + 1`` that a point of ``level`` takes are there."""
        found = np.ones(i.shape, dtype=bool)
        for ci, cj in children(i, j, ratio):
            found &= contains(mesh, level + 1, ci, cj, nodal)
        return found

    def level1(ci, cj):
        """A level-1 point after the restriction: level 2's mean where under it."""
        own = linear(*coordinates(mesh, 1, ci, cj, nodal))
        return np.where(under(1, ci, cj), own, own + 100.0)

    for patch in mesh.local_patches:
        if patch.level == 2:
            continue
        i, j = storage_points(mesh, patch, nodal)
        inner = (slice(HALO, -HALO), slice(HALO, -HALO))
        i, j = i[inner], j[inner]
        values = np.asarray(patch.field("u").local_with_halos)[inner]
        expected = by_level[patch.level](*coordinates(mesh, patch.level, i, j, nodal))
        covered = under(patch.level, i, j)
        if patch.level == 1:
            # the mean of a linear function over the fine points is its value
            fine = linear(*coordinates(mesh, 1, i, j, nodal))
        else:
            parts = children(i, j, ratio)
            fine = sum(level1(ci, cj) for ci, cj in parts) / len(parts)
        expected = np.where(covered, fine, expected)
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-9)
        assert covered.any() or patch.level == 1 or SIZE > 1


def test_schedules_are_kept_until_a_patch_is_added() -> None:
    mesh = hierarchy("cell")
    mesh.exchange_halos("u")
    mesh.restrict("u")
    kept = dict(mesh._schedules)

    mesh.exchange_halos("u")
    assert mesh._schedules == kept
    mesh.add_patch(level=1, box=((26, 32), (0, 6)), ranks=0)
    assert not mesh._schedules
    mesh.exchange_halos("u")
    assert any(key[0] == "halo" for key in mesh._schedules)
    with pytest.raises(KeyError, match="no field 'v'"):
        mesh.exchange_halos("v")


def test_a_field_without_halo_needs_no_exchange() -> None:
    mesh = AMRHierarchy(base_shape=(8, 8), comm=WORLD)
    mesh.add_patch(level=1, box=((4, 12), (4, 12)), ranks=0)
    mesh.allocate_field("u", halo=0)
    for patch in mesh.local_patches:
        patch.field("u").local[...] = 2.0
    mesh.exchange_halos("u")
    mesh.restrict("u")
    for patch in mesh.local_patches:
        assert np.all(np.asarray(patch.field("u").local) == 2.0)


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_box_index_finds_every_overlapping_box(ndim: int) -> None:
    from patchwork.mesh.box_index import BoxIndex
    from patchwork.mesh.halos import _overlap

    rng = np.random.default_rng(ndim)
    lower = rng.integers(0, 60, (80, ndim))
    boxes = [
        tuple((int(lo), int(lo + n)) for lo, n in zip(row, size, strict=True))
        for row, size in zip(lower, rng.integers(1, 12, (80, ndim)), strict=True)
    ]
    index = BoxIndex(boxes)
    for _ in range(200):
        start = rng.integers(-10, 70, ndim)
        query = tuple(
            (int(s), int(s + n))
            for s, n in zip(start, rng.integers(1, 15, ndim), strict=True)
        )
        expected = [k for k, box in enumerate(boxes) if _overlap(box, query)]
        found = index.candidates(query)
        assert set(expected) <= set(found)
        assert found == sorted(found)
    assert index.candidates(((5, 5),) * ndim) == []


def test_the_halo_schedule_of_many_patches_matches_their_neighbours() -> None:
    # 256 tiles of 4 x 4 fine cells: each halo filled from its neighbours
    mesh = AMRHierarchy(base_shape=(32, 32), periodic=(True, False))
    for i in range(0, 64, 4):
        for j in range(16, 48, 2):
            mesh.add_patch(level=1, box=((i, i + 4), (j, j + 2)))
    mesh.allocate_field("u", halo=1)
    for patch in mesh.local_patches:
        x, y = patch.local_cell_centers(mesh, "u")
        patch.field("u").local[...] = x + 2 * y
    mesh.exchange_halos("u")
    for patch in mesh.local_patches:
        field = patch.field("u")
        x, y = patch.local_cell_centers(mesh, "u")
        h = mesh.spacing(1)
        with_halo = np.asarray(field.local_with_halos)
        # the halo row above (same level or interpolated, both exact for a
        # linear function away from the periodic seam)
        inner = slice(1, -1)
        expected = x + 2 * (y + h[1])
        if patch.box[0][0] > 0 and patch.box[0][1] < 64:
            np.testing.assert_allclose(
                with_halo[inner, -1], expected[:, -1], atol=1e-12
            )


def _quadratic(*x):
    """A full quadratic polynomial in 1, 2 or 3 variables."""
    value = 1.0 + 0.5 * x[0] - 0.8 * x[0] ** 2
    for axis, xa in enumerate(x[1:], start=1):
        value = value + (axis - 2.5) * xa + 0.3 * axis * xa**2 - 0.7 * x[0] * xa
    if len(x) == 3:
        value = value + 1.1 * x[1] * x[2]
    return value


def _fill_levels(mesh, function, centering, halo, offset=None):
    """``function`` at the own points of every patch (plus ``offset[level]``), halos at the sentinel.

    Returns the exact values on each local patch's storage, by patch.
    """
    exact = {}
    nodal = staggering(centering, mesh.ndim)
    for patch in mesh.local_patches:
        h = mesh.spacing(patch.level)
        lower = mesh.lower_bound
        axes = [
            x0 + (np.arange(b0 - halo, b1 + halo + on) + 0.5 * (not on)) * dx
            for (b0, b1), dx, x0, on in zip(patch.box, h, lower, nodal, strict=True)
        ]
        values = function(*np.meshgrid(*axes, indexing="ij"))
        storage = patch.field("u").local_with_halos
        storage[...] = SENTINEL
        inner = (slice(halo, -halo),) * mesh.ndim
        storage[inner] = values[inner] + (offset or {}).get(patch.level, 0.0)
        exact[id(patch)] = values
    return exact


@pytest.mark.parametrize("centering", ["node", "cell", "x-face", "x-edge"])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_quadratic_halos_reproduce_quadratic_polynomials(centering, ndim) -> None:
    nodal = staggering(centering, ndim)
    base = (8, 6, 4)[:ndim]
    mesh = AMRHierarchy(base_shape=base, comm=WORLD)
    # one patch at the lower walls, one inside
    mesh.add_patch(level=1, box=tuple((0, 6) for _ in range(ndim)))
    mesh.add_patch(level=1, box=((10, 14),) + tuple((2, 6) for _ in range(ndim - 1)))
    mesh.allocate_field("u", halo=HALO, centering=centering, split=None)
    exact = _fill_levels(mesh, _quadratic, centering, HALO)

    mesh.exchange_halos("u", interpolation="quadratic")

    for patch in mesh.local_patches:
        values = np.asarray(patch.field("u").local_with_halos)
        inside = values != SENTINEL
        # the halo points in the domain are filled, and exactly
        own = np.prod(
            [hi - lo + on for (lo, hi), on in zip(patch.box, nodal, strict=True)]
        )
        assert patch.level == 0 or inside.sum() > own
        np.testing.assert_allclose(
            values[inside], exact[id(patch)][inside], rtol=0, atol=1e-12
        )
    # the bilinear halos are not exact for it
    mesh.exchange_halos("u")
    errors = [
        np.abs(np.asarray(p.field("u").local_with_halos) - exact[id(p)]).max()
        for p in mesh.local_patches
        if p.level == 1
    ]
    assert WORLD.allreduce(max(errors, default=0.0), op=MPI.MAX) > 1e-4


def test_quadratic_halos_keep_the_shared_nodes() -> None:
    mesh = AMRHierarchy(base_shape=(8, 8), comm=WORLD)
    mesh.add_patch(level=1, box=((4, 12), (4, 12)))
    mesh.allocate_field("u", halo=HALO, centering="node", split=None)
    # the fine level disagrees with the coarse one by 5: its own nodes, those it
    # shares with the coarse level included, must keep their values
    _fill_levels(mesh, _quadratic, "node", HALO, offset={1: 5.0})
    before = {
        id(p): np.array(p.field("u").local_with_halos) for p in mesh.local_patches
    }

    mesh.exchange_halos("u", interpolation="quadratic")

    for patch in mesh.local_patches:
        values = np.asarray(patch.field("u").local_with_halos)
        own = (slice(HALO, -HALO),) * 2
        np.testing.assert_array_equal(values[own], before[id(patch)][own])
        if patch.level == 1:
            # halo nodes on coarse nodes take the coarse value (no offset)
            halo = np.ones(values.shape, dtype=bool)
            halo[own] = False
            assert np.all(np.abs(values[halo] - before[id(patch)][halo]) > 1.0)


def _laplacian_error(n: int, interpolation: str, periodic: bool) -> float:
    """Max error of the 5-point Laplacian at the edge nodes of a fine node patch."""

    def function(x, y):
        return np.sin(2.0 * np.pi * x + 0.3) * np.cos(2.0 * np.pi * y - 0.2)

    mesh = AMRHierarchy(base_shape=(n, n), periodic=(periodic,) * 2, comm=WORLD)
    # inside, or at the upper corner of a periodic domain (halos across the seam)
    box = ((n, 2 * n),) * 2 if periodic else ((n // 2, 3 * n // 2),) * 2
    mesh.add_patch(level=1, box=box)
    mesh.allocate_field("u", halo=1, centering="node", split=None)
    exact = _fill_levels(mesh, function, "node", 1)
    mesh.exchange_halos("u", interpolation=interpolation)
    error = 0.0
    for patch in mesh.local_patches:
        if patch.level != 1:
            continue
        u = np.asarray(patch.field("u").local_with_halos)
        h = mesh.spacing(1)[0]
        lap = (
            u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4 * u[1:-1, 1:-1]
        ) / h**2
        expected = -8.0 * np.pi**2 * exact[id(patch)][1:-1, 1:-1]
        edge = np.ones(lap.shape, dtype=bool)
        edge[1:-1, 1:-1] = False  # the nodes on the coarse-fine edge
        error = max(error, float(np.abs(lap - expected)[edge].max()))
    return WORLD.allreduce(error, op=MPI.MAX)


@pytest.mark.parametrize("periodic", [False, True], ids=["bounded", "periodic"])
def test_the_laplacian_at_a_coarse_fine_edge_converges_with_quadratic_halos(
    periodic,
) -> None:
    sizes = (8, 16, 32)
    bilinear = [_laplacian_error(n, "bilinear", periodic) for n in sizes]
    quadratic = [_laplacian_error(n, "quadratic", periodic) for n in sizes]
    # bilinear: O(1), does not go down; quadratic: first order or better
    assert bilinear[-1] > 0.5 * bilinear[0]
    assert bilinear[-1] > 1.0
    orders = np.log2(np.array(quadratic[:-1]) / np.array(quadratic[1:]))
    assert np.all(orders > 0.9), (quadratic, orders)
    assert quadratic[-1] < 0.1 * bilinear[-1]


def test_an_unknown_interpolation_is_refused() -> None:
    mesh = hierarchy("node")
    with pytest.raises(ValueError, match="interpolation must be one of"):
        mesh.exchange_halos("u", interpolation="cubic")


def test_two_fields_of_one_centering_share_the_build_and_give_the_same_values(
    monkeypatch,
):
    mesh = hierarchy("cell")
    calls = []
    original = schedules._mesh_schedules.kernel

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(schedules._mesh_schedules, "kernel", counting)
    schedules_before = dict(mesh._schedules)
    mesh.allocate_field("v", halo=HALO)
    assert not calls  # same geometry and placement as u: no kernel build
    assert mesh._schedules == schedules_before
    assert all(mesh._schedules[key] is value for key, value in schedules_before.items())
    nodal = staggering("cell", 2)
    for patch in mesh.local_patches:
        i, j = storage_points(mesh, patch, nodal)
        values = linear(*coordinates(mesh, patch.level, i, j, nodal))
        for name in ("u", "v"):
            storage = patch.field(name).local_with_halos
            storage[...] = SENTINEL
            storage[HALO:-HALO, HALO:-HALO] = values[HALO:-HALO, HALO:-HALO]
    for name in ("u", "v"):
        mesh.restrict(name)
        mesh.exchange_halos(name)
    assert not calls
    for patch in mesh.local_patches:
        np.testing.assert_array_equal(
            np.asarray(patch.field("u").local_with_halos),
            np.asarray(patch.field("v").local_with_halos),
        )


def test_a_field_added_after_the_first_halo_builds_no_new_geometry(monkeypatch):
    mesh = hierarchy("cell")
    fill(mesh, linear, staggering("cell", 2))
    mesh.exchange_halos("u")
    mesh.restrict("u")
    before = {
        id(patch): np.array(patch.field("u").local_with_halos)
        for patch in mesh.local_patches
    }
    calls = []
    original = schedules._mesh_schedules.kernel

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(schedules._mesh_schedules, "kernel", counting)
    mesh.allocate_field("v", halo=HALO)
    fill(mesh, linear, staggering("cell", 2), name="v")
    mesh.exchange_halos("v")
    mesh.restrict("v")
    assert not calls
    for patch in mesh.local_patches:
        np.testing.assert_array_equal(
            np.asarray(patch.field("v").local_with_halos), before[id(patch)]
        )


def test_the_schedules_are_built_before_the_first_call_on_every_rank(monkeypatch):
    mesh = hierarchy("node")
    assert any(key[0] == "halo" for key in mesh._schedules)
    assert any(key[0] == "restrict" for key in mesh._schedules)
    calls = []
    original = schedules._mesh_schedules.kernel

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(schedules._mesh_schedules, "kernel", counting)
    fill(mesh, linear, staggering("node", 2))
    mesh.restrict("u")
    mesh.exchange_halos("u")
    assert not calls


def test_the_cache_is_invalidated_by_adding_a_patch(monkeypatch):
    mesh = hierarchy("cell")
    mesh.exchange_halos("u")
    assert mesh._geometries and mesh._placements
    patch = mesh.add_patch(level=1, box=((26, 32), (0, 6)), ranks=0)
    assert not mesh._schedules and not mesh._geometries and not mesh._placements
    calls = []
    original = schedules._mesh_schedules.kernel

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(schedules._mesh_schedules, "kernel", counting)
    fill(mesh, linear, staggering("cell", 2))
    mesh.exchange_halos("u")
    assert calls
    # the new patch's periodic face is filled from its neighbour
    if patch.is_local:
        nodal = staggering("cell", 2)
        i, j = storage_points(mesh, patch, nodal)
        values = np.asarray(patch.field("u").local_with_halos)
        expected = linear(*coordinates(mesh, patch.level, i, j, nodal))
        inner = (slice(HALO, -HALO), slice(HALO, -HALO))
        np.testing.assert_array_equal(values[inner], expected[inner])
        # the halo at the periodic y face wraps to the other side of the patch
        np.testing.assert_allclose(
            values[HALO:-HALO, -HALO:], expected[HALO:-HALO, :HALO], atol=1e-12
        )


def test_changing_periodicity_rebuilds_the_schedules():
    mesh = AMRHierarchy(base_shape=(4, 4), periodic=(False, False), comm=WORLD)
    mesh.allocate_field("u", halo=HALO, split=None)
    patch = mesh.patches[0]
    if patch.is_local:
        field = patch.field("u")
        field.local[...] = np.arange(1.0, 17.0).reshape(4, 4)
    mesh.periodic = (True, True)
    mesh.exchange_halos("u")
    if patch.is_local:
        own = np.asarray(field.local)
        indices = [index % 4 for index in range(-HALO, 4 + HALO)]
        expected = own[np.ix_(indices, indices)]
        np.testing.assert_array_equal(np.asarray(field.local_with_halos), expected)


def test_one_patch_and_an_empty_fine_level_work():
    mesh = AMRHierarchy(
        base_shape=(8, 8),
        periodic=(True, True),
        base_ranks=(0,),
        comm=WORLD,
    )
    mesh.allocate_field("u", halo=HALO)
    if RANK == 0:
        field = mesh.patches[0].field("u")
        field.local[...] = np.arange(1.0, 65.0).reshape(8, 8)
    mesh.restrict("u")  # no fine level
    mesh.exchange_halos("u")
    if RANK == 0:
        own = np.asarray(field.local)
        # the periodic images fill the halo; use explicit wrapped indices
        indices = [index % 8 for index in range(-HALO, 8 + HALO)]
        expected = own[np.ix_(indices, indices)]
        np.testing.assert_array_equal(np.asarray(field.local_with_halos), expected)
    else:
        assert not mesh.local_patches


def test_a_rank_without_patches_takes_part_in_the_exchange():
    mesh = AMRHierarchy(
        base_shape=(8, 8),
        periodic=(False, True),
        base_ranks=(0,),
        comm=WORLD,
    )
    mesh.add_patch(level=1, box=((2, 6), (2, 10)), ranks=0)
    mesh.allocate_field("u", halo=HALO)
    nodal = staggering("cell", 2)
    for patch in mesh.local_patches:
        i, j = storage_points(mesh, patch, nodal)
        storage = patch.field("u").local_with_halos
        storage[...] = SENTINEL
        values = linear(*coordinates(mesh, patch.level, i, j, nodal))
        storage[HALO:-HALO, HALO:-HALO] = values[HALO:-HALO, HALO:-HALO]
    mesh.restrict("u")
    mesh.exchange_halos("u")
    reference = AMRHierarchy(
        base_shape=(8, 8),
        periodic=(False, True),
        base_ranks=(0,),
        comm=MPI.COMM_SELF,
    )
    reference.add_patch(level=1, box=((2, 6), (2, 10)), ranks=0)
    reference.allocate_field("u", halo=HALO)
    for patch in reference.local_patches:
        i, j = storage_points(reference, patch, nodal)
        storage = patch.field("u").local_with_halos
        storage[...] = SENTINEL
        values = linear(*coordinates(reference, patch.level, i, j, nodal))
        storage[HALO:-HALO, HALO:-HALO] = values[HALO:-HALO, HALO:-HALO]
    reference.restrict("u")
    reference.exchange_halos("u")
    if RANK == 0:
        for patch, other in zip(mesh.patches, reference.patches, strict=True):
            np.testing.assert_array_equal(
                np.asarray(patch.field("u").local_with_halos),
                np.asarray(other.field("u").local_with_halos),
            )
    else:
        assert not mesh.local_patches
