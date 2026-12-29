"""Refinement ratios that differ between the axes and between the levels."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from patchwork import AMRHierarchy
from patchwork.mesh import schedules
from patchwork.mesh.hierarchy import staggering
from patchwork.mesh.ratios import normalized_ratio

#: The base cells and the ratio of each case, 1D to 3D.
CASES = [
    ((16,), [2, 4]),
    ((16,), [4, 2]),
    ((16,), [3, 2]),
    ((16, 12), (2, 1)),
    ((16, 12), (1, 2)),
    ((16, 12), (4, 2)),
    ((16, 12), [2, 4]),
    ((16, 12), [2, (2, 1)]),
    ((16, 12), [(2, 1), (1, 2)]),
    ((16, 12), [(4, 1), 2]),
    ((16, 12), (3, 2)),
    ((8, 8, 8), (2, 1, 1)),
    ((8, 8, 8), [(1, 2, 4), (2, 1, 1)]),
    ((8, 8, 8), [2, (1, 1, 2)]),
]
IDS = [f"{len(shape)}d-{ratio}".replace(" ", "") for shape, ratio in CASES]
every_case = pytest.mark.parametrize(("shape", "ratio"), CASES, ids=IDS)


def levels_of(ratio, ndim: int) -> list[tuple[int, ...]]:
    """The ratios of levels 1 and 2 per axis, worked out here and not by the package."""
    pair = ratio if isinstance(ratio, list) else [ratio, ratio]
    return [one if isinstance(one, tuple) else (one,) * ndim for one in pair]


def tag_disc(mesh: AMRHierarchy, centre: float = 0.45) -> dict[int, np.ndarray]:
    """Cells of levels 0 and 1 near a point off the middle of the unit box."""
    tags = {}
    for level, radius in ((0, 0.24), (1, 0.12)):
        points = np.meshgrid(
            *(
                (np.arange(n) + 0.5) / n - centre - 0.03 * axis
                for axis, n in enumerate(mesh.level_shape(level))
            ),
            indexing="ij",
        )
        tags[level] = sum(x**2 for x in points) < radius**2
    return tags


def refined(shape, ratio, fields=(), centre=0.45, **options) -> AMRHierarchy:
    """A hierarchy of three levels around a point, with node, cell and other fields."""
    mesh = AMRHierarchy(shape, refinement_ratio=ratio, **options)
    for name, field in dict(fields).items():
        mesh.allocate_field(name, **field)
    return mesh.regrid(tag_disc(mesh, centre))


def positions(mesh, patch, centering: str, halo: int = 0) -> list[np.ndarray]:
    """The positions of the points of a patch (open mesh), its halo included."""
    nodal = staggering(centering, mesh.ndim)
    return np.meshgrid(
        *(
            (np.arange(lo - halo, hi + halo + on_nodes) + (0.0 if on_nodes else 0.5))
            / n
            for (lo, hi), n, on_nodes in zip(
                patch.box, mesh.level_shape(patch.level), nodal, strict=True
            )
        ),
        indexing="ij",
    )


def linear(points) -> np.ndarray:
    return 1.0 + sum((axis + 2.0) * x for axis, x in enumerate(points))


# The ratio itself ------------------------------------------------------------------------ #


@pytest.mark.parametrize(
    ("given", "ndim", "expected"),
    [
        (2, 2, 2),
        ((2, 2), 2, 2),
        ([2, 2], 2, 2),
        ((2,), 1, 2),
        ([(2, 2), 2], 2, 2),
        ((2, 1), 2, (2, 1)),
        ([(2, 1)], 2, (2, 1)),
        ([(2, 1), (2, 1)], 2, (2, 1)),
        ([2, 4], 2, ((2, 2), (4, 4))),
        ([2, 4], 1, ((2,), (4,))),
        ([2, (4, 1)], 2, ((2, 2), (4, 1))),
        ([2, 4, 4], 1, ((2,), (4,))),
        (((2, 1), (1, 2)), 2, ((2, 1), (1, 2))),
        (np.int64(3), 2, 3),
    ],
)
def test_equal_ratios_have_one_form(given, ndim, expected) -> None:
    found = normalized_ratio(given, ndim)
    assert found == expected and type(found) is type(expected)
    assert normalized_ratio(found, ndim) == found
    hash(found)


@pytest.mark.parametrize(
    ("given", "match"),
    [
        (1, "at least 2"),
        ((1, 1), "at least 2 along one"),
        ((0, 2), "at least 1"),
        ((2, 2, 2), "one integer per axis"),
        ((2,), "one integer per axis"),
        ([2, (1, 1)], "at least 2 along one"),
        ([], "at least one level"),
        (2.5, "integers"),
        ((2, 1.5), "integers"),
        (True, "integers"),
        ("2", "integers"),
        (np.array([2, 1]), "integers"),
        (math.nan, "integers"),
    ],
)
def test_a_wrong_ratio_is_refused(given, match) -> None:
    with pytest.raises(ValueError, match=match):
        AMRHierarchy((8, 8), refinement_ratio=given)


@every_case
def test_level_shapes_and_spacings(shape, ratio) -> None:
    mesh = AMRHierarchy(shape, refinement_ratio=ratio)
    first, second = levels_of(ratio, len(shape))
    assert mesh.level_ratio(1) == first and mesh.level_ratio(2) == second
    assert mesh.level_ratio(5) == second  # the last entry holds for all finer levels
    assert mesh.level_shape(1) == tuple(
        n * r for n, r in zip(shape, first, strict=True)
    )
    scale = tuple(a * b for a, b in zip(first, second, strict=True))
    assert mesh.level_scale(2) == scale and mesh.level_scale(2, 1) == second
    assert mesh.spacing(2) == pytest.approx(
        tuple(1.0 / (n * s) for n, s in zip(shape, scale, strict=True)), rel=1e-15
    )


def test_boxes_align_with_the_ratio_of_their_axis() -> None:
    mesh = AMRHierarchy((8, 8), refinement_ratio=(2, 1))
    assert mesh.add_patch(1, ((4, 12), (3, 6))).shape == (8, 3)
    with pytest.raises(ValueError):
        mesh.add_patch(1, ((13, 16), (0, 2)))


# Halos and restriction -------------------------------------------------------------------- #


@pytest.mark.parametrize("interpolation", ["bilinear", "quadratic"])
@pytest.mark.parametrize("centering", ["cell", "node", "x-face"])
@every_case
def test_halos_reproduce_a_linear_function(
    shape, ratio, centering, interpolation
) -> None:
    mesh = refined(shape, ratio, {"u": {"halo": 2, "centering": centering}})
    assert mesh.max_level == 2
    for patch in mesh.patches:
        patch.field("u").local_with_halos[...] = np.nan
        patch.field("u").local[...] = linear(positions(mesh, patch, centering))
    mesh.exchange_halos("u", interpolation=interpolation)
    for patch in mesh.patches[len(mesh.patches_at_level(0)) :]:
        found = np.asarray(patch.field("u").local_with_halos)
        points = positions(mesh, patch, centering, halo=2)
        inside = np.all([(x > -1e-12) & (x < 1 + 1e-12) for x in points], axis=0)
        assert np.isfinite(found[inside]).all()
        # half a base cell from the wall the coarse points on one side are missing
        deep = np.all(
            [
                (x > 1.0 / n) & (x < 1 - 1.0 / n)
                for x, n in zip(points, shape, strict=True)
            ],
            axis=0,
        )
        np.testing.assert_allclose(found[deep], linear(points)[deep], rtol=1e-13)


@pytest.mark.parametrize("centering", ["cell", "node", "y-face"])
@every_case
def test_restriction_is_the_mean_of_the_fine_cells(shape, ratio, centering) -> None:
    ndim = len(shape)
    if ndim == 1 and centering == "y-face":
        centering = "x-face"
    mesh = refined(shape, ratio, {"u": {"halo": 1, "centering": centering}})
    rng = np.random.default_rng(3)
    nodal = staggering(centering, ndim)
    before = {}
    for number, patch in enumerate(mesh.patches):
        patch.field("u").local[...] = rng.random(patch.field("u").local.shape)
        before[number] = np.array(patch.field("u").local)
    mesh.restrict("u")
    pairs = levels_of(ratio, ndim)
    checked = 0
    for number, coarse in reversed(list(enumerate(mesh.patches))):
        expected = before[number].copy()
        for fine in mesh.patches_at_level(coarse.level + 1):
            step = pairs[coarse.level]
            values = np.asarray(fine.field("u").local)  # restricted already
            under = [
                (lo // r, hi // r) for (lo, hi), r in zip(fine.box, step, strict=True)
            ]
            for index in itertools.product(
                *(
                    range(max(a, lo), min(b, hi) + on)
                    for (a, b), (lo, hi), on in zip(
                        under, coarse.box, nodal, strict=True
                    )
                )
            ):
                block = tuple(
                    slice(i * r - lo, i * r - lo + (1 if on else r))
                    for i, r, (lo, _), on in zip(
                        index, step, fine.box, nodal, strict=True
                    )
                )
                at = tuple(i - lo for i, (lo, _) in zip(index, coarse.box, strict=True))
                expected[at] = values[block].mean()
                checked += 1
        np.testing.assert_allclose(coarse.field("u").local, expected, rtol=1e-13)
    assert checked


@pytest.mark.parametrize("centering", ["cell", "node"])
@pytest.mark.parametrize("periodic", [False, True])
def test_a_strip_equals_the_same_mesh_in_one_dimension(centering, periodic) -> None:
    """Refined only across x and even along y, every value is the one of the 1D mesh."""
    line = AMRHierarchy((12,), periodic=(periodic,))
    plane = AMRHierarchy(
        (12, 5), refinement_ratio=(2, 1), periodic=(periodic, periodic)
    )
    rng = np.random.default_rng(0)
    for level, (lo, hi) in ((1, (0, 8)), (1, (12, 24)), (2, (28, 40))):
        line.add_patch(level, ((lo, hi),))
        plane.add_patch(level, ((lo, hi), (0, 5)))
    for mesh in (line, plane):
        mesh.allocate_field("u", halo=2, centering=centering)
    for one, two in zip(line.patches, plane.patches, strict=True):
        values = rng.random(one.field("u").local.shape)
        one.field("u").local[...] = values
        two.field("u").local[...] = values[:, None]
    for mesh in (line, plane):
        mesh.restrict("u")
        mesh.exchange_halos("u")
    for one, two in zip(line.patches, plane.patches, strict=True):
        column = np.asarray(two.field("u").local_with_halos)[:, 2:-2]
        np.testing.assert_allclose(
            column,
            np.broadcast_to(one.field("u").local_with_halos[:, None], column.shape),
            rtol=1e-15,
        )


def test_restriction_in_rz_keeps_the_volume_integral() -> None:
    mesh = AMRHierarchy(
        (8, 8), refinement_ratio=[(4, 1), (2, 2)], geometry="cylindrical"
    )
    mesh.allocate_field("u")
    mesh.add_patch(1, ((0, 16), (2, 6)))
    mesh.add_patch(2, ((4, 20), (6, 10)))
    rng = np.random.default_rng(1)
    for patch in mesh.patches:
        patch.field("u").local[...] = rng.random(patch.field("u").local.shape)
    before = mesh.integral("u")
    mesh.restrict("u")
    assert mesh.integral("u") == pytest.approx(before, rel=1e-14)
    (base,) = mesh.patches_at_level(0)
    volumes = mesh.cell_volumes(0, np.arange(8)[:, None], np.arange(8)[None])
    total = float(np.sum(volumes * np.asarray(base.field("u").local)))
    assert total == pytest.approx(before, rel=1e-14)


@pytest.mark.parametrize("centering", ["cell", "node", "x-face"])
@pytest.mark.parametrize("periodic", [False, True])
@every_case
def test_the_schedule_kernels_give_the_same_rows(
    shape, ratio, periodic, centering, monkeypatch
) -> None:
    mesh = refined(shape, ratio, periodic=(periodic,) * len(shape), centre=0.2)
    host = schedules._mesh_schedules.kernel.host_kernel.kernel
    found = {}
    names = ("cpp", "pyccel", "python") if len(shape) < 3 else ("cpp", "pyccel")
    for name in names:
        if host.available(name):
            monkeypatch.setattr(
                "patchwork.kernels.mesh_schedules.kernel",
                lambda *args, name=name: host.get(name)(*args),
            )
            mesh._geometries.clear()
            found[name] = schedules.geometry(
                mesh, centering, 2, halos=True, restriction=True
            )
    assert len(found) >= 2
    reference = found.popitem()[1]
    for rows in found.values():
        for key, values in reference.items():
            np.testing.assert_array_equal(rows[key], values, err_msg=key)


# Regrid ------------------------------------------------------------------------------------ #


@pytest.mark.parametrize(
    "options",
    [{}, {"max_patch_size": 8}, {"min_patch_size": 8}, {"method": "quadtree"}],
    ids=["plain", "max", "min", "quadtree"],
)
@every_case
def test_regrid_covers_the_tags_with_nested_patches(shape, ratio, options) -> None:
    if options.get("method") == "quadtree" and 3 in np.ravel(
        levels_of(ratio, len(shape))
    ):
        options = {**options, "block_size": 6}
    mesh = AMRHierarchy(shape, refinement_ratio=ratio)
    tags = tag_disc(mesh)
    new = mesh.regrid(tags, **options)
    assert new.max_level == 2
    pairs = levels_of(ratio, len(shape))
    covered = [np.ones(shape, dtype=bool)]
    for level in (1, 2):
        cells = np.zeros(new.level_shape(level), dtype=int)
        for patch in new.patches_at_level(level):
            cells[tuple(slice(lo, hi) for lo, hi in patch.box)] += 1
            sides = patch.shape
            if "max_patch_size" in options:
                assert max(sides) <= 8
            # a patch of level 2 stays shorter where level 1 leaves it no room
            if "min_patch_size" in options and level == 1:
                assert min(sides) >= 8
        assert cells.max() == 1
        covered.append(cells == 1)
        under = covered[level - 1]
        fine = tags[level - 1]
        for axis, r in enumerate(pairs[level - 1]):
            under, fine = under.repeat(r, axis), fine.repeat(r, axis)
        assert not (covered[level] & ~under).any()
        assert covered[level][fine].all()


@pytest.mark.parametrize("conservative", [False, True])
@every_case
def test_a_regrid_moves_a_field(shape, ratio, conservative) -> None:
    """A linear function away from the walls is exact, and a conservative one keeps its sum."""
    mesh = refined(shape, ratio, {"u": {"halo": 1, "conservative": conservative}})
    for patch in mesh.patches:
        patch.field("u").local[...] = linear(positions(mesh, patch, "cell"))
    mesh.restrict("u")
    before = mesh.integral("u")
    new = mesh.regrid(tag_disc(mesh, centre=0.55))
    assert new.max_level == 2
    for patch in new.patches:
        points = positions(new, patch, "cell")
        # next to a wall the coarse cells on one side are missing
        deep = np.all(
            [
                (x > 1.0 / n) & (x < 1 - 1.0 / n)
                for x, n in zip(points, shape, strict=True)
            ],
            axis=0,
        )
        np.testing.assert_allclose(
            np.asarray(patch.field("u").local)[deep], linear(points)[deep], rtol=1e-13
        )
    assert new.integral("u") == pytest.approx(before, rel=1e-13)


def test_the_curves_and_costs_take_the_ratio() -> None:
    from patchwork.mesh.regrid import box_costs, curve_ranks

    mesh = refined((16, 12), [(2, 1), (1, 2)])
    boxes = {1: [((0, 2), (0, 4)), ((30, 32), (8, 12))], 2: [((30, 32), (0, 2))]}
    ranks = curve_ranks(boxes, 3, curve="morton", ratio=mesh.refinement_ratio)
    # finest corners (0, 0), (30, 16) and (30, 0) in Morton order: 0, 2, 1
    assert ranks == {1: [0, 2], 2: [1]}
    # a box costs its cells and those of its leaf cells: 5 of the 6 are under no finer box
    cost = {1: np.full(mesh.level_shape(1), 10.0)}
    weights, _ = box_costs(mesh, {1: [((4, 6), (0, 3))], 2: [((4, 6), (2, 4))]}, cost)
    assert weights == {1: [46.0], 2: [4.0]}


# Markers ----------------------------------------------------------------------------------- #


def finest_patch(mesh, point) -> int:
    """The finest patch that holds a point, by a search over all patches."""
    found = -1
    for number, patch in enumerate(mesh.patches):
        cell = [
            math.floor(x * n)
            for x, n in zip(point, mesh.level_shape(patch.level), strict=True)
        ]
        if all(lo <= i < hi for i, (lo, hi) in zip(cell, patch.box, strict=True)):
            found = number
    return found


@every_case
def test_markers_are_located(shape, ratio) -> None:
    mesh = refined(shape, ratio)
    points = np.random.default_rng(5).random((len(shape), 400))
    found = mesh.locate(*points)
    expected = [finest_patch(mesh, point) for point in points.T]
    np.testing.assert_array_equal(found, expected)
    assert {mesh.patches[n].level for n in expected} == {0, 1, 2}
    lattice = mesh.level_shape(2)
    key = np.asarray(expected)
    for axis in range(3):
        n = lattice[axis] if axis < mesh.ndim else 1
        fine = np.floor(points[axis] * n).astype(int) if axis < mesh.ndim else 0
        key = key * n + fine
    np.testing.assert_array_equal(mesh.cell_key(*points), key)


def test_the_locate_kernels_agree() -> None:
    from patchwork.kernels.locate_points import kernel

    host = kernel.host_kernel.kernel
    for shape, ratio in CASES:
        mesh = refined(shape, ratio, periodic=(True,) * len(shape))
        points = np.zeros((3, 500))
        points[: len(shape)] = np.random.default_rng(2).uniform(
            -0.2, 1.2, (len(shape), 500)
        )
        results = []
        for name in ("cpp", "pyccel", "python", "numpy"):
            if not host.available(name):
                continue
            found = np.empty(500, dtype=np.int64)
            cell = np.empty((3, 500), dtype=np.int64)
            wrapped = np.empty((3, 500))
            host.get(name)(points, *mesh._locator(), found, cell, wrapped)
            results.append((found, cell, wrapped))
        assert len(results) >= 2
        for one in results[1:]:
            for a, b in zip(results[0], one, strict=True):
                np.testing.assert_allclose(a, b, atol=1e-14)


@pytest.mark.parametrize("splines", [1, 2])
@every_case
def test_markers_deposit_and_read_on_patches(shape, ratio, splines) -> None:
    ndim = len(shape)
    mesh = refined(shape, ratio, {"q": {"halo": 2, "centering": "node"}})
    rng = np.random.default_rng(7)
    points = rng.uniform(0.3, 0.7, (ndim, 300))
    charge = rng.random(300)
    mesh.deposit(*points, charge, "q", splines=splines)
    mesh.accumulate_halos("q")
    total, moment = 0.0, np.zeros(ndim)
    for patch in mesh.patches:
        values = np.asarray(patch.field("q").local)
        total += values.sum()
        for axis, x in enumerate(positions(mesh, patch, "node")):
            moment[axis] += (values * x).sum()
    assert total == pytest.approx(charge.sum(), rel=1e-13)
    if splines == 1:  # a wider spline is cut at a coarse-fine edge, for any ratio
        np.testing.assert_allclose(moment, points @ charge, rtol=1e-12)
    # so does the interpolation there: linear values with linear weights, else constant ones
    value = linear if splines == 1 else (lambda at: 0.0 * at[0] + 3.0)
    for patch in mesh.patches:
        patch.field("q").local[...] = value(positions(mesh, patch, "node"))
    mesh.exchange_halos("q")
    found = mesh.interpolate(*points, "q", splines=splines)
    np.testing.assert_allclose(found, value(points), rtol=1e-12)


# Output ------------------------------------------------------------------------------------- #


@every_case
def test_saved_and_loaded_with_its_ratio(shape, ratio, tmp_path) -> None:
    pytest.importorskip("h5py")
    mesh = refined(shape, ratio, {"u": {"halo": 1}})
    rng = np.random.default_rng(9)
    for patch in mesh.patches:
        patch.field("u").local[...] = rng.random(patch.shape)
    mesh.save(tmp_path / "mesh.h5")
    again = AMRHierarchy.load(tmp_path / "mesh.h5")
    first, second = levels_of(ratio, len(shape))
    assert again.level_ratio(1) == first and again.level_ratio(2) == second
    assert again.refinement_ratio == mesh.refinement_ratio
    assert type(again.refinement_ratio) is type(mesh.refinement_ratio)
    assert [p.box for p in again.patches] == [p.box for p in mesh.patches]
    for one, two in zip(mesh.patches, again.patches, strict=True):
        np.testing.assert_array_equal(one.field("u").local, two.field("u").local)


@every_case
def test_the_composite_picture_and_the_integrals(shape, ratio) -> None:
    pytest.importorskip("xarray")
    ndim = len(shape)
    mesh = refined(
        shape, ratio, {"u": {"halo": 0}, "v": {"halo": 1, "centering": "node"}}
    )
    finest = mesh.level_shape(2)
    expected = np.empty(finest)
    pairs = levels_of(ratio, ndim)
    scales = [
        tuple(a * b for a, b in zip(*pairs, strict=True)),
        pairs[1],
        (1,) * ndim,
    ]
    for number, patch in enumerate(mesh.patches):
        patch.field("u").local[...] = number
        patch.field("v").local[...] = linear(positions(mesh, patch, "node"))
        place = tuple(
            slice(lo * s, hi * s)
            for (lo, hi), s in zip(patch.box, scales[patch.level], strict=True)
        )
        expected[place] = number
    picture = mesh.to_xarray(level=2, composite=True, fields="u")
    np.testing.assert_array_equal(picture["u"].transpose(*"xyz"[:ndim]), expected)
    assert mesh.integral("u") == pytest.approx(expected.mean(), rel=1e-13)
    assert mesh.level_shape(2) == expected.shape


# What does not take them yet ----------------------------------------------------------------- #


def test_what_needs_one_ratio_refuses_others() -> None:
    from patchwork import CellOperator, CompositeCells, CompositeNodes, NodalPoisson
    from patchwork.solvers.poisson import solve_poisson

    mesh = refined((16, 12), (2, 1), {"u": {"halo": 1}, "v": {"centering": "node"}})
    for build in (
        CompositeCells,
        CompositeNodes,
        CellOperator,
        NodalPoisson,
        lambda h: h.integral("v"),
        lambda h: solve_poisson(h, "u"),
    ):
        with pytest.raises(NotImplementedError, match="one refinement ratio"):
            build(mesh)
