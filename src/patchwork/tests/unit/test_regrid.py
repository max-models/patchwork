"""Tagging, clustering and regridding.

Runs serially and under ``mpirun -n N python -m pytest`` (see ``test_mpi.py``):
the regridded patches are spread over the ranks there are.
"""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest
from maybempi import MPI

from patchwork import AMRHierarchy, cluster, function_tags, gradient_tags
from patchwork.mesh.regrid import _domain_cells, _shrink

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()


def covered_cells(shape, boxes):
    """How many boxes cover every cell."""
    count = np.zeros(shape, dtype=int)
    for (i0, i1), (j0, j1) in boxes:
        count[i0:i1, j0:j1] += 1
    return count


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("max_size", [None, 5])
def test_clusters_cover_the_tags_without_overlapping(seed, max_size) -> None:
    rng = np.random.default_rng(seed)
    tags = np.zeros((40, 30), dtype=bool)
    for _ in range(4):  # a few blobs, and scattered cells
        ci, cj, r = rng.integers(0, 40), rng.integers(0, 30), rng.integers(2, 7)
        i, j = np.ogrid[:40, :30]
        tags |= (i - ci) ** 2 + (j - cj) ** 2 < r**2
    tags |= rng.random(tags.shape) < 0.01
    allowed = np.ones(tags.shape, dtype=bool)
    allowed[:, 25:] = seed % 2 == 0  # sometimes a strip where no box may go

    boxes = cluster(tags, efficiency=0.6, max_size=max_size, allowed=allowed)

    count = covered_cells(tags.shape, boxes)
    assert count.max() == 1  # disjoint
    assert np.all(count[tags & allowed] == 1)  # every allowed tag is covered
    assert not np.any(count[~allowed])
    for (i0, i1), (j0, j1) in boxes:
        if max_size is not None:
            assert max(i1 - i0, j1 - j0) <= max_size
        else:
            assert tags[i0:i1, j0:j1].mean() >= 0.6


def test_clusters_separate_at_gaps_and_keep_a_filled_box_whole() -> None:
    tags = np.zeros((20, 20), dtype=bool)
    tags[2:6, 3:9] = True
    tags[12:18, 12:14] = True
    assert cluster(tags) == [((2, 6), (3, 9)), ((12, 18), (12, 14))]
    assert cluster(tags, max_size=3) == [
        ((2, 4), (3, 6)),
        ((2, 4), (6, 9)),
        ((4, 6), (3, 6)),
        ((4, 6), (6, 9)),
        ((12, 15), (12, 14)),
        ((15, 18), (12, 14)),
    ]
    assert cluster(np.zeros((4, 4), dtype=bool)) == []


def test_cluster_checks_its_arguments() -> None:
    tags = np.ones((4, 4), dtype=bool)
    with pytest.raises(ValueError, match="1D, 2D or 3D"):
        cluster(np.ones((2, 2, 2, 2), dtype=bool))
    with pytest.raises(ValueError, match="efficiency"):
        cluster(tags, efficiency=0.0)
    with pytest.raises(ValueError, match="max_size"):
        cluster(tags, max_size=0)
    with pytest.raises(ValueError, match="shape of tags"):
        cluster(tags, allowed=np.ones((3, 3), dtype=bool))


def assert_properly_nested(mesh: AMRHierarchy, nesting: int) -> None:
    """Every patch inside the level below, ``nesting`` cells from its inner edges."""
    ratio = mesh.refinement_ratio
    for level in range(1, mesh.max_level + 1):
        below = covered_cells(
            mesh.level_shape(level - 1),
            [p.box for p in mesh.patches_at_level(level - 1)],
        ).astype(bool)
        domain = _domain_cells(mesh, level - 1)
        allowed = _shrink(below | ~domain, nesting, mesh.periodic) & below
        for patch in mesh.patches_at_level(level):
            (i0, i1), (j0, j1) = patch.box
            assert all(v % ratio == 0 for v in (i0, i1, j0, j1))
            assert allowed[
                i0 // ratio : i1 // ratio, j0 // ratio : j1 // ratio
            ].all(), (
                level,
                patch.box,
            )


def linear(x, y):
    return 1.0 + 2.0 * x - 3.0 * y


def blob(x, y):
    return np.exp(-((x - 0.35) ** 2 + (y - 0.6) ** 2) / 0.004)


def fill(mesh, function):
    for patch in mesh.local_patches:
        x, y = patch.local_node_coordinates(mesh, "u")
        patch.field("u").local[...] = function(x, y)
        for name in ("c", "rho"):
            x, y = patch.local_cell_centers(mesh, name)
            patch.field(name).local[...] = function(x, y)


def largest_error(mesh, function, cells=("c", "rho")):
    error = 0.0
    for patch in mesh.local_patches:
        x, y = patch.local_node_coordinates(mesh, "u")
        error = max(error, float(np.abs(patch.field("u").local - function(x, y)).max()))
        for name in cells:
            x, y = patch.local_cell_centers(mesh, name)
            values = patch.field(name).local
            error = max(error, float(np.abs(values - function(x, y)).max()))
    return WORLD.allreduce(error, op=MPI.MAX)


def hierarchy(**options) -> AMRHierarchy:
    mesh = AMRHierarchy(base_shape=(32, 24), comm=WORLD, **options)
    mesh.allocate_field("u", centering="node", halo=1)
    mesh.allocate_field("c", halo=1)
    mesh.allocate_field("rho", halo=1, conservative=True)
    return mesh


@pytest.mark.parametrize("placement", ["all", "balanced"])
def test_regridding_follows_the_tags_and_moves_the_fields_exactly(placement) -> None:
    mesh = hierarchy(placement=placement)
    fill(mesh, linear)

    for centre in (0.3, 0.5, 0.7):  # a disc that moves, three levels around it
        tags = function_tags(
            mesh, lambda x, y, c=centre: np.hypot(x - c, y - 0.5) < 0.12, levels=3
        )
        mesh = mesh.regrid(tags, max_patch_size=16)

        assert mesh.max_level == 3
        assert_properly_nested(mesh, nesting=1)
        assert all(
            max(hi - lo for lo, hi in p.box) <= 16 for p in mesh.patches if p.level
        )
        for level, level_tags in tags.items():
            ratio = mesh.refinement_ratio
            fine = covered_cells(
                mesh.level_shape(level + 1),
                [p.box for p in mesh.patches_at_level(level + 1)],
            )
            n, m = level_tags.shape
            refined = fine.reshape(n, ratio, m, ratio).any(axis=(1, 3))
            assert refined[level_tags].all()
        # copied from old patches or interpolated from the new level below:
        # both exact for a linear function
        assert largest_error(mesh, linear) < 1e-12
    if placement == "balanced" and SIZE > 1:
        holders = {p.ranks for p in mesh.patches if p.level}
        assert all(len(ranks) == 1 for ranks in holders)
        assert len(holders) == SIZE


def test_values_of_old_patches_are_copied_not_interpolated() -> None:
    mesh = hierarchy()
    mesh.add_patch(level=1, box=((16, 40), (16, 32)))
    fill(mesh, blob)
    before = {p.box: mesh.gather(p, "u").copy() for p in mesh.patches_at_level(1)}

    # a level-1 patch that overlaps the old one in part
    tags = {0: np.zeros((32, 24), dtype=bool)}
    tags[0][12:22, 9:15] = True
    new = mesh.regrid(tags, buffer=0, efficiency=1.0)

    (old_box,) = before
    (patch,) = new.patches_at_level(1)
    assert patch.box == ((24, 44), (18, 30))
    values = new.gather(patch, "u")
    (i0, _), (j0, _) = patch.box
    (o0, o1), (p0, p1) = old_box
    # nodes 24..40 x 18..30 were the old patch's nodes
    rows, columns = o1 - i0 + 1, values.shape[1]
    np.testing.assert_array_equal(
        values[:rows, :],
        before[old_box][i0 - o0 :, j0 - p0 : j0 - p0 + columns],
    )
    # the nodes beyond it are the bilinear interpolation of the base nodes
    base = new.gather(new.patches[0], "u")
    i = np.arange(i0 + rows, patch.box[0][1] + 1) / 2
    j = np.arange(j0, patch.box[1][1] + 1) / 2
    li, lj = np.floor(i).astype(int), np.floor(j).astype(int)
    wi, wj = (i - li)[:, None], (j - lj)[None, :]
    li, lj = li[:, None], lj[None, :]
    expected = (
        (1 - wi) * (1 - wj) * base[li, lj]
        + wi * (1 - wj) * base[np.minimum(li + 1, 32), lj]
        + (1 - wi) * wj * base[li, np.minimum(lj + 1, 24)]
        + wi * wj * base[np.minimum(li + 1, 32), np.minimum(lj + 1, 24)]
    )
    np.testing.assert_allclose(values[rows:], expected, rtol=0, atol=1e-15)


def test_gradient_tags_find_a_step_on_every_rank() -> None:
    mesh = hierarchy(placement="balanced")
    mesh = mesh.regrid(
        function_tags(mesh, lambda x, y: (x > 0.25) & (x < 0.75), levels=1)
    )

    def step(x, y):
        return np.where(x + 0.0 * y < 0.52, 0.0, 1.0)

    fill(mesh, step)
    tags = gradient_tags(mesh, "c", 0.5)
    from patchwork.mesh.regrid import combine_tags

    combined = combine_tags(mesh, tags)
    # level-1 cells of 1/64: the jump is between cells 32 and 33, both tagged
    columns = np.flatnonzero(combined[1].any(axis=1))
    assert list(columns) == [32, 33]
    assert combined[1][32:34].all()  # level 1 spans the whole y range
    assert not combined[0].any() or set(np.flatnonzero(combined[0].any(axis=1))) <= {
        15,
        16,
        17,
    }
    nodal = combine_tags(mesh, gradient_tags(mesh, "u", 0.5))
    assert set(np.flatnonzero(nodal[1].any(axis=1))) == {33}


def test_an_l_shaped_domain_is_refined_up_to_its_inner_corner() -> None:
    mesh = AMRHierarchy(
        base_shape=(16, 16),
        base_boxes=[((0, 8), (0, 16)), ((8, 16), (8, 16))],
        comm=WORLD,
        placement="balanced",
    )
    mesh.allocate_field("u", centering="node")
    corner = function_tags(
        mesh, lambda x, y: np.hypot(x - 0.5, y - 0.5) < 0.15, levels=2
    )
    mesh = mesh.regrid(corner)

    assert mesh.max_level == 2
    assert_properly_nested(mesh, nesting=1)
    # patches reach the corner from both arms, never into the missing quadrant
    domain = _domain_cells(mesh, 2)
    for patch in mesh.patches_at_level(2):
        (i0, i1), (j0, j1) = patch.box
        assert domain[i0:i1, j0:j1].all()
    near = covered_cells((64, 64), [p.box for p in mesh.patches_at_level(2)])
    assert near[31, 31] and near[31, 32] and near[32, 32]


def test_a_periodic_axis_is_refined_across_its_seam() -> None:
    mesh = hierarchy(periodic=(False, True))
    fill(mesh, lambda x, y: 1.0 + 2.0 * x)
    tags = function_tags(mesh, lambda x, y: np.minimum(y, 1.0 - y) < 0.1, levels=1)
    mesh = mesh.regrid(tags)

    boxes = [p.box for p in mesh.patches_at_level(1)]
    assert any(j0 == 0 for _, (j0, _) in boxes)
    assert any(j1 == 48 for _, (_, j1) in boxes)
    # the patches reach the x walls: the conservative "rho" is flat in the
    # coarse cells there, not linear
    assert largest_error(mesh, lambda x, y: 1.0 + 2.0 * x + 0.0 * y, ("c",)) < 1e-12


def test_levels_without_tags_are_dropped_and_communicators_are_shared() -> None:
    mesh = hierarchy()
    mesh = mesh.regrid(function_tags(mesh, lambda x, y: x < 0.3, levels=2))
    assert mesh.max_level == 2

    coarser = mesh.regrid({0: np.zeros((32, 24), dtype=bool)})

    assert coarser.max_level == 0
    assert coarser._communicators is mesh._communicators
    assert coarser.field_names == mesh.field_names


def test_regrid_checks_its_tags() -> None:
    mesh = hierarchy()
    with pytest.raises(ValueError, match="shape"):
        mesh.regrid({0: np.zeros((4, 4), dtype=bool)})
    with pytest.raises(ValueError, match="per level"):
        mesh.regrid({-1: np.zeros((32, 24), dtype=bool)})
    with pytest.raises(ValueError, match="max_patch_size"):
        mesh.regrid({0: np.ones((32, 24), dtype=bool)}, max_patch_size=1)
    with pytest.raises(KeyError, match="no field"):
        gradient_tags(mesh, "v", 1.0)


@pytest.mark.parametrize("seed", [*range(8), 44])  # 44 needs the clipping to nest
def test_random_tags_on_three_levels_give_properly_nested_patches(seed) -> None:
    rng = np.random.default_rng(seed)
    mesh = AMRHierarchy(base_shape=(24, 24), comm=WORLD)
    tags = {}
    for level in range(3):
        n = 24 * 2**level
        level_tags = np.zeros((n, n), dtype=bool)
        for _ in range(3):
            ci, cj = rng.integers(0, n, 2)
            r = int(rng.integers(1, 4 * 2**level))
            i, j = np.ogrid[:n, :n]
            level_tags |= (i - ci) ** 2 + (j - cj) ** 2 < r * r
        tags[level] = level_tags

    new = mesh.regrid(tags, efficiency=float(rng.choice([0.3, 0.5, 0.8])))

    assert_properly_nested(new, nesting=1)


@pytest.mark.parametrize("periodic", [(False, False), (False, True)])
def test_a_conservative_field_keeps_its_integral_through_regrids(periodic) -> None:
    mesh = hierarchy(periodic=periodic, placement="balanced")

    previous = None
    for centre in (0.3, 0.45, 0.6, 0.6):  # the last regrid keeps the patches
        # each level evolved on its own, as in a simulation: the coarse cells
        # under a patch no longer hold the means of its cells
        # a narrow pulse on a wide one, curved at the patches' edges too
        fill(
            mesh,
            lambda x, y, c=centre: (
                blob(x - c + 0.35, y)
                + 0.5 * np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.05)
            ),
        )
        total = mesh.integral("rho")
        tags = function_tags(
            mesh, lambda x, y, c=centre: np.hypot(x - c, y - 0.6) < 0.15, levels=3
        )

        mesh = mesh.regrid(tags, max_patch_size=16)

        assert mesh.integral("rho") == pytest.approx(total, rel=1e-13, abs=0)
        if centre != previous:
            # the bilinear field "c" held the same values, but its new cells
            # do not keep the integral
            assert abs(mesh.integral("c") - total) > 1e-6
        previous = centre
    total = mesh.integral("rho")
    mesh = mesh.regrid({0: np.zeros((32, 24), dtype=bool)})  # every patch dropped
    assert mesh.integral("rho") == pytest.approx(total, rel=1e-13, abs=0)


def test_conservative_filling_makes_no_new_extremes() -> None:
    mesh = hierarchy()

    def step(x, y):
        return np.where(x + 0.5 * y < 0.6, 1.0, 3.0)

    fill(mesh, step)
    mesh = mesh.regrid(function_tags(mesh, lambda x, y: np.abs(x - 0.45) < 0.2, 2))

    for patch in mesh.local_patches:
        values = np.asarray(patch.field("rho").local)
        assert values.min() >= 1.0 - 1e-12
        assert values.max() <= 3.0 + 1e-12


def test_the_integral_of_cell_and_node_fields() -> None:
    mesh = AMRHierarchy(
        base_shape=(16, 16),
        base_boxes=[((0, 8), (0, 16)), ((8, 16), (8, 16))],  # an L of area 3/4
        comm=WORLD,
        placement="balanced",
    )
    mesh.add_patch(level=1, box=((4, 20), (16, 28)))  # over both base boxes
    mesh.add_patch(level=2, box=((12, 28), (36, 52)))
    mesh.allocate_field("u", centering="node")
    mesh.allocate_field("c")
    for patch in mesh.local_patches:
        x, y = patch.local_node_coordinates(mesh, "u")
        patch.field("u").local[...] = linear(x, y)
        patch.field("c").local[...] = 2.0

    assert mesh.integral("c") == pytest.approx(2.0 * 0.75, rel=1e-14)
    # the trapezoidal rule is exact for a linear field: 1 + 2x - 3y over the
    # unit square without the quadrant [0.5, 1] x [0, 0.5]
    square = 1.0 + 1.0 - 1.5
    quadrant = 0.25 * (1.0 + 2.0 * 0.75 - 3.0 * 0.25)
    assert mesh.integral("u") == pytest.approx(square - quadrant, rel=1e-13)

    # values under a finer patch do not count
    for patch in mesh.local_patches:
        if patch.level < 2:
            under = patch.field("c")
            (b0, _), (c0, _) = under.layout.index_bounds
            (i0, _), (j0, _) = patch.box
            i, j = np.meshgrid(
                i0 + b0 + np.arange(under.local.shape[0]),
                j0 + c0 + np.arange(under.local.shape[1]),
                indexing="ij",
            )
            finer = covered_cells(
                mesh.level_shape(patch.level + 1),
                [p.box for p in mesh.patches_at_level(patch.level + 1)],
            )
            n, m = finer.shape
            ratio = mesh.refinement_ratio
            refined = finer.reshape(n // ratio, ratio, m // ratio, ratio).any(
                axis=(1, 3)
            )
            np.asarray(under.local)[refined[i, j].astype(bool)] = 100.0
    assert mesh.integral("c") == pytest.approx(2.0 * 0.75, rel=1e-14)


def test_only_cell_centered_fields_can_be_conservative() -> None:
    mesh = AMRHierarchy(base_shape=(8, 8), comm=WORLD)
    with pytest.raises(ValueError, match="cell-centered"):
        mesh.allocate_field("u", centering="node", conservative=True)


# Smaller items: halos after a regrid, forbidden cells, patch sizes and placement ---------- #


def middle_tags(mesh):
    """Tags of level 0 over a rectangle in the middle of a 16 x 16 unit square."""
    return function_tags(
        mesh, lambda x, y: (x > 0.25) & (x < 0.6) & (y > 0.3) & (y < 0.7), levels=1
    )


def test_regrid_fills_the_halos_when_asked() -> None:
    mesh = AMRHierarchy(base_shape=(16, 16), comm=WORLD)
    mesh.allocate_field("u", halo=2)
    for patch in mesh.local_patches:
        x, y = patch.local_cell_centers(mesh)
        patch.field("u").local[...] = 1.0 + 2.0 * x
    tags = middle_tags(mesh)

    plain = mesh.regrid(tags)
    filled = mesh.regrid(tags, fill_halos=True)
    reference = mesh.regrid(tags)
    reference.exchange_halos("u")

    differ = 0
    for a, b, c in zip(
        plain.local_patches, filled.local_patches, reference.local_patches, strict=True
    ):
        assert np.array_equal(
            b.field("u").local_with_halos, c.field("u").local_with_halos
        )
        differ += int(
            not np.array_equal(
                a.field("u").local_with_halos, b.field("u").local_with_halos
            )
        )
    assert differ > 0
    assert plain.max_level == filled.max_level == 1


def test_forbidden_cells_are_never_covered_and_the_default_is_unchanged() -> None:
    mesh = AMRHierarchy(base_shape=(16, 16), comm=WORLD)
    tags = middle_tags(mesh)
    free = mesh.regrid(tags)
    assert [p.box for p in mesh.regrid(tags, forbid=None).patches] == [
        p.box for p in free.patches
    ]

    # no patch over the cells with x > 0.4: the level-1 cells i >= 13 of 32
    mask = np.zeros(mesh.level_shape(1), dtype=bool)
    mask[13:, :] = True
    by_mask = mesh.regrid(tags, forbid={1: mask})
    by_function = mesh.regrid(tags, forbid=lambda x, y: x > 0.4)

    assert max(p.box[0][1] for p in free.patches_at_level(1)) > 13
    for new in (by_mask, by_function):
        cover = np.zeros(new.level_shape(1), dtype=int)
        for patch in new.patches_at_level(1):
            (i0, i1), (j0, j1) = patch.box
            cover[i0:i1, j0:j1] += 1
        assert cover.max() == 1
        assert not cover[13:, :].any()
        assert cover[:13, :].any()  # the tags left of it are still refined
    assert [p.box for p in by_mask.patches] == [p.box for p in by_function.patches]


def test_forbidden_cells_keep_patches_off_a_periodic_seam() -> None:
    mesh = AMRHierarchy(base_shape=(16, 16), periodic=(False, True), comm=WORLD)
    tags = function_tags(mesh, lambda x, y: (x > 0.3) & (x < 0.6), levels=1)

    free = mesh.regrid(tags)
    away = mesh.regrid(tags, forbid=lambda x, y: (y < 0.1) | (y > 0.9))

    assert any(p.box[1][0] == 0 for p in free.patches_at_level(1))  # touches the seam
    ny = away.level_shape(1)[1]
    for patch in away.patches_at_level(1):
        assert patch.box[1][0] > 0 and patch.box[1][1] < ny


def test_forbid_checks_its_mask() -> None:
    mesh = AMRHierarchy(base_shape=(16, 16), comm=WORLD)
    with pytest.raises(ValueError, match="shape"):
        mesh.regrid(middle_tags(mesh), forbid={1: np.zeros((3, 3), dtype=bool)})


def test_a_box_shorter_than_the_minimum_is_widened_where_there_is_room() -> None:
    tags = np.zeros((20, 20), dtype=bool)
    tags[0, 0] = True  # in a corner
    tags[10, 10] = True
    tags[10, 12] = True  # close to the one before

    assert cluster(tags, efficiency=0.1) == [((0, 1), (0, 1)), ((10, 11), (10, 13))]
    boxes = cluster(tags, efficiency=0.1, min_size=3)

    count = covered_cells((20, 20), boxes)
    assert count.max() == 1  # still disjoint
    assert np.all(count[tags] == 1)
    for (i0, i1), (j0, j1) in boxes:
        assert i1 - i0 >= 3 and j1 - j0 >= 3
    assert ((0, 3), (0, 3)) in boxes  # grown away from the corner

    # no room: allowed leaves a strip two cells wide
    allowed = np.zeros((20, 20), dtype=bool)
    allowed[:, 9:11] = True
    boxes = cluster(tags & allowed, efficiency=0.1, allowed=allowed, min_size=3)
    # the box is as wide as the strip allows (2 cells on y) and widened on x
    assert boxes == [((8, 11), (9, 11))]
    with pytest.raises(ValueError, match="min_size"):
        cluster(tags, min_size=0)
    with pytest.raises(ValueError, match="exceeds max_size"):
        cluster(tags, min_size=5, max_size=4)


def test_regrid_has_no_patch_narrower_than_the_minimum() -> None:
    mesh = AMRHierarchy(base_shape=(16, 16), comm=WORLD)
    tags = {0: np.zeros((16, 16), dtype=bool)}
    tags[0][8, 8] = True  # one cell: a 2 x 2 patch of level 1 without a minimum

    small = mesh.regrid(tags, buffer=0)
    wide = mesh.regrid(tags, buffer=0, min_patch_size=8)

    assert small.patches_at_level(1)[0].shape == (2, 2)
    for patch in wide.patches_at_level(1):
        assert min(patch.shape) >= 8
        assert patch.box[0][0] % 2 == 0 and patch.box[1][0] % 2 == 0  # aligned
    with pytest.raises(ValueError, match="min_patch_size"):
        mesh.regrid(tags, min_patch_size=0)
    with pytest.raises(ValueError, match="max_patch_size"):
        mesh.regrid(tags, min_patch_size=8, max_patch_size=4)


def test_placement_can_be_a_function_of_the_patch() -> None:
    last = SIZE - 1

    def where(level, box):
        cells = (box[0][1] - box[0][0]) * (box[1][1] - box[1][0])
        return tuple(range(SIZE)) if cells > 100 else last

    mesh = AMRHierarchy(
        base_shape=(16, 16),
        placement=where,
        base_boxes=[((0, 8), (0, 8)), ((8, 16), (0, 16))],
        comm=WORLD,
    )
    small = mesh.add_patch(level=1, box=((0, 8), (0, 8)))  # 64 cells: the last rank
    large = mesh.add_patch(level=1, box=((16, 32), (0, 16)))  # 256 cells: every rank
    explicit = mesh.add_patch(level=1, box=((16, 24), (16, 24)), ranks=0)  # a rank wins

    assert [p.ranks for p in mesh.patches_at_level(0)] == [(last,), tuple(range(SIZE))]
    assert small.ranks == (last,)
    assert large.ranks == tuple(range(SIZE))
    assert explicit.ranks == (0,)
    with pytest.raises(ValueError, match="placement"):
        AMRHierarchy(base_shape=(16, 16), placement="everywhere")


def test_large_patches_are_split_over_several_ranks() -> None:
    mesh = AMRHierarchy(
        base_shape=(16, 16),
        placement="balanced",
        max_cells_per_rank=100,
        base_boxes=[((0, 16), (0, 16))],
        comm=WORLD,
    )
    big = mesh.patches_at_level(0)[
        0
    ]  # 256 cells: three ranks of 100, at most all of them
    assert len(big.ranks) == min(SIZE, 3)
    assert big.ranks == tuple(
        range(len(big.ranks))
    )  # the least loaded, and all are equal

    small = mesh.add_patch(
        level=1, box=((0, 8), (0, 8))
    )  # 64 cells: one rank, the lightest
    assert len(small.ranks) == 1
    if SIZE > 3:
        assert small.ranks == (3,)

    new = mesh.regrid(middle_tags(mesh))  # the policy goes on in the new hierarchy
    assert new.max_cells_per_rank == 100 and new.placement == "balanced"
    for patch in new.patches_at_level(1):
        cells = patch.shape[0] * patch.shape[1]
        assert len(patch.ranks) == min(SIZE, max(1, -(-cells // 100)))
    with pytest.raises(ValueError, match="max_cells_per_rank"):
        AMRHierarchy(base_shape=(16, 16), max_cells_per_rank=0)


def test_without_a_limit_a_balanced_patch_stays_on_one_rank() -> None:
    mesh = AMRHierarchy(base_shape=(16, 16), placement="balanced", comm=WORLD)

    assert len(mesh.patches_at_level(0)[0].ranks) == 1
    assert mesh.max_cells_per_rank is None


# The compiled fast paths against the general Python paths and their edge cases ---------- #


def _slow_gradient_tags(monkeypatch, mesh, name, threshold):
    import patchwork.mesh.regrid as regrid_module

    with monkeypatch.context() as context:
        context.setattr(regrid_module, "_gradient_tags_2d", lambda *a, **k: None)
        return gradient_tags(mesh, name, threshold)


def _slow_regrid(mesh, tags, **options):
    """A regrid with the fast construction, transfer and unchanged shortcut off."""
    from patchwork.mesh import hierarchy as hierarchy_module
    from patchwork.mesh import transfer as transfer_module

    plain = {
        int(level): np.asarray(values, dtype=bool).copy()
        for level, values in sorted(tags.items())
    }
    fast_rebuilt = hierarchy_module.AMRHierarchy._fast_rebuilt_2d
    unchanged = hierarchy_module.AMRHierarchy._unchanged_boxes
    transfer_cells = transfer_module.transfer_cells_2d
    hierarchy_module.AMRHierarchy._fast_rebuilt_2d = lambda *a, **k: None
    hierarchy_module.AMRHierarchy._unchanged_boxes = lambda *a, **k: False
    transfer_module.transfer_cells_2d = lambda *a, **k: False
    try:
        return mesh.regrid(plain, **options)
    finally:
        hierarchy_module.AMRHierarchy._fast_rebuilt_2d = fast_rebuilt
        hierarchy_module.AMRHierarchy._unchanged_boxes = unchanged
        transfer_module.transfer_cells_2d = transfer_cells


def _assert_same_patches_and_fields(fast, slow, names, rtol=1e-14, atol=1e-14):
    assert [(p.level, p.box, p.ranks) for p in fast.patches] == [
        (p.level, p.box, p.ranks) for p in slow.patches
    ]
    for a, b in zip(fast.patches, slow.patches, strict=True):
        if not a.is_local:
            continue
        for name in names:
            va = np.asarray(a.field(name).local)
            vb = np.asarray(b.field(name).local)
            assert va.shape == vb.shape
            np.testing.assert_allclose(va, vb, rtol=rtol, atol=atol)


def _assert_same_tag_arrays(one, other):
    assert set(one.keys()) == set(other.keys())
    for level in other:
        np.testing.assert_array_equal(np.asarray(one[level]), other[level])


def _packed_masks(mesh, factory, field="rho"):
    """Packed and plain tags of masks restricted to cells that patches cover."""
    from patchwork.mesh import regrid as regrid_module

    meta = regrid_module._prepare_tag_meta(mesh, field)
    assert meta is not None
    (
        _flat,
        boxes,
        levels,
        _hx,
        _hy,
        key,
        cached,
        patch_word_offsets,
        compact_total,
    ) = meta
    shapes, tag_offsets = cached[0], cached[1]
    nlevels = len(tag_offsets)
    masks = {}
    for level in range(nlevels):
        shape = tuple(int(n) for n in shapes[level])
        coverage = np.zeros(shape, dtype=bool)
        for patch in mesh.patches_at_level(level):
            coverage[
                patch.box[0][0] : patch.box[0][1], patch.box[1][0] : patch.box[1][1]
            ] = True
        masks[level] = np.asarray(factory(level, shape), dtype=bool) & coverage
    words = np.zeros(max(compact_total, 1), dtype=np.int64)
    for number, patch in enumerate(mesh.patches):
        level = patch.level
        (x0, x1), (y0, y1) = patch.box
        nx, ny = x1 - x0, y1 - y0
        if nx <= 0 or ny <= 0:
            continue
        cw = (ny + 63) // 64
        base = int(patch_word_offsets[number])
        rows, columns = np.nonzero(masks.get(level, np.zeros((0, 0)))[x0:x1, y0:y1])
        for i, j in zip(rows.tolist(), columns.tolist(), strict=True):
            bit = -(1 << 63) if j % 64 == 63 else 1 << (j % 64)
            words[base + i * cw + j // 64] = words[base + i * cw + j // 64] | np.int64(
                bit
            )
    top = 0
    for level, mask in masks.items():
        if mask.any():
            top = max(top, level + 1)
    present = np.array([top], dtype=np.int64)
    from patchwork.mesh.regrid import _PackedTags

    packed = _PackedTags(
        None,
        None,
        tag_offsets,
        shapes,
        key,
        present,
        top,
        words,
        patch_word_offsets,
        compact_total,
        boxes=boxes,
        levels=levels,
    )
    plain = {level: mask.copy() for level, mask in masks.items()}
    return packed, plain


def _fill_cell(mesh, name, function):
    for patch in mesh.local_patches:
        x, y = patch.local_cell_centers(mesh, name)
        patch.field(name).local[...] = function(x, y)


def _gaussian_mesh(shape=(32, 32), placement="balanced"):
    mesh = AMRHierarchy(base_shape=shape, comm=WORLD, placement=placement)
    mesh.allocate_field("rho")
    return mesh


def _deposit_gaussian(mesh, t):
    cx, cy = 0.25 + 0.5 * t, 0.3 + 0.4 * t

    def value(x, y):
        return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 0.002) / (np.pi * 0.002)

    _fill_cell(mesh, "rho", value)


def test_fast_gradient_tags_match_python_and_edited_views(monkeypatch) -> None:
    from patchwork.mesh import regrid as regrid_module

    mesh = AMRHierarchy(base_shape=(24, 24), comm=WORLD, placement="balanced")
    mesh.add_patch(level=1, box=((4, 28), (8, 32)))
    mesh.allocate_field("c", halo=1)

    def value(x, y):
        return np.where(x + y < 0.9, np.sin(8 * x) + 2 * y, 3.0 - y)

    _fill_cell(mesh, "c", value)
    # a NaN in the field is never a tag (whichever rank holds that cell)
    for patch in mesh.local_patches:
        values = patch.field("c").local
        if values.size:
            values.flat[0] = np.nan
            break

    for threshold in (0.05, 1.5, -1.0, float("nan")):
        fast = gradient_tags(mesh, "c", threshold)
        assert isinstance(fast, regrid_module._PackedTags)
        assert fast.words is not None
        slow = _slow_gradient_tags(monkeypatch, mesh, "c", threshold)
        _assert_same_tag_arrays(fast, slow)

    from patchwork.mesh.regrid import combine_tags

    # Mutating a returned tag array must be seen by combine_tags.
    edited = gradient_tags(mesh, "c", 0.05)
    edited[0][...] = False
    edited[0][0, 0] = True
    plain = {level: np.asarray(edited[level]).copy() for level in edited}
    combined = combine_tags(mesh, edited)
    _assert_same_tag_arrays(combined, combine_tags(mesh, plain))

    # Replacing a level in the mapping must also be honoured.
    replaced = gradient_tags(mesh, "c", 0.05)
    replaced[0] = np.zeros_like(replaced[0])
    plain_replaced = {level: np.asarray(replaced[level]).copy() for level in replaced}
    combined = combine_tags(mesh, replaced)
    _assert_same_tag_arrays(combined, combine_tags(mesh, plain_replaced))

    # Tags of a different hierarchy with the same shapes are read from their
    # own arrays, not from their compact words laid out for the other patches.
    other = AMRHierarchy(base_shape=(24, 24), comm=WORLD, placement="balanced")
    other.add_patch(level=1, box=((8, 32), (0, 24)))
    other.allocate_field("c", halo=1)
    from patchwork.mesh.regrid import new_boxes

    packed, plain = _packed_masks(
        mesh, lambda level, shape: np.ones(shape, dtype=bool), field="c"
    )
    other_combined = combine_tags(other, packed)
    _assert_same_tag_arrays(other_combined, plain)
    assert new_boxes(
        other,
        other_combined,
        efficiency=0.7,
        buffer=1,
        nesting=1,
        max_patch_size=8,
    ) == new_boxes(
        other,
        plain,
        efficiency=0.7,
        buffer=1,
        nesting=1,
        max_patch_size=8,
    )


@pytest.mark.parametrize(
    "options",
    [
        {"efficiency": 0.7, "buffer": 1, "nesting": 1, "max_patch_size": None},
        {"efficiency": 0.4, "buffer": 0, "nesting": 0, "max_patch_size": 8},
        {"efficiency": 0.9, "buffer": 2, "nesting": 2, "max_patch_size": 6},
        {"efficiency": 1.0, "buffer": 1, "nesting": 1, "max_patch_size": 4},
    ],
)
def test_fast_new_boxes_match_python_for_masks_and_options(options) -> None:
    from patchwork.mesh import regrid as regrid_module
    from patchwork.mesh.regrid import new_boxes

    mesh = AMRHierarchy(base_shape=(16, 16), comm=WORLD, placement="balanced")
    mesh.add_patch(level=1, box=((4, 20), (4, 20)))
    mesh.add_patch(level=2, box=((10, 26), (10, 26)))
    mesh.allocate_field("rho")

    def single(level, shape):
        mask = np.zeros(shape, dtype=bool)
        if level == 0:
            mask[3, 5] = True
        return mask

    def full(level, shape):
        return np.ones(shape, dtype=bool)

    def blobs(level, shape):
        mask = np.zeros(shape, dtype=bool)
        n, m = shape
        mask[n // 4 : n // 2, m // 4 : m // 2] = True
        mask[(2 * n) // 3 : min(n, (2 * n) // 3 + 3), 1 : max(2, m // 6)] = True
        return mask

    for factory in (
        lambda level, shape: np.zeros(shape, dtype=bool),
        single,
        full,
        blobs,
    ):
        packed, plain = _packed_masks(mesh, factory)
        assert (
            regrid_module._new_boxes_2d(
                mesh,
                packed,
                efficiency=options["efficiency"],
                buffer=options["buffer"],
                nesting=options["nesting"],
                max_patch_size=options["max_patch_size"],
                min_patch_size=1,
                forbid=None,
            )
            is not None
        )
        fast = new_boxes(mesh, packed, **options)
        slow = new_boxes(mesh, plain, **options)
        assert fast == slow

    with pytest.raises(ValueError, match="efficiency"):
        new_boxes(mesh, packed, efficiency=0.0, buffer=1, nesting=1, max_patch_size=8)
    with pytest.raises(ValueError, match="efficiency"):
        mesh.regrid(plain, efficiency=1.1)


@pytest.mark.parametrize("ratio", [3, 4, (2, 3), (2, 4), [2, 3], [(2, 3), (3, 2)]])
@pytest.mark.parametrize("max_patch_size", [None, 12, 6])
def test_fast_clustering_takes_ratios_per_axis_and_per_level(
    ratio, max_patch_size
) -> None:
    """The compiled clustering runs for any ratio and matches the general path."""
    from patchwork.mesh import regrid as regrid_module
    from patchwork.mesh.regrid import new_boxes

    r1 = AMRHierarchy((16, 12), refinement_ratio=ratio).level_ratio(1)
    r2 = AMRHierarchy((16, 12), refinement_ratio=ratio).level_ratio(2)
    mesh = AMRHierarchy(
        base_shape=(16, 12),
        refinement_ratio=ratio,
        comm=WORLD,
        placement="balanced",
    )
    mesh.add_patch(
        level=1,
        box=((2 * r1[0], 9 * r1[0]), (3 * r1[1], 7 * r1[1])),
    )
    mesh.add_patch(
        level=2,
        box=(
            (3 * r1[0] * r2[0], 6 * r1[0] * r2[0]),
            (4 * r1[1] * r2[1], 6 * r1[1] * r2[1]),
        ),
    )
    mesh.allocate_field("rho")

    def blobs(level, shape):
        mask = np.zeros(shape, dtype=bool)
        n, m = shape
        mask[n // 4 : n // 2, m // 4 : m // 2] = True
        mask[(2 * n) // 3 : min(n, (2 * n) // 3 + 3), 1 : max(2, m // 6)] = True
        return mask

    packed, plain = _packed_masks(mesh, blobs)
    assert (
        regrid_module._new_boxes_2d(
            mesh,
            packed,
            efficiency=0.7,
            buffer=1,
            nesting=1,
            max_patch_size=max_patch_size,
            min_patch_size=1,
            forbid=None,
        )
        is not None
    )
    fast = new_boxes(
        mesh,
        packed,
        efficiency=0.7,
        buffer=1,
        nesting=1,
        max_patch_size=max_patch_size,
    )
    slow = new_boxes(
        mesh,
        plain,
        efficiency=0.7,
        buffer=1,
        nesting=1,
        max_patch_size=max_patch_size,
    )
    assert fast == slow
    assert fast


def test_fast_regrid_matches_the_old_path_on_the_moving_charge(monkeypatch) -> None:
    from patchwork.mesh import regrid as regrid_module

    mesh = _gaussian_mesh()
    _deposit_gaussian(mesh, 0.0)
    while True:
        deeper = mesh.regrid(gradient_tags(mesh, "rho", 10.0), max_patch_size=32)
        _deposit_gaussian(deeper, 0.0)
        if deeper.max_level == mesh.max_level:
            break
        mesh = deeper

    for t in (0.2, 0.4):
        _deposit_gaussian(mesh, t)
        tags = gradient_tags(mesh, "rho", 10.0)
        assert isinstance(tags, regrid_module._PackedTags)
        fast = mesh.regrid(tags, max_patch_size=32)
        assert getattr(fast, "_deferred_patches", None) is not None
        slow_tags = _slow_gradient_tags(monkeypatch, mesh, "rho", 10.0)
        _assert_same_tag_arrays(tags, slow_tags)
        slow = _slow_regrid(mesh, slow_tags, max_patch_size=32)
        assert fast.max_level == slow.max_level
        assert len(fast.patches) == len(slow.patches)
        assert sum(int(np.prod(p.shape)) for p in fast.patches) == sum(
            int(np.prod(p.shape)) for p in slow.patches
        )
        _assert_same_patches_and_fields(fast, slow, ("rho",))
        mesh = fast
        _deposit_gaussian(mesh, t)


@pytest.mark.parametrize(
    ("centering", "conservative"),
    [
        ("cell", False),
        ("cell", True),
        ("node", False),
        ("x-face", False),
        ("y-edge", False),
    ],
)
def test_regrid_fields_by_centering_match_the_reference(
    monkeypatch, centering, conservative
) -> None:
    def build():
        mesh = AMRHierarchy(base_shape=(16, 16), comm=WORLD, placement="balanced")
        mesh.add_patch(level=1, box=((4, 20), (6, 22)))
        mesh.allocate_field("f", halo=1, centering=centering, conservative=conservative)
        for patch in mesh.local_patches:
            coordinates = patch.local_coordinates(mesh, "f")
            values = np.sin(2.0 * coordinates[0] + 0.3 * coordinates[1]) + 0.2 * (
                coordinates[0] ** 2
            )
            patch.field("f").local[...] = values + patch.level
        return mesh

    placeholder = build()
    tags = function_tags(
        placeholder,
        lambda x, y: (x - 0.55) ** 2 + (y - 0.45) ** 2 < 0.06,
        levels=3,
    )
    del placeholder
    fast_mesh = build()
    slow_mesh = build()
    fast = fast_mesh.regrid(tags, max_patch_size=12)
    if centering == "cell" and not conservative:
        assert getattr(fast, "_deferred_patches", None) is not None
    slow = _slow_regrid(slow_mesh, tags, max_patch_size=12)
    _assert_same_patches_and_fields(fast, slow, ("f",))
    if conservative:
        assert fast.integral("f") == pytest.approx(slow.integral("f"), rel=1e-13, abs=0)


@pytest.mark.parametrize("ratio", [3, (2, 3), [2, (3, 2)]])
def test_regrid_moves_cells_with_ratios_per_axis_and_per_level(ratio) -> None:
    """The compiled transfer takes any ratio, also an anisotropic level above one."""

    def build():
        mesh = AMRHierarchy(
            base_shape=(16, 16),
            comm=WORLD,
            placement="balanced",
            refinement_ratio=ratio,
        )
        r1 = mesh.level_ratio(1)
        mesh.add_patch(level=1, box=((3 * r1[0], 7 * r1[0]), (4 * r1[1], 8 * r1[1])))
        mesh.allocate_field("f", halo=1, centering="cell", conservative=False)
        for patch in mesh.local_patches:
            coordinates = patch.local_coordinates(mesh, "f")
            patch.field("f").local[...] = (
                np.sin(2.0 * coordinates[0] + 0.3 * coordinates[1])
                + 0.2 * coordinates[0] ** 2
                + patch.level
            )
        return mesh

    placeholder = build()
    tags = function_tags(
        placeholder,
        lambda x, y: (x - 0.55) ** 2 + (y - 0.45) ** 2 < 0.06,
        levels=3,
    )
    del placeholder
    fast_mesh = build()
    slow_mesh = build()
    fast = fast_mesh.regrid(tags, max_patch_size=12)
    assert getattr(fast, "_deferred_patches", None) is not None
    slow = _slow_regrid(slow_mesh, tags, max_patch_size=12)
    _assert_same_patches_and_fields(fast, slow, ("f",), rtol=1e-13, atol=1e-13)


def test_regrid_uses_the_numpy_transfer_kernel_without_a_compiler() -> None:
    """The transfer calls the kernel dispatcher, which falls back to the NumPy version."""
    if SIZE != 1:
        pytest.skip("the compiled 2D transfer runs on one rank")
    from patchwork.kernels.transfer_cells_2d import kernel
    from patchwork.mesh import transfer as transfer_module

    def build():
        mesh = AMRHierarchy(base_shape=(16, 16), comm=WORLD, placement="balanced")
        mesh.add_patch(level=1, box=((4, 20), (6, 22)))
        mesh.allocate_field("f", halo=1, centering="cell", conservative=False)
        for patch in mesh.local_patches:
            coordinates = patch.local_coordinates(mesh, "f")
            patch.field("f").local[...] = (
                np.sin(2.0 * coordinates[0] + 0.3 * coordinates[1]) + patch.level
            )
        return mesh

    old = build()
    tags = function_tags(
        old,
        lambda x, y: (x - 0.55) ** 2 + (y - 0.45) ** 2 < 0.06,
        levels=3,
    )
    expected = old.regrid(tags, max_patch_size=12)
    new = old.regrid(tags, max_patch_size=12)
    for patch in new.local_patches:
        patch.field("f").local[...] = np.nan
    transfer_module._TRANSFER_KERNEL = None
    with xp.kernels.use_host_kernel_implementation("numpy"):
        assert transfer_module.transfer_cells_2d(old, new, ["f"])
        assert kernel.selected() == "numpy"
    assert transfer_module._TRANSFER_KERNEL is kernel
    _assert_same_patches_and_fields(expected, new, ("f",))


def test_quadtree_boxes_match_with_packed_tags_and_repeated_regrid() -> None:
    from patchwork.mesh.regrid import combine_tags, quadtree_boxes

    mesh = _gaussian_mesh((24, 24))
    _deposit_gaussian(mesh, 0.25)
    tags = gradient_tags(mesh, "rho", 2.0)
    combined = combine_tags(mesh, tags)
    plain = {level: np.asarray(combined[level]).copy() for level in combined}
    for options in (
        {"block_size": 8, "buffer": 1, "nesting": 1},
        {"block_size": 4, "buffer": 2, "nesting": 2},
    ):
        assert quadtree_boxes(mesh, combined, **options) == quadtree_boxes(
            mesh, plain, **options
        )
    first = mesh.regrid(tags, method="quadtree", block_size=8)
    second = first.regrid(tags, method="quadtree", block_size=8)
    assert second is first
    assert [p.box for p in second.patches] == [p.box for p in first.patches]


def test_repeated_regrid_with_no_change_reuses_fields_and_add_patch_works() -> None:
    mesh = AMRHierarchy(base_shape=(24, 24), comm=WORLD, placement="balanced")
    mesh.allocate_field("rho")
    _deposit_gaussian(mesh, 0.3)
    tags = gradient_tags(mesh, "rho", 10.0)
    first = mesh.regrid(tags, max_patch_size=16)
    assert first is not mesh
    patches = first.patches  # materializes
    assert patches
    flat_before = first._flats["rho"]
    values = {
        p.box: np.asarray(p.field("rho").local).copy() for p in first.local_patches
    }

    again = first.regrid(tags, max_patch_size=16)
    assert again is first
    assert first._flats["rho"] is flat_before
    for patch in first.local_patches:
        np.testing.assert_array_equal(
            np.asarray(patch.field("rho").local), values[patch.box]
        )

    # Changed field values with the same patches are preserved, not replaced.
    for patch in first.local_patches:
        patch.field("rho").local[...] += 1.0
    updated = {
        p.box: np.asarray(p.field("rho").local).copy() for p in first.local_patches
    }
    same = first.regrid(tags, max_patch_size=16)
    assert same is first
    for patch in first.local_patches:
        np.testing.assert_array_equal(
            np.asarray(patch.field("rho").local), updated[patch.box]
        )

    # a raw packed-tag regrid that finds the same boxes also takes the cheap path
    raw_base = AMRHierarchy(base_shape=(16, 16), comm=WORLD, placement="balanced")
    raw_base.allocate_field("rho")

    def base_only(level, shape):
        return np.ones(shape, dtype=bool) if level == 0 else np.zeros(shape, dtype=bool)

    packed, _ = _packed_masks(raw_base, base_only)
    raw_first = raw_base.regrid(packed, max_patch_size=16, placement="balanced")
    raw_patches = raw_first.patches  # materializes
    assert raw_patches
    packed, _ = _packed_masks(raw_first, base_only)
    assert (
        raw_first.regrid(packed, max_patch_size=16, placement="balanced") is raw_first
    )

    # add_patch after a fast regrid invalidates the fast metadata; a regrid
    # then moves the old and the added patch's fields.
    mesh = AMRHierarchy(base_shape=(16, 16), comm=WORLD, placement="balanced")
    mesh.allocate_field("rho")
    for patch in mesh.local_patches:
        x, y = patch.local_cell_centers(mesh, "rho")
        patch.field("rho").local[...] = 1.0 + 2.0 * x - 3.0 * y
    tags = function_tags(mesh, lambda x, y: (x < 0.25) & (y < 0.25), levels=1)
    refined = mesh.regrid(tags, max_patch_size=8)
    added = refined.add_patch(level=1, box=((24, 32), (24, 32)))
    if added.is_local:
        assert np.all(added.field("rho").local == 0.0)
    for patch in refined.local_patches:
        x, y = patch.local_cell_centers(refined, "rho")
        patch.field("rho").local[...] = 1.0 + 2.0 * x - 3.0 * y
    new_tags = function_tags(
        refined,
        lambda x, y: (x > 0.35) & (x < 0.7) & (y > 0.35) & (y < 0.7),
        levels=2,
    )
    fast = refined.regrid(new_tags, max_patch_size=8)
    slow = _slow_regrid(refined, new_tags, max_patch_size=8)
    _assert_same_patches_and_fields(fast, slow, ("rho",))


def test_regrid_edges_and_option_boundaries(tmp_path) -> None:
    mesh = AMRHierarchy(base_shape=(16, 16), comm=WORLD, placement="balanced")
    mesh.allocate_field("rho")

    # empty tags drop every refined level
    empty = mesh.regrid({0: np.zeros((16, 16), dtype=bool)}, buffer=0)
    assert empty.max_level == 0

    # tags filling the domain cover it without overlap
    full_tags = {0: np.ones((16, 16), dtype=bool)}
    full = mesh.regrid(full_tags, buffer=0, max_patch_size=4)
    cover = covered_cells(
        full.level_shape(1), [p.box for p in full.patches_at_level(1)]
    )
    assert cover.max() == 1
    assert (cover == 1).all()

    # a single tagged cell makes one small patch and moves the field exactly
    single_tags = np.zeros((16, 16), dtype=bool)
    single_tags[8, 8] = True
    for patch in mesh.local_patches:
        x, y = patch.local_cell_centers(mesh, "rho")
        patch.field("rho").local[...] = 1.0 + 2.0 * x - 3.0 * y
    single = mesh.regrid({0: single_tags}, buffer=0)
    assert [p.box for p in single.patches_at_level(1)] == [((16, 18), (16, 18))]
    for patch in single.local_patches:
        x, y = patch.local_cell_centers(single, "rho")
        np.testing.assert_allclose(
            patch.field("rho").local, 1.0 + 2.0 * x - 3.0 * y, atol=1e-14
        )

    # a forbidding mask that excludes everything drops all refinement
    forbid = {1: np.ones(mesh.level_shape(1), dtype=bool)}
    blocked = mesh.regrid(middle_tags(mesh), forbid=forbid)
    assert blocked.max_level == 0

    with pytest.raises(ValueError, match="efficiency"):
        mesh.regrid(full_tags, efficiency=0.0)
    with pytest.raises(ValueError, match="efficiency"):
        mesh.regrid(full_tags, efficiency=1.01)
    with pytest.raises(ValueError, match="buffer"):
        mesh.regrid(full_tags, buffer=-1)
    with pytest.raises(ValueError, match="nesting"):
        mesh.regrid(full_tags, nesting=-1)
    with pytest.raises(ValueError, match="max_patch_size"):
        mesh.regrid(full_tags, max_patch_size=1)

    # nesting > 1 and min_patch_size on a small tag still give nested boxes
    tags = middle_tags(mesh)
    nested = mesh.regrid(tags, nesting=2, min_patch_size=4, max_patch_size=12)
    assert_properly_nested(nested, nesting=2)
    for patch in nested.patches_at_level(1):
        assert min(patch.shape) >= 4


def test_fallback_without_compiled_kernels_matches(monkeypatch) -> None:
    import patchwork.mesh.hierarchy as hierarchy_module
    import patchwork.mesh.regrid as regrid_module

    def make():
        mesh = AMRHierarchy(base_shape=(24, 24), comm=WORLD, placement="balanced")
        mesh.allocate_field("rho")
        _deposit_gaussian(mesh, 0.4)
        return mesh

    normal_mesh = make()
    normal_tags = gradient_tags(normal_mesh, "rho", 2.0)
    assert isinstance(normal_tags, regrid_module._PackedTags)
    normal = normal_mesh.regrid(normal_tags, max_patch_size=16)
    assert getattr(normal, "_deferred_patches", None) is not None

    def unavailable(*args, **kwargs):
        raise RuntimeError("no compiled kernel")

    with monkeypatch.context() as context:
        context.setattr(regrid_module, "_GRADIENT_KERNEL", unavailable)
        context.setattr(regrid_module, "_BOXES_KERNEL", unavailable)
        context.setattr(regrid_module, "_PACK_KERNEL", unavailable)
        context.setattr(hierarchy_module, "_FAST_TRANSFER_KERNEL", unavailable)
        fallback_mesh = make()
        tags = gradient_tags(fallback_mesh, "rho", 2.0)
        fallback = fallback_mesh.regrid(tags, max_patch_size=16)
    _assert_same_patches_and_fields(fallback, normal, ("rho",))

    # The compiled box builder can succeed while the placement/metadata kernel
    # is missing: that also falls back to the general rebuild.
    with monkeypatch.context() as context:
        context.setattr(regrid_module, "_META_KERNEL", unavailable)
        meta_mesh = make()
        tags = gradient_tags(meta_mesh, "rho", 2.0)
        fallback = meta_mesh.regrid(tags, max_patch_size=16)
    _assert_same_patches_and_fields(fallback, normal, ("rho",))


def test_integer_and_view_edits_are_transferred_exactly() -> None:
    mesh = AMRHierarchy(
        base_shape=(16, 16),
        comm=WORLD,
        base_boxes=[((0, 8), (0, 16)), ((8, 16), (0, 16))],
        placement="balanced",
    )
    mesh.allocate_field("n", dtype=np.int64, split=None)
    mesh.allocate_field("rho")
    large = 2**60 + 1
    for patch in mesh.local_patches:
        patch.field("n").local[...] = large
        view = patch.field("rho").local
        x, y = patch.local_cell_centers(mesh, "rho")
        view[...] = 1.0 + 2.0 * x - 3.0 * y
    tags = np.zeros((16, 16), dtype=bool)
    tags[4:10, 4:10] = True
    new = mesh.regrid({0: tags}, max_patch_size=8)
    for patch in new.local_patches:
        values = np.asarray(patch.field("n").local)
        if patch.level == 0:
            assert np.all(values == large)
        x, y = patch.local_cell_centers(new, "rho")
        np.testing.assert_allclose(
            patch.field("rho").local, 1.0 + 2.0 * x - 3.0 * y, atol=1e-13
        )
    # editing through the returned array changes the hierarchy's field
    for patch in new.local_patches:
        patch.field("rho").local[...] = 7.0
    for patch in new.local_patches:
        assert np.all(patch.field("rho").local == 7.0)


def test_split_patch_after_tag_cache_falls_back_under_mpi(monkeypatch) -> None:
    """Adding a split patch clears the single-rank tag cache (MPI 2+)."""
    from patchwork.mesh import regrid as regrid_module
    from patchwork.mesh.regrid import combine_tags

    mesh = AMRHierarchy(base_shape=(16, 16), comm=WORLD, placement="balanced")
    mesh.allocate_field("rho")
    # Prime the single-rank cache before adding a patch shared by all ranks.
    gradient_tags(mesh, "rho", 0.5)
    mesh.add_patch(level=1, box=((8, 24), (0, 32)), ranks=tuple(range(SIZE)))
    for patch in mesh.local_patches:
        x, y = patch.local_cell_centers(mesh, "rho")
        patch.field("rho").local[...] = (
            (x > 0.5).astype(float) if patch.level == 1 else 0.0
        )
    fast = gradient_tags(mesh, "rho", 0.5)
    slow = _slow_gradient_tags(monkeypatch, mesh, "rho", 0.5)
    if SIZE > 1:
        assert not mesh._fast_single_patches
        assert not isinstance(fast, regrid_module._PackedTags)
    _assert_same_tag_arrays(combine_tags(mesh, fast), combine_tags(mesh, slow))


def test_regrid_stores_and_reuses_the_requested_placement() -> None:
    from patchwork.mesh.regrid import _PackedTags

    mesh = AMRHierarchy(base_shape=(16, 16), comm=WORLD, placement="morton")
    mesh.allocate_field("rho")
    for patch in mesh.local_patches:
        x, y = patch.local_cell_centers(mesh, "rho")
        patch.field("rho").local[...] = 1.0 + 2.0 * x - 3.0 * y
    # Identical (empty) boxes must still rebuild when the placement changes.
    empty = mesh.regrid(gradient_tags(mesh, "rho", 1e6), placement="balanced")
    assert empty is not mesh
    assert mesh.placement == "morton"
    assert empty.placement == "balanced"
    assert getattr(empty, "_deferred_patches", None) is not None

    tags = gradient_tags(mesh, "rho", 0.01)
    assert isinstance(tags, _PackedTags)
    fast = mesh.regrid(tags, placement="balanced")
    assert fast.placement == "balanced"
    assert getattr(fast, "_deferred_patches", None) is not None
    slow = _slow_regrid(mesh, tags, placement="balanced")
    _assert_same_patches_and_fields(fast, slow, ("rho",))

    # The next default regrid follows the stored balanced placement.

    def function(x, y):
        return (x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.04

    next_tags = function_tags(fast, function, levels=2)
    next_fast = fast.regrid(next_tags, max_patch_size=8)
    next_slow = _slow_regrid(slow, next_tags, max_patch_size=8)
    _assert_same_patches_and_fields(next_fast, next_slow, ("rho",))


def test_compiled_regrid_timed_path_has_no_python_patch_loop(monkeypatch) -> None:
    """Count the compiled calls and forbid Python per-patch field access."""
    import patchwork.mesh.hierarchy as hierarchy_module
    import patchwork.mesh.regrid as regrid_module

    mesh = _gaussian_mesh((24, 24))
    _deposit_gaussian(mesh, 0.0)
    mesh = mesh.regrid(gradient_tags(mesh, "rho", 10.0), max_patch_size=16)
    _deposit_gaussian(mesh, 0.2)
    prepared_patches = mesh.patches  # materialize and prepare the fast metadata
    assert prepared_patches
    gradient_tags(mesh, "rho", 10.0)  # load the tag kernel
    _deposit_gaussian(mesh, 0.25)

    counts: dict[str, int] = {}

    def counted(name, original):
        def wrapper(*args, **kwargs):
            counts[name] = counts.get(name, 0) + 1
            return original(*args, **kwargs)

        return wrapper

    def forbidden(*args, **kwargs):
        raise AssertionError("Python per-patch access in the timed regrid path")

    with monkeypatch.context() as context:
        for module, attribute, name in (
            (regrid_module, "_GRADIENT_KERNEL", "gradient"),
            (regrid_module, "_BOXES_KERNEL", "boxes"),
            (hierarchy_module, "_REBUILD_META", "meta"),
            (hierarchy_module, "_FAST_TRANSFER_KERNEL", "transfer"),
        ):
            original = getattr(module, attribute)
            assert original is not None
            context.setattr(module, attribute, counted(name, original))
        context.setattr(hierarchy_module.Patch, "field", forbidden)
        tags = gradient_tags(mesh, "rho", 10.0)
        new = mesh.regrid(tags, max_patch_size=16)

    assert isinstance(tags, regrid_module._PackedTags)
    assert getattr(new, "_deferred_patches", None) is not None
    assert new._deferred_patches[0] == "arrays"
    assert set(counts) == {"gradient", "boxes", "meta", "transfer"}
    assert all(count >= 1 for count in counts.values())


def test_repeated_regrids_do_not_retain_old_hierarchies() -> None:
    import gc
    import weakref

    mesh = _gaussian_mesh((24, 24))
    _deposit_gaussian(mesh, 0.0)
    for step in range(3):
        _deposit_gaussian(mesh, 0.2 + 0.2 * step)
        tags = gradient_tags(mesh, "rho", 2.0)
        old = mesh
        mesh = old.regrid(tags, max_patch_size=16)
        _deposit_gaussian(mesh, 0.2 + 0.2 * step)
        ref = weakref.ref(old)
        del old, tags
        gc.collect()
        assert ref() is None
