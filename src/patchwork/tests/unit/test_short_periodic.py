"""Halos wider than a periodic axis, against the same mesh repeated along that axis.

A box of few cells along a periodic axis is the same as that box repeated many times
along it. The repeated one has every image a halo needs within one period, so its halos
are the reference, computed on each rank alone; the short box runs on all of them (see
``test_mpi.py``).
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from maybempi import MPI

from patchwork import AMRHierarchy
from patchwork.mesh.hierarchy import staggering

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
SENTINEL = 1.0e9
WALL = 16  # cells of the first axis in 2D and 3D, which has walls


def repeats(cells: int, halo: int) -> int:
    """An odd number of copies whose middle one is farther than any stencil from the ends."""
    return 2 * -(-(halo + 3) // cells) + 1


def build(short, fine, copies, comm, ratio=2) -> AMRHierarchy:
    """A mesh with a base patch and the level-1 boxes ``fine``, in every one of the ``copies``.

    ``fine`` is in half base cells.
    """
    ndim = len(short)
    shifts = list(itertools.product(*(range(c) for c in copies)))
    walls = short[0] == WALL

    def moved(box, shift, scale):
        return tuple(
            (lo + s * n * scale, hi + s * n * scale)
            for (lo, hi), s, n in zip(box, shift, short, strict=True)
        )

    mesh = AMRHierarchy(
        base_shape=tuple(n * c for n, c in zip(short, copies, strict=True)),
        base_boxes=[moved([(0, n) for n in short], s, 1) for s in shifts],
        periodic=tuple(axis > 0 or not walls for axis in range(ndim)),
        refinement_ratio=ratio,
        comm=comm,
    )
    for number, half in enumerate(fine):
        box = [(lo * ratio // 2, hi * ratio // 2) for lo, hi in half]
        for shift in shifts:
            ranks = None if number == 0 else (comm.Get_size() - 1,)
            mesh.add_patch(level=1, box=moved(box, shift, ratio), ranks=ranks)
    return mesh


def fill(mesh, name, values, nodal, halo) -> None:
    """The patches' own points from ``values`` (periodic, per level); the halos a sentinel."""
    for patch in mesh.local_patches:
        array = patch.field(name)
        array.local_with_halos[...] = SENTINEL
        table = values[patch.level]
        at = [
            (lo + np.arange(b0, b1)) % n
            for (lo, _), (b0, b1), n in zip(
                patch.box, array.layout.index_bounds, table.shape, strict=True
            )
        ]
        own = tuple(slice(halo, halo + len(index)) for index in at)
        array.local_with_halos[own] = table[np.ix_(*at)]


# the short boxes and their level-1 patches: over the whole short axis, and half of it
CASES = [
    *(((n,), [((0, 2 * n),)]) for n in (1, 2, 3)),
    *(((n,), [((0, 2),)]) for n in (2, 3)),
    *(((WALL, n), [((4, 20), (0, 2 * n))]) for n in (1, 2, 3)),
    ((WALL, 2), [((0, 12), (0, 2)), ((12, 16), (2, 4))]),
    ((WALL, 3), [((4, 20), (2, 6))]),
    ((WALL, 1, 2), [((4, 20), (0, 2), (0, 2)), ((20, 24), (0, 2), (0, 4))]),
]


def centerings(ndim: int) -> list[str]:
    return ["cell", "node"] + (["x-face", "y-face"] if ndim > 1 else [])


@pytest.mark.parametrize("interpolation", ["bilinear", "quadratic"])
@pytest.mark.parametrize("halo", [1, 2, 3])
@pytest.mark.parametrize("ratio", [2, 4])
@pytest.mark.parametrize(
    ("short", "fine", "centering"),
    [
        (short, fine, centering)
        for short, fine in CASES
        for centering in centerings(len(short))
    ],
)
def test_the_halos_are_those_of_the_repeated_box(
    short, fine, centering, ratio, halo, interpolation
) -> None:
    nodal = staggering(centering, len(short))
    walls = short[0] == WALL
    copies = tuple(
        1 if walls and axis == 0 else repeats(n, halo) for axis, n in enumerate(short)
    )
    rng = np.random.default_rng(3)
    # a node on the seam is one point; the walls have a node more than cells
    values = [
        rng.normal(
            size=[
                n * ratio**level + (walls and axis == 0 and nodal[0])
                for axis, n in enumerate(short)
            ]
        )
        for level in (0, 1)
    ]
    mesh = build(short, fine, (1,) * len(short), WORLD, ratio)
    repeated = build(short, fine, copies, MPI.COMM_SELF, ratio)
    # a block of a split field cannot be smaller than its halo: replicate it in 1D
    split = 0 if walls else None
    for each in (mesh, repeated):
        each.allocate_field("u", halo=halo, centering=centering, split=split)
        fill(each, "u", values, nodal, halo)
        each.exchange_halos("u", interpolation=interpolation)

    middle = [c // 2 for c in copies]
    reference = {(patch.level, patch.box): patch for patch in repeated.patches}
    checked = 0
    for patch in mesh.local_patches:
        scale = ratio**patch.level
        box = tuple(
            (lo + m * n * scale, hi + m * n * scale)
            for (lo, hi), m, n in zip(patch.box, middle, short, strict=True)
        )
        expected = np.asarray(reference[patch.level, box].field("u").local_with_halos)
        array = patch.field("u")
        block = tuple(slice(b0, b1 + 2 * halo) for b0, b1 in array.layout.index_bounds)
        found = np.asarray(array.local_with_halos)
        np.testing.assert_allclose(found, expected[block], rtol=1e-12)
        # only the points beyond the walls are left alone
        left = found == SENTINEL
        assert not np.moveaxis(left, 0, -1)[..., halo:-halo].any()
        if not walls:
            assert not left.any()
        checked += found.size
    assert checked or SIZE > 1


@pytest.mark.parametrize("centering", ["cell", "node"])
def test_a_halo_wider_than_the_stencil_of_the_level_above(centering) -> None:
    """Eight points around one cell: the halo, not the interpolation, sets the images."""
    test_the_halos_are_those_of_the_repeated_box(
        (1,), [((0, 2),)], centering, 2, 8, "bilinear"
    )


def test_one_layer_of_cells_wraps_more_than_once() -> None:
    """The example of the bug: four cells by one, all equal, with a halo of two."""
    mesh = AMRHierarchy((4, 1), periodic=(True, True), comm=MPI.COMM_SELF)
    mesh.allocate_field("a", halo=2)
    field = mesh.patches[0].field("a")
    field.local[...] = np.arange(1.0, 5.0)[:, None]
    mesh.exchange_halos("a")
    expected = np.array([3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0])
    np.testing.assert_array_equal(
        np.asarray(field.local_with_halos), np.tile(expected[:, None], (1, 5))
    )


@pytest.mark.parametrize("conservative", [False, True])
@pytest.mark.parametrize("cells", [1, 2, 3])
@pytest.mark.parametrize("centering", ["cell", "node"])
def test_regrid_fills_new_patches_as_on_the_repeated_box(
    cells, centering, conservative
) -> None:
    """The values a new patch over a short axis takes from the level below."""
    if conservative and centering == "node":
        pytest.skip("a conservative field is cell-centered")
    nodal = staggering(centering, 2)
    table = np.random.default_rng(5).normal(size=(WALL + nodal[0], cells))
    copies = repeats(cells, 2)
    found = []
    for count, comm in ((1, WORLD), (copies, MPI.COMM_SELF)):
        mesh = build((WALL, cells), [], (1, count), comm)
        mesh.allocate_field("u", halo=2, centering=centering, conservative=conservative)
        fill(mesh, "u", [table], nodal, 2)
        tags = np.zeros((WALL, cells * count), dtype=bool)
        tags[5:10] = True
        new = mesh.regrid({0: tags})
        assert new.max_level == 1
        points = {}
        for patch in new.local_patches:
            if patch.level == 1:
                array = patch.field("u")
                (b0, _), (c0, _) = array.layout.index_bounds
                for (i, j), value in np.ndenumerate(np.asarray(array.local)):
                    at = (patch.box[0][0] + b0 + i, patch.box[1][0] + c0 + j)
                    points[at] = value
        found.append(points)
    mine, reference = found
    shift = copies // 2 * 2 * cells
    assert mine or SIZE > 1
    for (i, j), value in mine.items():
        assert value == pytest.approx(reference[i, j + shift], rel=1e-12)
