"""The checks of new patches, against masks of cells and against testing every pair.

Runs serially and under ``mpirun -n N python -m pytest`` (see ``test_mpi.py``).
"""

from __future__ import annotations

import numpy as np
import pytest
from maybempi import MPI

from patchwork import AMRHierarchy
from patchwork.mesh.box_index import BoxIndex

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()


class EveryPair(AMRHierarchy):
    """A hierarchy that tests a new patch against all patches, without the index."""

    def _near(self, level, box):
        return [patch.box for patch in self._patches if patch.level == level]


def cells(box) -> tuple[slice, ...]:
    return tuple(slice(lo, hi) for lo, hi in box)


def random_box(rng, shape, largest: int, align: int = 1):
    """A box of up to ``largest`` cells per axis, mostly short, with aligned bounds."""
    box = []
    for n in shape:
        extent = align * int(rng.integers(1, rng.choice([2, 4, largest]) // align + 2))
        extent = min(extent, n)
        lower = align * int(rng.integers(0, (n - extent) // align + 1))
        box.append((lower, lower + extent))
    return tuple(box)


def tiles(rng, shape, low: int = 0):
    """The rectangle cut at random even positions, as boxes in random order."""
    cuts = [
        [0, *sorted({2 * int(c) for c in rng.integers(1, n // 2, 4)}), n] for n in shape
    ]
    boxes = [()]
    for axis in cuts:
        boxes = [
            (*box, pair)
            for box in boxes
            for pair in zip(axis[:-1], axis[1:], strict=True)
        ]
    return [boxes[k] for k in rng.permutation(len(boxes))][low:]


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("seed", range(4))
def test_random_patches_are_refused_as_the_cells_say(ndim: int, seed: int) -> None:
    rng = np.random.default_rng([ndim, seed])
    base = (16,) * ndim
    base_boxes = tiles(rng, base, low=1)  # with a notch
    mesh = AMRHierarchy(
        base_shape=base, base_boxes=base_boxes, periodic=(True,) * ndim, comm=WORLD
    )
    taken = [np.zeros(tuple(n * 2**level for n in base), bool) for level in range(3)]
    for box in base_boxes:
        taken[0][cells(box)] = True

    found = {"added": 0, "overlaps an existing": 0, "is not contained": 0}
    for _ in range(300):
        level = int(rng.integers(1, 3))
        box = random_box(rng, taken[level].shape, 16, align=2)
        coarse = tuple((lo // 2, hi // 2) for lo, hi in box)
        expected = "added"
        if taken[level][cells(box)].any():
            expected = "overlaps an existing"
        elif not taken[level - 1][cells(coarse)].all():
            expected = "is not contained"
        found[expected] += 1
        if expected == "added":
            mesh.add_patch(level, box, ranks=0)
            taken[level][cells(box)] = True
        else:
            with pytest.raises(ValueError, match=expected):
                mesh.add_patch(level, box, ranks=0)
    assert min(found.values()) > 0, found
    assert len(mesh.patches) == len(base_boxes) + found["added"]


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_random_base_boxes_are_refused_as_the_cells_say(ndim: int) -> None:
    rng = np.random.default_rng(ndim)
    refused = 0
    for _ in range(60):
        boxes = tiles(rng, (16,) * ndim, low=2)
        boxes.append(random_box(rng, (16,) * ndim, 6))
        taken = np.zeros((16,) * ndim, int)
        for box in boxes:
            taken[cells(box)] += 1
        if taken.max() > 1:
            refused += 1
            with pytest.raises(ValueError, match="overlaps another base box"):
                AMRHierarchy(base_shape=(16,) * ndim, base_boxes=boxes, comm=WORLD)
        else:
            mesh = AMRHierarchy(base_shape=(16,) * ndim, base_boxes=boxes, comm=WORLD)
            assert [patch.box for patch in mesh._patches] == boxes
    assert 0 < refused < 60


def test_the_errors_of_a_bad_box_name_what_is_wrong() -> None:
    mesh = AMRHierarchy(base_shape=(16, 16), periodic=(True, False), comm=WORLD)
    with pytest.raises(ValueError, match="not contained in the level-1 patches"):
        mesh.add_patch(2, ((0, 4), (0, 4)))  # no level-1 patch yet
    for add in (
        lambda level, box: mesh.add_patch(level, box),
        lambda level, box: mesh._add_patches({level: [box]}),
    ):
        with pytest.raises(ValueError, match="exceeds level-1 domain"):
            add(1, ((24, 34), (0, 8)))
        with pytest.raises(ValueError, match="must align to level-0 cells"):
            add(1, ((1, 8), (0, 8)))
        with pytest.raises(ValueError, match="not contained in the level-1 patches"):
            add(2, ((0, 4), (0, 4)))
    assert len(mesh.patches) == 1
    with pytest.raises(ValueError, match="overlaps an existing level-1 patch"):
        mesh._add_patches({1: [((0, 8), (0, 8)), ((6, 16), (6, 16))]})


def test_a_patch_over_several_parents_and_one_at_a_periodic_seam_are_accepted() -> None:
    mesh = AMRHierarchy(base_shape=(16, 16), periodic=(True, False), comm=WORLD)
    parents = [((0, 8), (0, 8)), ((8, 16), (0, 8)), ((24, 32), (0, 32))]
    mesh._add_patches({1: parents, 2: [((4, 28), (2, 14)), ((48, 64), (0, 64))]})

    assert [patch.box for patch in mesh.patches_at_level(1)] == sorted(parents)
    assert [patch.box for patch in mesh.patches_at_level(2)] == [
        ((4, 28), (2, 14)),
        ((48, 64), (0, 64)),
    ]
    with pytest.raises(ValueError, match="exceeds level-2"):  # over the seam
        mesh.add_patch(2, ((62, 66), (0, 8)))


def last_rank(level: int, box) -> int:
    return SIZE - 1 if level == 1 else 0


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("limit", [None, 40])
@pytest.mark.parametrize(
    "placement", ["all", "balanced", "morton", "hilbert", last_rank]
)
def test_patches_are_the_same_as_when_every_pair_is_tested(
    placement, limit, weighted
) -> None:
    rng = np.random.default_rng(3)
    options = {
        "base_shape": (32, 32),
        "base_boxes": tiles(rng, (32, 32)),
        "placement": placement,
        "max_cells_per_rank": limit,
        "comm": WORLD,
    }
    boxes, above = {}, [((0, 32), (0, 32))]
    for level in (1, 2, 3):  # each level: tiles of the one below, some left out
        boxes[level] = []
        for (i0, i1), (j0, j1) in above:
            for a, b in tiles(rng, (2 * (i1 - i0), 2 * (j1 - j0)), low=level + 1)[:9]:
                boxes[level].append(
                    ((2 * i0 + a[0], 2 * i0 + a[1]), (2 * j0 + b[0], 2 * j0 + b[1]))
                )
        above = boxes[level][:6]
    cost = {1: rng.random((64, 64))} if weighted else None

    found, expected = AMRHierarchy(**options), EveryPair(**options)
    for mesh in (found, expected):
        mesh._add_patches(boxes, cost)

    table = [(p.level, p.box, p.ranks, p.is_local) for p in found._patches]
    assert table == [(p.level, p.box, p.ranks, p.is_local) for p in expected._patches]
    assert found.max_level == 3 and len(table) > 60
    order = [(p.level, p.box) for p in found.patches]
    assert order == sorted((level, box) for level, box, _, _ in table)
    assert found.cells_on_rank == expected.cells_on_rank
    assert list(found._communicators) == list(expected._communicators)
    everywhere = WORLD.allgather([row[:3] for row in table])
    assert all(rows == everywhere[0] for rows in everywhere)
    if placement == "balanced" and limit is None and SIZE > 1:
        assert len({ranks for _, _, ranks, _ in table}) == SIZE


def test_an_index_grows_and_visits_only_the_boxes_near_a_query() -> None:
    index = BoxIndex()
    assert index.candidates(((0, 4), (0, 4))) == []
    for i in range(32):
        for j in range(32):
            index.add(((8 * i, 8 * i + 8), (8 * j, 8 * j + 8)))
    index.add(((0, 256), (256, 512)))  # one large box beside the small ones

    assert index.candidates(((8, 16), (8, 16))) == [33]
    assert index.candidates(((15, 17), (15, 17))) == [33, 34, 65, 66]
    assert index.candidates(((0, 256), (0, 256))) == list(range(1024))
    assert index.candidates(((40, 41), (300, 301))) == [1024]
    # a query that touches more bins than there are looks through the bins
    assert index.candidates(((0, 10**6), (0, 8))) == list(range(0, 1024, 32))
