"""The fields a regrid moves, against values computed here from the composite field.

Every old patch gets its own random values, also at the nodes it shares with others, so
that which patch a value comes from shows. Runs serially and under ``mpirun`` (see
``test_mpi.py``): the reference is computed on every rank, for all patches.
"""

from __future__ import annotations

import itertools

import cunumpy as xp
import numpy as np
import pytest
from maybempi import MPI

from patchwork import AMRHierarchy
from patchwork.mesh import transfer as module
from patchwork.mesh.hierarchy import staggering
from patchwork.mesh.transfer import _pairs, transfer

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
PAD = 2  # points beyond the domain that a stencil may read across a periodic face


def composite(mesh, level, values, nodal) -> np.ndarray:
    """The points of a level and ``PAD`` beyond, painted patch by patch; NaN on no patch."""
    cells = mesh.level_shape(level)
    painted = np.full(
        [n + on + 2 * PAD for n, on in zip(cells, nodal, strict=True)], np.nan
    )
    images = [
        (-n, 0, n) if p else (0,) for n, p in zip(cells, mesh.periodic, strict=True)
    ]
    for patch in mesh.patches_at_level(level):
        table = values[level, patch.box]
        for shift in itertools.product(*images):
            first = [lo + s + PAD for (lo, _), s in zip(patch.box, shift, strict=True)]
            to, of = [], []
            for a, n, top in zip(first, table.shape, painted.shape, strict=True):
                lo, hi = max(a, 0), min(a + n, top)
                to.append(slice(lo, max(hi, lo)))
                of.append(slice(lo - a, max(hi, lo) - a))
            painted[tuple(to)] = table[tuple(of)]
    return painted


def interpolated(mesh, level, x, coarse, nodal) -> float:
    """The multilinear value at point ``x``, without the missing coarse points."""
    r = mesh.refinement_ratio
    lower, up = [], []
    for axis, i in enumerate(x):
        position = i / r if nodal[axis] else (i + 0.5) / r - 0.5
        cell = int(np.floor(position))
        count = mesh.level_shape(level - 1)[axis] + nodal[axis]
        if not mesh.periodic[axis] and count > 1:
            cell = min(max(cell, 0), count - 2)
        lower.append(cell)
        up.append(position - cell)
    total = weights = 0.0
    for corner in itertools.product((0, 1), repeat=len(x)):
        at = [i + c + PAD for i, c in zip(lower, corner, strict=True)]
        value = coarse[tuple(at)] if min(at) >= 0 else np.nan
        weight = np.prod([w if c else 1 - w for w, c in zip(up, corner, strict=True)])
        if not np.isnan(value):
            total += weight * value
            weights += weight
    return total / weights if weights > 0 else 0.0


def conserved(mesh, level, x, coarse) -> float:
    """The value of cell ``x``: its coarse cell's and limited slopes about its centre of volume."""
    r = mesh.refinement_ratio
    parent = [i // r for i in x]
    centre = coarse[tuple(i + PAD for i in parent)]
    if np.isnan(centre):
        return 0.0
    children = np.array(list(itertools.product(range(r), repeat=len(x))))
    volumes = np.array(
        [
            float(
                mesh.cell_volumes(
                    level,
                    *(np.array([i * r + k]) for i, k in zip(parent, c, strict=True)),
                )[0]
            )
            for c in children
        ]
    )
    places = (children + 0.5) / r
    middle = volumes @ places / volumes.sum()
    value = centre
    for axis, i in enumerate(x):
        sides = []
        for step in (-1, 1):
            at = [p + PAD + step * (k == axis) for k, p in enumerate(parent)]
            sides.append(coarse[tuple(at)])
        down, up = centre - sides[0], sides[1] - centre
        if np.isnan(down) or np.isnan(up) or up * down <= 0:
            continue
        slope = np.sign(up) * min(2 * abs(up), 2 * abs(down), abs(up + down) / 2)
        value += slope * ((i % r + 0.5) / r - middle[axis])
    return value


def reference(old, new, values, nodal, conservative) -> dict:
    """The points of every new patch, coarsest level first."""
    found: dict = {}
    for level in range(new.max_level + 1):
        same = composite(old, level, values, nodal) if level <= old.max_level else None
        coarse = composite(new, level - 1, found, nodal) if level else None
        for patch in new.patches_at_level(level):
            ranges = [
                range(lo, hi + on)
                for (lo, hi), on in zip(patch.box, nodal, strict=True)
            ]
            table = np.zeros([len(some) for some in ranges])
            for at, x in zip(
                np.ndindex(table.shape), itertools.product(*ranges), strict=True
            ):
                value = np.nan if same is None else same[tuple(i + PAD for i in x)]
                if np.isnan(value):
                    value = (
                        conserved(new, level, x, coarse)
                        if conservative
                        else interpolated(new, level, x, coarse, nodal)
                    )
                table[at] = value
            found[level, patch.box] = table
    return found


def randomized(mesh, name, seed) -> dict:
    """Random values in every patch, different ones where patches share a node."""
    nodal = staggering(mesh.centering(name), mesh.ndim)
    values = {}
    for number, patch in enumerate(mesh.patches):
        shape = [hi - lo + on for (lo, hi), on in zip(patch.box, nodal, strict=True)]
        table = np.random.default_rng([*seed, number]).normal(size=shape)
        values[patch.level, patch.box] = table
        if patch.is_local:
            array = patch.field(name)
            block = tuple(slice(*bounds) for bounds in array.layout.index_bounds)
            array.local[...] = xp.asarray(table[block])
    return values


def compare(mesh, name, expected) -> None:
    """The own points of this rank's patches, and halos that are still zero."""
    for patch in mesh.local_patches:
        array = patch.field(name)
        block = tuple(slice(*bounds) for bounds in array.layout.index_bounds)
        table = expected[patch.level, patch.box]
        scale = max(1.0, float(np.abs(table).max()))
        own = xp.to_numpy(array.local)
        np.testing.assert_allclose(own, table[block], rtol=0, atol=1e-14 * scale)
        stored = xp.to_numpy(array.local_with_halos)
        assert np.count_nonzero(stored) == np.count_nonzero(own)


def tagged(mesh, rng) -> dict:
    """A few blocks of tagged cells on the levels 0 and 1."""
    tags = {}
    for level in (0, 1):
        tags[level] = np.zeros(mesh.level_shape(level), dtype=bool)
        for _ in range(3):
            corner = [int(rng.integers(0, n)) for n in tags[level].shape]
            tags[level][tuple(slice(c, c + 3) for c in corner)] = True
    return tags


def meshes(
    shape,
    seed,
    centering="cell",
    conservative=False,
    halo=1,
    split=None,
    nesting=1,
    **options,
):
    """A mesh of three levels with the field ``u``, and the one after other tags."""
    rng = np.random.default_rng(seed)
    base = AMRHierarchy(shape, **options)
    base.allocate_field(
        "u", centering=centering, conservative=conservative, halo=halo, split=split
    )
    old = base.regrid(tagged(base, rng), max_patch_size=6, buffer=0, nesting=nesting)
    new = old.regrid(
        tagged(old, rng), max_patch_size=6, buffer=0, nesting=nesting, fields=[]
    )
    return old, new


def check(old, new, seed=0) -> None:
    names = old.field_names
    values = {name: randomized(old, name, [seed, k]) for k, name in enumerate(names)}
    transfer(old, new, names)
    for name in names:
        nodal = staggering(old.centering(name), old.ndim)
        conservative = new._field_specs[name]["conservative"]
        compare(new, name, reference(old, new, values[name], nodal, conservative))


CENTERINGS = {
    1: ["cell", "node"],
    2: ["cell", "node", "x-face", "y-face", "x-edge", "y-edge"],
    3: ["cell", "node", "x-face", "z-face", "y-edge"],
}
SHAPES = {1: (24,), 2: (12, 10), 3: (6, 5, 4)}
HALVES = {
    1: [((0, 9),), ((9, 24),)],
    2: [((0, 7), (0, 10)), ((7, 12), (0, 4)), ((7, 12), (4, 10))],
    3: [((0, 6), (0, 5), (0, 2)), ((0, 6), (0, 5), (2, 4))],
}


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize(
    ("ndim", "centering", "conservative"),
    [
        (ndim, centering, conservative)
        for ndim, centerings in CENTERINGS.items()
        for centering in centerings
        for conservative in ((False, True) if centering == "cell" else (False,))
    ],
)
def test_every_point_has_the_value_of_the_composite_field(
    ndim, centering, conservative, periodic, seed
) -> None:
    old, new = meshes(
        SHAPES[ndim],
        [ndim, seed],
        centering,
        conservative,
        nesting=seed % 2,  # 0: a level ends at the edge of the one below
        base_boxes=HALVES[ndim],
        periodic=(periodic,) * ndim,
    )
    assert new.max_level == 2
    check(old, new, seed)


@pytest.mark.parametrize(
    ("ndim", "centering", "conservative"),
    [
        (1, "cell", False),
        (1, "cell", True),
        (1, "node", False),
        (2, "cell", False),
        (2, "cell", True),
        (2, "node", False),
        (2, "x-face", False),
        (2, "y-edge", False),
        (3, "cell", False),
        (3, "cell", True),
        (3, "node", False),
        (3, "x-face", False),
        (3, "y-edge", False),
    ],
)
def test_regrid_moves_every_field_to_the_composite_reference(
    ndim, centering, conservative
) -> None:
    """A regrid with fields moves them exactly as the composite reference says."""
    base = AMRHierarchy(SHAPES[ndim], base_boxes=HALVES[ndim], placement="balanced")
    base.allocate_field(
        "u", centering=centering, conservative=conservative, halo=1, split=None
    )
    old = base.regrid(
        tagged(base, np.random.default_rng([ndim, 17])),
        max_patch_size=6,
        buffer=0,
        nesting=1,
    )
    values = randomized(old, "u", [ndim, len(centering), int(conservative)])
    moved = old.regrid(
        tagged(old, np.random.default_rng([ndim, 23])),
        max_patch_size=6,
        buffer=0,
        nesting=1,
    )
    if ndim == 2 and centering == "cell" and not conservative:
        assert getattr(moved, "_deferred_patches", None) is not None
    if conservative:
        values = {
            (patch.level, patch.box): old.gather(patch, "u") for patch in old.patches
        }
    nodal = staggering(old.centering("u"), old.ndim)
    compare(moved, "u", reference(old, moved, values, nodal, conservative))


@pytest.mark.parametrize("ratio", [3, 4])
@pytest.mark.parametrize("centering", ["cell", "node"])
def test_other_refinement_ratios(centering, ratio) -> None:
    check(*meshes((8, 7), 1, centering, refinement_ratio=ratio, periodic=(True, False)))


@pytest.mark.parametrize("conservative", [False, True])
@pytest.mark.parametrize("cells", [1, 2, 3])
@pytest.mark.parametrize("centering", ["cell", "node", "y-face"])
def test_a_periodic_axis_shorter_than_the_stencil(
    centering, cells, conservative
) -> None:
    if conservative and centering != "cell":
        pytest.skip("a conservative field is cell-centered")
    old, new = meshes((12, cells), 2, centering, conservative, periodic=(False, True))
    assert new.max_level == 2
    check(old, new)


@pytest.mark.parametrize(
    "options",
    [
        {
            "shape": (8, 8),
            "geometry": "cylindrical",
            "bounds": ((0.0, 1.0), (0.0, 1.0)),
        },
        {
            "shape": (6, 12),
            "map": "annulus",
            "bounds": ((1.0, 2.0), (0.0, 2 * np.pi)),
            "periodic": (False, True),
        },
        {"shape": (8, 8), "base_boxes": [((0, 8), (0, 4)), ((0, 4), (4, 8))]},
    ],
    ids=["r-z", "mapped", "notch"],
)
@pytest.mark.parametrize("seed", range(3))
def test_a_conservative_field_weighs_with_the_volumes(options, seed) -> None:
    """At walls and at the edge of the level below, which the random patches reach."""
    options = dict(options)
    old, new = meshes(
        options.pop("shape"), seed, conservative=True, nesting=0, **options
    )
    check(old, new)


def test_a_level_appears_and_disappears() -> None:
    coarse = AMRHierarchy((12, 12))
    coarse.allocate_field("u", centering="node")
    tags = np.zeros((12, 12), dtype=bool)
    tags[3:8, 4:9] = True
    fine = coarse.regrid({0: tags}, fields=[])
    assert (coarse.max_level, fine.max_level) == (0, 1)
    check(coarse, fine)
    check(fine, fine.regrid({0: tags & False}, fields=[]))


def test_a_shared_node_comes_from_the_last_patch() -> None:
    """Also for a patch that is kept as it is."""
    mesh = AMRHierarchy((8, 4), base_boxes=[((0, 4), (0, 4)), ((4, 8), (0, 4))])
    mesh.allocate_field("u", centering="node")
    for number, patch in enumerate(mesh.patches):
        if patch.is_local:
            patch.field("u").local[...] = float(number + 1)
    new = mesh.regrid({})
    for patch in new.local_patches:
        array = patch.field("u")
        values = xp.to_numpy(array.local)
        expected = np.ones((5, 5)) if patch.box[0][0] == 0 else np.full((5, 5), 2.0)
        if patch.box[0][0] == 0:
            expected[4] = 2.0
        block = tuple(slice(*bounds) for bounds in array.layout.index_bounds)
        np.testing.assert_array_equal(values, expected[block])


@pytest.mark.parametrize("centering", ["cell", "node"])
def test_ranks_without_patches_take_part(centering) -> None:
    """All old patches on the first rank, all refined new ones on the last."""
    rng = np.random.default_rng(4)
    boxes = HALVES[2]
    base = AMRHierarchy(
        SHAPES[2],
        base_boxes=boxes,
        base_ranks=[(0,)] * len(boxes),
        placement=lambda *_: 0,
    )
    base.allocate_field("u", centering=centering)
    old = base.regrid(tagged(base, rng), max_patch_size=6)
    new = old.regrid(
        tagged(old, rng), max_patch_size=6, fields=[], placement=lambda *_: SIZE - 1
    )
    if SIZE > 2 and WORLD.Get_rank() == 1:
        assert not old.local_patches
        assert not new.local_patches
    check(old, new)


@pytest.mark.parametrize("conservative", [False, True])
@pytest.mark.parametrize("placement", ["all", "morton"])
def test_patches_on_several_ranks(placement, conservative) -> None:
    """Replicated on them or split over them, along one axis or the other."""
    rng = np.random.default_rng(7)
    base = AMRHierarchy((32, 24), placement="all", periodic=(True, False))
    for name, split in (("u", None), ("v", 0), ("w", 1)):
        base.allocate_field(name, conservative=conservative, split=split)
    options = {"min_patch_size": 16, "efficiency": 0.3, "buffer": 2}
    old = base.regrid({0: tagged(base, rng)[0]}, **options)
    new = old.regrid(
        {0: tagged(old, rng)[0]}, fields=[], placement=placement, **options
    )
    assert new.max_level == 1
    check(old, new)


def test_integers_are_copied_exactly() -> None:
    mesh = AMRHierarchy((8, 8), base_boxes=[((0, 8), (0, 3)), ((0, 8), (3, 8))])
    mesh.allocate_field("n", dtype=np.int64, split=None)
    large = 2**60 + 1  # not a double
    for patch in mesh.local_patches:
        patch.field("n").local[...] = large
    tags = np.zeros((8, 8), dtype=bool)
    tags[2:5, 2:5] = True
    fine = mesh.regrid({0: tags})
    for patch in fine.local_patches:
        patch.field("n").local[...] = large
    tags[5, 2:5] = True
    new = fine.regrid({0: tags}, max_patch_size=4)
    copied = 0
    for patch in new.local_patches:
        values = xp.to_numpy(patch.field("n").local)
        copied += int(np.count_nonzero(values == large))
        if patch.level == 0:
            assert np.all(values == large)
    assert WORLD.allreduce(copied) >= 64 + 36


def test_fields_of_one_kind_share_their_rows(monkeypatch) -> None:
    """Whatever their halo, split and type; every field still gets its own values."""
    built = []

    class Counted(module._Geometry):
        def __init__(self, old, new, *kind) -> None:
            built.append(kind)
            super().__init__(old, new, *kind)

    monkeypatch.setattr(module, "_Geometry", Counted)
    rng = np.random.default_rng(11)
    base = AMRHierarchy((12, 10), base_boxes=HALVES[2], placement="balanced")
    fields = {
        "a": {"halo": 1},
        "b": {"halo": 3},
        "c": {"halo": 1, "dtype": np.float32},
        "d": {"halo": 0, "split": None},
        "e": {"halo": 1, "conservative": True},
        "f": {"halo": 2, "centering": "node"},
        "g": {"halo": 1, "centering": "node"},
    }
    for name, spec in fields.items():
        base.allocate_field(name, **spec)
    old = base.regrid(tagged(base, rng), max_patch_size=6)
    new = old.regrid(tagged(old, rng), max_patch_size=6, fields=[])
    built.clear()
    values = {name: randomized(old, name, [k]) for k, name in enumerate(fields)}
    transfer(old, new, list(fields))
    assert sorted(built) == [("cell", False), ("cell", True), ("node", False)]
    for name, spec in fields.items():
        nodal = staggering(new.centering(name), 2)
        expected = reference(old, new, values[name], nodal, "conservative" in spec)
        if name != "c":
            compare(new, name, expected)
            continue
        for patch in new.local_patches:
            np.testing.assert_allclose(
                xp.to_numpy(patch.field(name).local),
                expected[patch.level, patch.box],
                atol=2e-6,
            )


def test_only_the_named_fields_move() -> None:
    mesh = AMRHierarchy((8, 8))
    for name in ("u", "v"):
        mesh.allocate_field(name)
        for patch in mesh.local_patches:
            patch.field(name).local[...] = 1.0
    new = mesh.regrid({}, fields=["v"])
    for patch in new.local_patches:
        assert not xp.to_numpy(patch.field("u").local).any()
        assert xp.to_numpy(patch.field("v").local).all()


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_pairs_are_those_of_a_search_through_all(ndim) -> None:
    """Boxes of very different sizes, some beyond the sources, with periodic images."""
    rng = np.random.default_rng(ndim)
    for _ in range(40):
        period = 24
        boxes = []
        for count in rng.integers(0, 25, size=2):
            low = rng.integers(-4, period, size=(count, ndim))
            length = np.where(rng.random((count, 1)) < 0.2, 20, 3)
            high = low + 1 + rng.integers(0, length, size=(count, ndim))
            boxes.append(np.stack([low, high], axis=2))
        shifts = np.array(list(itertools.product((-period, 0, period), repeat=ndim)))
        pairs = _pairs(*boxes, shifts)
        expected = [
            (t, s, tuple(shift))
            for t, a in enumerate(boxes[0])
            for s, b in enumerate(boxes[1])
            for shift in shifts.tolist()
            if all(
                max(a0, b0 + d) < min(a1, b1 + d)
                for (a0, a1), (b0, b1), d in zip(a, b, shift, strict=True)
            )
        ]
        found = zip(
            pairs.target.tolist(),
            pairs.source.tolist(),
            map(tuple, pairs.shift.tolist()),
            strict=True,
        )
        assert list(found) == expected
