"""The compiled clustering and move of a 2D regrid against plain NumPy on random meshes."""

from __future__ import annotations

import importlib

import cunumpy as xp
import numpy as np
import pytest

from patchwork.kernels import new_boxes_2d, transfer_cells_2d
from patchwork.mesh.ratios import normalized_ratio, ratio_of_level


def _ratio_table(ratio, levels: int) -> np.ndarray:
    """The ratios of levels 1 to ``levels - 1`` per axis, as the kernel takes them."""
    normalized = normalized_ratio(ratio, 2)
    table = np.ones((levels, 2), dtype=np.int64)
    for level in range(1, levels):
        table[level] = ratio_of_level(normalized, 2, level)
    return table


def _shapes(base, ratio, levels: int) -> list[tuple[int, int]]:
    """The ``(nx, ny)`` shape of every level."""
    table = _ratio_table(ratio, levels)
    shapes = [tuple(base)]
    for level in range(1, levels):
        shapes.append(tuple(shapes[-1][k] * int(table[level, k]) for k in range(2)))
    return shapes  # type: ignore[return-value]


def _compiled(module):
    host = module.kernel.host_kernel.kernel
    if not host.available("cpp"):
        pytest.skip("no C++ compiler")
    return host.get("cpp")


def _split(rng, shape, largest):
    """Boxes of very different sizes that fill ``shape``."""
    pending, boxes = [(0, shape[0], 0, shape[1])], []
    while pending:
        x0, x1, y0, y1 = pending.pop()
        if x1 - x0 > 1 and (x1 - x0 > largest or rng.random() < 0.4):
            cut = int(rng.integers(x0 + 1, x1))
            pending += [(x0, cut, y0, y1), (cut, x1, y0, y1)]
        elif y1 - y0 > 1 and (y1 - y0 > largest or rng.random() < 0.4):
            cut = int(rng.integers(y0 + 1, y1))
            pending += [(x0, x1, y0, cut), (x0, x1, cut, y1)]
        else:
            boxes.append((x0, x1, y0, y1))
    return boxes


def _mesh(rng, shapes, largest, keep, without=None):
    """The patches (boxes, levels) in any order: all of the base, a part ``keep`` of the
    finer levels."""
    boxes, levels = [], []
    for level, shape in enumerate(shapes):
        found = _split(rng, shape, largest)
        if level:
            found = [box for box in found if rng.random() < keep]
        if level == without:
            found = []
        boxes += found
        levels += [level] * len(found)
    order = rng.permutation(len(boxes))
    return (
        np.array(boxes, dtype=np.int64)[order],
        np.array(levels, dtype=np.int64)[order],
    )


def _packed(boxes, levels, tagged):
    """The tags of the patches as the kernel takes them: 64 cells of a row in a word."""
    words, offsets, count = [], [], 0
    for (x0, x1, y0, y1), level in zip(boxes, levels, strict=True):
        x, y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1), indexing="ij")
        cells = np.zeros((x1 - x0, -(-(y1 - y0) // 64) * 64), dtype=bool)
        cells[:, : y1 - y0] = tagged(int(level), x, y)
        packed = np.packbits(cells, axis=1, bitorder="little").reshape(-1)
        offsets.append(count)
        words.append(packed.view(np.int64))
        count += words[-1].size
    return np.concatenate(words), np.array(offsets, dtype=np.int64)


def _kernel_ratios(ratio, nlevels: int) -> np.ndarray:
    """The ``(nlevels + 1, 2)`` ratio table of the clustering kernel."""
    normalized = normalized_ratio(ratio, 2)
    table = np.ones((nlevels + 1, 2), dtype=np.int64)
    for fine in range(1, nlevels + 1):
        table[fine] = ratio_of_level(normalized, 2, fine)
    return table


def _boxes(kernel, tags, boxes, levels, shapes, *, buffer, nesting, max_size, ratios=2):
    """The boxes per level that ``kernel`` makes."""
    capacity = 20000
    out = np.zeros((len(shapes) + 1, capacity, 4), dtype=np.int64)
    counts = np.zeros(len(shapes) + 1, dtype=np.int64)
    kernel(
        *tags,
        boxes,
        levels,
        np.array(shapes, dtype=np.int64),
        len(shapes),
        _kernel_ratios(ratios, len(shapes)),
        0.7,
        buffer,
        nesting,
        max_size,
        out,
        counts,
        capacity,
    )
    return [out[level, : counts[level]].tolist() for level in range(1, counts[0] + 1)]


TAGS = {
    "disc": lambda x, y, nx, ny, _rng: np.hypot(x / nx - 0.6, y / ny - 0.4) < 0.1,
    "opposite corners": lambda x, y, nx, ny, _rng: (
        ((x < 2) & (y < 3)) | ((x >= nx - 2) & (y >= ny - 1))
    ),
    "low edges": lambda x, y, _nx, _ny, _rng: (x == 0) | (y == 0),
    "high edges": lambda x, y, nx, ny, _rng: (x == nx - 1) | (y == ny - 1),
    "scattered": lambda x, _y, _nx, _ny, rng: rng.random(x.shape) < 0.01,
}


@pytest.mark.parametrize("pattern", TAGS)
@pytest.mark.parametrize(
    ("buffer", "nesting", "max_size"),
    [
        (1, 1, 8),
        (0, 0, -1),
        (0, 2, 4),
        (3, 1, -1),
        (2, 3, 16),
        (70, 1, 16),
        (1, 70, 16),
    ],
)
@pytest.mark.parametrize("base", [(33, 70), (130, 21)])
def test_clustering_makes_the_boxes_of_the_python_version(
    pattern, buffer, nesting, max_size, base
) -> None:
    """Masks around the tags only, also at the edges of the domain and far apart."""
    kernel = _compiled(new_boxes_2d)
    reference = importlib.import_module(
        "patchwork.kernels.new_boxes_2d.new_boxes_2d_pyccel"
    ).new_boxes_2d
    rng = np.random.default_rng(3)
    shapes = [(base[0] * 2**level, base[1] * 2**level) for level in range(3)]
    boxes, levels = _mesh(rng, shapes, 40, 0.8)
    tags = _packed(
        boxes, levels, lambda level, x, y: TAGS[pattern](x, y, *shapes[level], rng)
    )
    options = {"buffer": buffer, "nesting": nesting, "max_size": max_size}
    made = _boxes(kernel, tags, boxes, levels, shapes, **options)
    assert made and made[0]
    assert made == _boxes(reference, tags, boxes, levels, shapes, **options)


@pytest.mark.parametrize("seed", range(12))
def test_clustering_of_small_spots_on_wide_levels(seed) -> None:
    """Masks that start and end at any word of a row, another one on each level."""
    kernel = _compiled(new_boxes_2d)
    reference = importlib.import_module(
        "patchwork.kernels.new_boxes_2d.new_boxes_2d_pyccel"
    ).new_boxes_2d
    rng = np.random.default_rng(seed)
    shapes = [(24 * 2**level, 600 * 2**level) for level in range(3)]
    boxes, levels = [], []
    for level, (nx, ny) in enumerate(shapes):
        x, y = int(rng.integers(0, nx - 7)), int(rng.integers(0, ny - 9))
        boxes.append((x, x + 7, y, y + 9))
        levels.append(level)
    boxes, levels = np.array(boxes, dtype=np.int64), np.array(levels, dtype=np.int64)
    # one or two of the levels have no tags of their own
    tagged = {int(rng.integers(3)), 2 if seed % 3 else 1}
    tags = _packed(
        boxes, levels, lambda level, x, _y: np.full(x.shape, level in tagged)
    )
    options = {"buffer": seed % 2, "nesting": seed % 4, "max_size": -1}
    made = _boxes(kernel, tags, boxes, levels, shapes, **options)
    assert made and made[0]
    assert made == _boxes(reference, tags, boxes, levels, shapes, **options)


def test_clustering_of_one_spot_at_every_place_of_two_words() -> None:
    """The boxes are the spot and, on each level below, the cells that hold it."""
    kernel = _compiled(new_boxes_2d)
    shapes = [(10 * 2**level, 100 * 2**level) for level in range(3)]
    levels = np.array([2], dtype=np.int64)
    for start in range(120, 250):  # the spot ends before and after cell 256
        boxes = np.array([[11, 20, start, start + 9]], dtype=np.int64)
        tags = _packed(boxes, levels, lambda _level, x, _y: np.ones(x.shape, bool))
        spot, expected = [11, 20, start, start + 9], []
        for _level in range(3):
            expected.insert(0, [[2 * n for n in spot]])
            spot = [(n + k % 2) // 2 for k, n in enumerate(spot)]
        options = {"buffer": 0, "nesting": 0, "max_size": -1}
        assert _boxes(kernel, tags, boxes, levels, shapes, **options) == expected


@pytest.mark.parametrize("ratio", [3, 4, (2, 3), (3, 2), [2, 3], [2, (3, 2)]])
@pytest.mark.parametrize("pattern", ["disc", "opposite corners", "scattered"])
@pytest.mark.parametrize(
    ("buffer", "nesting", "max_size"),
    [(1, 1, 16), (0, 0, -1), (2, 3, 8)],
)
def test_clustering_with_ratios_per_axis_and_per_level(
    ratio, pattern, buffer, nesting, max_size
) -> None:
    """The compiled clustering takes any per-axis, per-level ratio like the general path."""
    kernel = _compiled(new_boxes_2d)
    reference = importlib.import_module(
        "patchwork.kernels.new_boxes_2d.new_boxes_2d_pyccel"
    ).new_boxes_2d
    rng = np.random.default_rng(17)
    base = (24, 17)
    shapes = _shapes(base, ratio, 3)
    boxes, levels = _mesh(rng, shapes, 30, 0.8)
    tags = _packed(
        boxes, levels, lambda level, x, y: TAGS[pattern](x, y, *shapes[level], rng)
    )
    largest = max(
        max(ratio_of_level(normalized_ratio(ratio, 2), 2, fine)) for fine in range(1, 4)
    )
    if max_size >= 0:
        max_size = max(max_size, largest)
    options = {
        "buffer": buffer,
        "nesting": nesting,
        "max_size": max_size,
        "ratios": ratio,
    }
    made = _boxes(kernel, tags, boxes, levels, shapes, **options)
    assert made and made[0]
    assert made == _boxes(reference, tags, boxes, levels, shapes, **options)


def test_clustering_needs_memory_for_the_tags_not_for_the_domain() -> None:
    """2^23 cells per axis on the finest level: whole masks would take terabytes."""
    kernel = _compiled(new_boxes_2d)
    n = 2**20
    shapes = [(n * 2**level, n * 2**level) for level in range(4)]
    boxes = np.array(
        [[2**level * n // 2 + d for d in (-32, 32) * 2] for level in range(4)],
        dtype=np.int64,
    )
    levels = np.arange(4, dtype=np.int64)
    tags = _packed(
        boxes,
        levels,
        lambda level, x, y: (
            np.maximum(abs(x - 2**level * n // 2), abs(y - 2**level * n // 2)) < 9
        ),
    )
    made = _boxes(kernel, tags, boxes, levels, shapes, buffer=1, nesting=1, max_size=-1)
    middle = 2**4 * n // 2
    assert len(made) == 4
    # the tags are the cells -8 to 8 around the middle, one more on each side as buffer
    assert made[3] == [[middle - 18, middle + 20] * 2]


def _moved(old, new, old_values, shapes, ratios):
    """The move by dense arrays: the values of the cells of each new level (NaN: none)."""
    levels = []
    for level, shape in enumerate(shapes):
        held, wanted = np.full(shape, np.nan), np.zeros(shape, dtype=bool)
        for (x0, x1, y0, y1), at in zip(*old, strict=True):
            if at == level:
                held[x0:x1, y0:y1] = old_values[level][x0:x1, y0:y1]
        for (x0, x1, y0, y1), at in zip(*new, strict=True):
            if at == level:
                wanted[x0:x1, y0:y1] = True
        if level:
            total, value = np.zeros(shape), np.zeros(shape)
            axes = []
            for axis, (count, coarse) in enumerate(
                zip(shape, shapes[level - 1], strict=True)
            ):
                at = (np.arange(count) + 0.5) / ratios[level, axis] - 0.5
                low = np.clip(np.floor(at).astype(int), 0, coarse - 2)
                axes.append(((low, 1 - (at - low)), (low + 1, at - low)))
            below = levels[-1]
            for i, weight_x in axes[0]:
                for j, weight_y in axes[1]:
                    points, weights = below[np.ix_(i, j)], np.outer(weight_x, weight_y)
                    total += np.where(np.isnan(points), 0, weights)
                    value += np.where(np.isnan(points), 0, weights * points)
            with np.errstate(divide="ignore", invalid="ignore"):
                filled = np.where(total > 0, value / total, 0.0)
            held = np.where(np.isnan(held), filled, held)
        levels.append(np.where(wanted, held, np.nan))
    return levels


@pytest.mark.parametrize("without", [None, 1, 2])
@pytest.mark.parametrize("new_levels", [1, 2, 3])
@pytest.mark.parametrize("ratio", [2, 3, (2, 3), [2, (3, 2)]])
@pytest.mark.parametrize(
    ("largest", "keep"), [(5, 0.6), (60, 0.9), (60, 0.1), (400, 1)]
)
def test_move_finds_every_patch(largest, keep, without, new_levels, ratio) -> None:
    """Up to thousands of patches from 1 to 60 cells long, levels without old patches,
    old levels that disappear, coarse points that no patch holds, any ratio."""
    kernel = _compiled(transfer_cells_2d)
    rng = np.random.default_rng(int(largest + 10 * keep))
    base = (30, 47)
    shapes = _shapes(base, ratio, 3)
    ratios = _ratio_table(ratio, 3)
    old = _mesh(rng, shapes, largest, keep, without)
    new = _mesh(rng, shapes[:new_levels], largest, keep)
    values = [rng.random(shape) for shape in shapes]
    halos = ((1, 2), (2, 0))

    def offsets(boxes, halo):
        sizes = (boxes[:, 1] - boxes[:, 0] + 2 * halo[0]) * (
            boxes[:, 3] - boxes[:, 2] + 2 * halo[1]
        )
        return np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)

    def inside(data, starts, boxes, halo, p):
        x0, x1, y0, y1 = boxes[p]
        block = data[starts[p] : starts[p + 1]].reshape(x1 - x0 + 2 * halo[0], -1)
        return block[halo[0] : halo[0] + x1 - x0, halo[1] : halo[1] + y1 - y0]

    from_, to = offsets(old[0], halos[0]), offsets(new[0], halos[1])
    source, target = np.full(from_[-1], np.nan), np.full(to[-1], np.nan)
    for p, ((x0, x1, y0, y1), level) in enumerate(zip(*old, strict=True)):
        inside(source, from_, old[0], halos[0], p)[...] = values[level][x0:x1, y0:y1]
    kernel(
        source,
        target,
        *old,
        from_[:-1],
        *halos[0],
        *new,
        to[:-1],
        *halos[1],
        *base,
        ratios,
    )
    expected = _moved(old, new, values, shapes, ratios)
    for p, ((x0, x1, y0, y1), level) in enumerate(zip(*new, strict=True)):
        np.testing.assert_allclose(
            inside(target, to, new[0], halos[1], p),
            expected[level][x0:x1, y0:y1],
            rtol=1e-12,
            atol=1e-13,  # of values up to 1; a renormalised extrapolation can be huge
        )


@pytest.mark.parametrize("without", [None, 1])
@pytest.mark.parametrize("ratio", [2, 3, (2, 3), [2, (3, 2)]])
@pytest.mark.parametrize(("largest", "keep"), [(5, 0.6), (60, 0.1)])
def test_numpy_move_matches_the_cpp_version(largest, keep, without, ratio) -> None:
    """The NumPy transfer kernel gives the C++ one's field, patch by patch."""
    host = transfer_cells_2d.kernel.host_kernel.kernel
    if not host.available("cpp"):
        pytest.skip("no C++ compiler")
    assert host.available("numpy")
    rng = np.random.default_rng(int(largest + 10 * keep))
    base = (30, 47)
    shapes = _shapes(base, ratio, 3)
    ratios = _ratio_table(ratio, 3)
    old = _mesh(rng, shapes, largest, keep, without)
    new = _mesh(rng, shapes[:2], largest, keep)
    values = [rng.random(shape) for shape in shapes]
    halos = ((1, 2), (2, 0))

    def offsets(boxes, halo):
        sizes = (boxes[:, 1] - boxes[:, 0] + 2 * halo[0]) * (
            boxes[:, 3] - boxes[:, 2] + 2 * halo[1]
        )
        return np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)

    from_, to = offsets(old[0], halos[0]), offsets(new[0], halos[1])
    source = np.full(from_[-1], np.nan)
    for p, ((x0, x1, y0, y1), level) in enumerate(zip(*old, strict=True)):
        block = source[from_[p] : from_[p + 1]].reshape(x1 - x0 + 2 * halos[0][0], -1)
        block[
            halos[0][0] : halos[0][0] + x1 - x0,
            halos[0][1] : halos[0][1] + y1 - y0,
        ] = values[level][x0:x1, y0:y1]
    results = {}
    for version in ("cpp", "numpy"):
        target = np.full(to[-1], np.nan)
        with xp.kernels.use_host_kernel_implementation(version):
            assert transfer_cells_2d.kernel.selected() == version
            transfer_cells_2d.kernel(
                source,
                target,
                *old,
                from_[:-1],
                *halos[0],
                *new,
                to[:-1],
                *halos[1],
                *base,
                ratios,
            )
        results[version] = target
    np.testing.assert_allclose(
        results["numpy"], results["cpp"], rtol=1e-12, atol=1e-13, equal_nan=True
    )
