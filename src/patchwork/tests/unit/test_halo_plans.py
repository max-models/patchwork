"""The kept plans of the halo fill and the restriction give what the schedules give."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from patchwork import AMRHierarchy
from patchwork.mesh import halos, schedules

pytestmark = pytest.mark.skipif(
    halos._fast_halo_planned_kernel.selected() != "cpp", reason="no C++ compiler"
)


@pytest.fixture(autouse=True)
def _plan_at_the_second_fill(monkeypatch):
    monkeypatch.setattr(halos, "_PLAN_AFTER", 1)
    monkeypatch.setattr(halos, "_PLAN_LEAST", 1)


class Python:
    """Stands for a kernel without a compiler."""

    def selected(self) -> str:
        return "pyccel"


def tiles(lo: int, hi: int, size: int, ndim: int) -> list[tuple]:
    pieces = list(itertools.pairwise([*range(lo, hi, size), hi]))
    return [tuple(p) for p in itertools.product(pieces, repeat=ndim)]


def build(ndim: int, ratio: int = 2, periodic: bool = False, levels: int = 3):
    """Patches of 4 cells; the two finer levels cover the middle."""
    mesh = AMRHierarchy(
        base_shape=(12,) * ndim,
        bounds=((0.0, 1.0),) * ndim,
        base_boxes=tiles(0, 12, 4, ndim),
        periodic=(periodic,) * ndim,
        refinement_ratio=ratio,
    )
    size = 4 if ratio == 2 else 6
    lo, hi = 4 * ratio, 8 * ratio
    for level in range(1, levels):
        for box in tiles(lo, hi, size, ndim):
            mesh.add_patch(level=level, box=box)
        middle = ratio * (lo + hi) // 2
        lo, hi = middle - size, middle + size
    return mesh


def fill(mesh, *names: str, seed: int = 0) -> None:
    """Random values, different ones on the copies of a shared node and in the halos."""
    for index, patch in enumerate(mesh.patches):
        for number, name in enumerate(names):
            values = patch.field(name).local_with_halos
            values[...] = np.random.default_rng((seed, index, number)).random(
                values.shape
            )


def state(mesh, name: str) -> list[np.ndarray]:
    return [np.array(p.field(name).local_with_halos) for p in mesh.patches]


def halo_plans(mesh) -> list[dict]:
    return [
        schedule._fill_plans
        for key, schedule in mesh._schedules.items()
        if key[0] == "halo"
    ]


def check_fill(mesh, name: str = "u", planned: bool | None = True, **options) -> None:
    """The first fill goes along the schedule, the second along the plan (None: perhaps)."""
    before = sum(map(len, halo_plans(mesh)))
    fill(mesh, *mesh._field_specs)
    mesh.exchange_halos(name, **options)
    expected = state(mesh, name)
    assert sum(map(len, halo_plans(mesh))) == before
    fill(mesh, *mesh._field_specs)
    mesh.exchange_halos(name, **options)
    if planned is not None:
        assert (sum(map(len, halo_plans(mesh))) > before) == planned
    for mine, theirs in zip(state(mesh, name), expected, strict=True):
        np.testing.assert_allclose(mine, theirs, rtol=0, atol=1e-15)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("ratio", [2, 3])
@pytest.mark.parametrize("levels", [1, 2, 3])
@pytest.mark.parametrize("centering", ["cell", "node", "x-face", "x-edge"])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_a_planned_fill_gives_the_values_of_the_schedule(
    ndim, centering, levels, ratio, periodic
) -> None:
    mesh = build(ndim, ratio, periodic, levels)
    mesh.allocate_field("u", halo=2, centering=centering)
    # one or two levels may have nothing to plan: cells copy rectangles, and rows can be compact
    check_fill(mesh, planned=True if levels == 3 else None)


@pytest.mark.parametrize("centering", ["cell", "node"])
def test_a_planned_fill_from_another_field_and_with_three_points(centering) -> None:
    mesh = build(2)
    for name in ("u", "v"):
        mesh.allocate_field(name, halo=2, centering=centering)
    check_fill(mesh, level=1, below="v")
    check_fill(mesh, interpolation="quadratic")


def test_fields_of_other_layouts_get_plans_of_their_own() -> None:
    mesh = build(2)
    mesh.allocate_field("u", halo=2, centering="node")
    mesh.allocate_field("w", halo=2, centering="node")
    mesh.allocate_field("v", halo=1, centering="node")
    check_fill(mesh, "u")
    check_fill(mesh, "v")
    fill(mesh, "w")
    mesh.exchange_halos("w")  # the layout of u: along its plan
    found = state(mesh, "w")
    fill(mesh, "w")
    mesh._schedules.clear()
    mesh.exchange_halos("w")
    for mine, theirs in zip(found, state(mesh, "w"), strict=True):
        np.testing.assert_allclose(mine, theirs, rtol=0, atol=1e-15)


def test_no_plan_for_more_points_than_4_bytes_count(monkeypatch) -> None:
    monkeypatch.setattr(halos, "_PLAN_POINTS", 100)
    mesh = build(2)
    mesh.allocate_field("u", halo=2, centering="node")
    check_fill(mesh, planned=False)


def test_rows_with_many_different_weights_stay_out_of_the_plan(monkeypatch) -> None:
    monkeypatch.setattr(halos, "_PLAN_WEIGHTS", 3)
    mesh = build(2)
    mesh.allocate_field("u", halo=2, centering="node")
    check_fill(mesh)
    ((arguments, with_rows),) = halo_plans(mesh)[0].values()
    assert not with_rows and arguments[0].size and not arguments[3].size
    monkeypatch.setattr(halos, "_fast_local_halo_kernel", Python())
    cells = build(2)
    cells.allocate_field("u", halo=2, centering="cell")
    check_fill(cells)


def test_no_plan_for_float32_and_without_a_compiled_kernel(monkeypatch) -> None:
    mesh = build(2)
    mesh.allocate_field("u", halo=2, centering="node", dtype=np.float32)
    check_fill(mesh, planned=False)
    monkeypatch.setattr(halos, "_fast_halo_planned_kernel", Python())
    monkeypatch.setattr(halos, "_fast_restrict_plan_kernel", Python())
    monkeypatch.setattr(schedules._fast_restrict_plan, "kernel", Python())
    other = build(2)
    other.allocate_field("u", halo=2, centering="node")
    check_fill(other, planned=False)
    other.restrict("u")  # along the rows of the schedule
    assert not any(
        schedule._direct is not None
        for key, schedule in other._schedules.items()
        if key[0] == "restrict"
    )


def test_a_plan_waits_for_enough_fills(monkeypatch) -> None:
    monkeypatch.setattr(halos, "_PLAN_AFTER", 3)
    mesh = build(2)
    mesh.allocate_field("u", halo=2, centering="node")
    for count in range(1, 6):
        mesh.exchange_halos("u")
        assert any(halo_plans(mesh)) == (count > 3)


def test_the_last_copy_onto_a_point_counts_and_runs_are_kept_apart() -> None:
    """Against a plain loop: random copies with repeated targets, runs and single points."""
    random = np.random.default_rng(3)
    for case in range(200):
        size = 400
        sources = np.arange(size // 2)
        copy_to, copy_from = [], []
        for _ in range(random.integers(0, 12)):
            length = int(random.integers(1, 30))
            to = int(random.integers(size // 2, size - 100 - length))
            start = int(random.integers(0, sources.size - length))
            step = 1 if random.random() < 0.7 else 3
            copy_to += [to + step * k for k in range(length)]
            copy_from += list(range(start, start + length))
        to, start = (np.array(x, dtype=np.int64) for x in (copy_to, copy_from))
        source = random.random(size)
        expected = source.copy()
        for a, b in zip(to, start, strict=True):
            expected[a] = source[b]
        rows = int(random.integers(0, 9))
        target = np.arange(size - rows, size, dtype=np.int64)
        slots = random.integers(0, size // 2, (rows, 4))
        slots[1::2] = slots[: rows // 2 * 2 : 2]  # pairs with the same source points
        slots[3::4, 3] = random.integers(0, size // 2, slots[3::4].shape[0])  # but one
        weights = np.array([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]])[
            random.integers(0, 2, rows)
        ]
        expected[target] = (source[slots] * weights).sum(axis=1)
        plan = halos._halo_plan(
            size, to, start, target, slots.reshape(-1), weights.reshape(-1), 4
        )
        assert plan is not None
        rectangles = plan[0].reshape(-1, 7)
        assert (rectangles[:, 2] * rectangles[:, 3]).sum() == np.unique(to).size
        halos._fast_halo_planned_kernel(*plan, source, source)
        np.testing.assert_allclose(source, expected, atol=1e-15, err_msg=str(case))


def test_a_copy_that_reads_a_written_point_has_no_plan() -> None:
    none, no_weight = np.zeros(0, dtype=np.int64), np.zeros(0)
    to, start = np.array([1, 2]), np.array([0, 1])
    assert halos._halo_plan(4, to, start, none, none, no_weight, 1) is None


def test_a_long_run_is_cut_into_shares() -> None:
    """One face of a large patch must not end up on one thread."""
    count, none = 10_000, np.zeros(0, dtype=np.int64)
    start = np.arange(count)
    plan = halos._halo_plan(2 * count, start + count, start, none, none, np.zeros(0), 1)
    assert plan is not None
    rectangles = plan[0].reshape(-1, 7)
    assert (rectangles[:, 2] * rectangles[:, 3]).max() <= 2048
    values = np.random.default_rng(1).random(2 * count)
    halos._fast_halo_planned_kernel(*plan, values, values)
    np.testing.assert_array_equal(values[count:], values[:count])


@pytest.mark.parametrize("ratio", [2, 3])
@pytest.mark.parametrize("centering", ["cell", "node", "x-face", "x-edge"])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_restriction_agrees_with_the_schedule_on_each_level(
    ndim, centering, ratio, monkeypatch
) -> None:
    found = {}
    for direct in (True, False):
        with monkeypatch.context() as context:
            if not direct:
                context.setattr(halos, "_fast_restrict_plan_kernel", Python())
                context.setattr(schedules._fast_restrict_plan, "kernel", Python())
            mesh = build(ndim, ratio)
            mesh.allocate_field("u", halo=1, centering=centering)
            for level in (None, 0, 1):
                for _ in range(2):  # the second call has the kept pairs
                    fill(mesh, "u")
                    if centering != "cell":
                        mesh.exchange_halos("u")  # one value per shared node
                        for patch in mesh.patches:
                            values = patch.field("u").local
                            values[...] = patch.level + 1.0
                    mesh.restrict("u", level=level)
                found[direct, level] = state(mesh, "u")
    for level in (None, 0, 1):
        for mine, theirs in zip(found[True, level], found[False, level], strict=True):
            np.testing.assert_allclose(mine, theirs, rtol=0, atol=1e-14)


@pytest.mark.parametrize("centering", ["cell", "node"])
def test_a_new_patch_gets_new_plans(centering) -> None:
    mesh = build(2, levels=2)
    mesh.allocate_field("u", halo=2, centering=centering)
    for _ in range(3):
        mesh.exchange_halos("u")
        mesh.restrict("u")
    mesh.add_patch(level=1, box=((16, 20), (8, 12)))
    fresh = build(2, levels=2)
    fresh.add_patch(level=1, box=((16, 20), (8, 12)))
    fresh.allocate_field("u", halo=2, centering=centering)
    for _ in range(3):
        for one in (mesh, fresh):
            fill(one, "u")
            one.exchange_halos("u")
            one.restrict("u")
        for mine, theirs in zip(state(mesh, "u"), state(fresh, "u"), strict=True):
            np.testing.assert_allclose(mine, theirs, rtol=0, atol=1e-15)


def test_copies_come_back_when_their_own_kernel_is_gone() -> None:
    """Cells copy rectangles of their own beside the plan, which then has the rows alone."""
    mesh = build(2)
    mesh.allocate_field("u", halo=2, centering="cell")
    fill(mesh, "u")
    mesh.exchange_halos("u")
    expected = state(mesh, "u")
    mesh.exchange_halos("u")
    (schedule,) = (s for key, s in mesh._schedules.items() if key[0] == "halo")
    assert list(schedule._fill_plans) == [False]
    schedule._local_kernel = None
    for _ in range(2):
        fill(mesh, "u")
        mesh.exchange_halos("u")
        for mine, theirs in zip(state(mesh, "u"), expected, strict=True):
            np.testing.assert_allclose(mine, theirs, rtol=0, atol=1e-15)
    assert list(schedule._fill_plans) == [False, True]


def test_a_restriction_plan_with_more_pairs_than_guessed() -> None:
    """Ten fine patches over ten coarse ones at one place, as no mesh has them."""
    count, whole = 10, [0, 4, 0, 1, 0, 1]
    plan = halos._restriction_plan(
        1,
        np.repeat([0, 1], count),
        np.array(whole * count + [0, 8, 0, 1, 0, 1] * count),
        np.array([[1, 1, 1], [2, 2, 2]], dtype=np.int64),
        np.array([4, 1, 1]),
        np.zeros(3, dtype=np.int64),
        0,
        np.r_[4 * np.arange(count), 4 * count + 8 * np.arange(count)],
    )
    assert plan[3].size == 10 * count**2
    values = np.random.default_rng(4).random(12 * count)
    last = values[-8:].reshape(4, 2).mean(axis=1)
    halos._fast_restrict_kernel(*plan, values, 0, 1)
    np.testing.assert_allclose(values[: 4 * count].reshape(count, 4), [last] * count)


def test_a_fine_patch_over_many_coarse_ones() -> None:
    mesh = AMRHierarchy(
        base_shape=(32, 32),
        bounds=((0.0, 1.0),) * 2,
        base_boxes=tiles(0, 32, 2, 2),
    )
    mesh.add_patch(level=1, box=((0, 64), (0, 64)))
    mesh.allocate_field("u", halo=1, centering="cell")
    fine = mesh.patches_at_level(1)[0].field("u").local
    fine[...] = np.random.default_rng(2).random(fine.shape)
    mesh.restrict("u")
    means = fine.reshape(32, 2, 32, 2).mean(axis=(1, 3))
    for patch in mesh.patches_at_level(0):
        (a, b), (c, d) = patch.box
        np.testing.assert_allclose(patch.field("u").local, means[a:b, c:d], atol=1e-15)


@pytest.mark.parametrize("centering", ["cell", "node"])
@pytest.mark.parametrize("types", [(np.float64, np.float32), (np.float32, np.float64)])
def test_fields_of_both_precisions_are_restricted_beside_each_other(
    types, centering
) -> None:
    """float32 needs the rows of the schedule, which float64 does without."""
    mesh = build(2)
    for name, dtype in zip(("u", "w"), types, strict=True):
        mesh.allocate_field(name, halo=1, centering=centering, dtype=dtype)
    for patch in mesh.patches:
        for name in ("u", "w"):
            patch.field(name).local[...] = patch.level + 1.0
    for name in ("u", "w"):
        mesh.restrict(name)
    changed = 0
    for one, other in zip(state(mesh, "u"), state(mesh, "w"), strict=True):
        np.testing.assert_allclose(one, other, rtol=0, atol=1e-6)
        changed += np.unique(one[1:-1, 1:-1]).size > 1
    assert changed  # finer values reached a part of a coarser patch


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("mode", ["weights", "compact", "fractions"])
def test_a_row_has_the_same_bits_in_any_share_of_a_thread(ndim: int, mode: str) -> None:
    """The kernel takes four rows at a time and the last ones alone: both round alike."""
    kernel = halos._fast_halo_apply_kernel
    if kernel.selected() != "cpp":
        pytest.skip("no C++ compiler")
    rng = np.random.default_rng(3)
    rows, corners = 403, 1 << ndim
    source = rng.uniform(-1, 1, 5000)
    base = rng.integers(0, 4000, rows)
    slots = rng.integers(0, 5000, (rows, corners))
    fractions = rng.random((rows, ndim))
    weights = fractions if mode == "fractions" else rng.random((rows, corners))
    strides = np.array([100, 10, 1][-ndim:])
    nothing = np.zeros(1, dtype=np.int64)

    def apply(first: int, last: int, result: np.ndarray) -> None:
        kernel(
            ndim,
            source,
            np.arange(first, last),
            base[first:last],
            fractions[first:last].ravel(),
            strides,
            slots[first:last].ravel(),
            weights[first:last].ravel(),
            corners,
            nothing,
            nothing,
            0,
            {"weights": 0, "compact": 1, "fractions": 2}[mode],
            np.zeros(1),
            result,
        )

    together, alone = np.zeros(rows), np.zeros(rows)
    apply(0, rows, together)
    for row in range(rows):
        apply(row, row + 1, alone)
    assert np.count_nonzero(together) == rows
    np.testing.assert_array_equal(together, alone)
