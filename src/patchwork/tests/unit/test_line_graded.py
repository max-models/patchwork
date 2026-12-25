"""Graded lines (`Line.graded_toward`) and lines from tags (`Line.from_tags`)."""

from __future__ import annotations

import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    CompositeNodes,
    Dirichlet,
    Line,
    NodalPoisson,
)

KINDS = ["geometric", "tanh"]
WALLS = [("lower",), ("upper",), ("lower", "upper")]


def ratio_of(line: Line) -> float:
    """The largest ratio of two neighbouring cells, over the seam too."""
    width = np.diff(line.axis_nodes[0])
    if line.periodic[0]:
        width = np.append(width, width[0])
    ratios = width[1:] / width[:-1]
    return float(max(ratios.max(initial=1.0), 1.0 / ratios.min(initial=1.0)))


# graded_toward ----------------------------------------------------------------------- #


@pytest.mark.parametrize("cells", [40, 41])
@pytest.mark.parametrize("walls", WALLS, ids=["lower", "upper", "both"])
@pytest.mark.parametrize("kind", KINDS)
def test_graded_cells_start_at_the_wall_and_keep_the_bound(kind, walls, cells) -> None:
    line = Line.graded_toward(-1.0, 3.0, cells, wall=0.02, walls=walls, kind=kind)
    width = np.diff(line.nodes)
    assert width.size == cells
    assert line.nodes[0] == -1.0 and line.nodes[-1] == 3.0
    assert ratio_of(line) <= 1.2 * (1 + 1e-9)
    if "lower" in walls:
        assert width[0] == pytest.approx(0.02, rel=1e-9)
        assert np.all(np.diff(width[: cells // 2]) >= -1e-12)
    if "upper" in walls:
        assert width[-1] == pytest.approx(0.02, rel=1e-9)
        assert np.all(np.diff(width[-(cells // 2) :]) <= 1e-12)
    if len(walls) == 2:
        np.testing.assert_allclose(width, width[::-1], rtol=1e-9)


def test_geometric_grading_has_a_constant_factor_then_stops() -> None:
    line = Line.graded_toward(
        0.0, 1.0, 40, wall=0.01, walls="lower", length=0.2, max_ratio=1.5
    )
    width = np.diff(line.nodes)
    ratios = width[1:] / width[:-1]
    graded = line.nodes[:-2] < 0.2
    assert np.ptp(width[line.nodes[:-1] >= 0.2]) < 1e-12
    assert ratios[0] > 1.0
    # one factor as long as the next cell still starts within the grading length
    inner = graded & (line.nodes[1:-1] < 0.2)
    np.testing.assert_allclose(ratios[inner], ratios[0], rtol=1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_a_wall_cell_of_the_uniform_size_gives_the_uniform_line(kind) -> None:
    line = Line.graded_toward(0.0, 2.0, 8, wall=0.25, kind=kind)
    np.testing.assert_array_equal(line.nodes, np.linspace(0.0, 2.0, 9))


def test_ratio_one_is_the_uniform_line_or_refused() -> None:
    line = Line.graded_toward(0.0, 1.0, 10, wall=0.1, max_ratio=1.0)
    np.testing.assert_array_equal(line.nodes, np.linspace(0.0, 1.0, 11))
    with pytest.raises(ValueError, match="at least 20 cells"):
        Line.graded_toward(0.0, 1.0, 10, wall=0.05, max_ratio=1.0)
    with pytest.raises(ValueError, match="no number of cells"):
        Line.graded_toward(0.0, 1.0, 3, wall=0.3, max_ratio=1.0)


@pytest.mark.parametrize("walls", WALLS, ids=["lower", "upper", "both"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("ratio", [1.02, 1.1, 1.5])
def test_the_smallest_number_of_cells_is_reported(kind, walls, ratio) -> None:
    options = {"wall": 1e-3, "walls": walls, "kind": kind, "max_ratio": ratio}
    with pytest.raises(ValueError, match=r"at least \d+ cells") as error:
        Line.graded_toward(0.0, 1.0, 5, **options)
    smallest = int(str(error.value).split("at least ")[1].split()[0])
    assert ratio_of(Line.graded_toward(0.0, 1.0, smallest, **options)) <= ratio + 1e-9
    with pytest.raises(ValueError, match=f"at least {smallest} cells"):
        Line.graded_toward(0.0, 1.0, smallest - 1, **options)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"length": 1.5}, "not longer than the line"),
        ({"length": 0.0}, "must be positive"),
        ({"wall": 0.0}, "at the wall"),
        ({"wall": 0.2}, "at the wall"),
        ({"wall": np.nan}, "at the wall"),
        ({"cells": 0}, "positive integer"),
        ({"cells": 2.5}, "positive integer"),
        ({"upper": 0.0}, "must exceed"),
        ({"walls": "left"}, "walls must be"),
        ({"walls": ()}, "walls must be"),
        ({"kind": "linear"}, "kind must be"),
        ({"max_ratio": 0.9}, "at least 1"),
    ],
)
def test_bad_arguments_of_a_graded_line(change, message) -> None:
    arguments = {"lower": 0.0, "upper": 1.0, "cells": 10, "wall": 0.05, **change}
    with pytest.raises(ValueError, match=message):
        Line.graded_toward(**arguments)


@pytest.mark.parametrize("kind", KINDS)
def test_the_smallest_number_of_very_many_cells_comes_at_once(kind) -> None:
    """A short grading length from a tiny wall cell: 1e10 cells, not counted one by one."""
    options = {"wall": 1e-12, "length": 1e-9, "walls": "lower", "kind": kind}
    with pytest.raises(ValueError, match=r"at least \d{9,} cells"):
        Line.graded_toward(0.0, 1.0, 5, **options)


@pytest.mark.parametrize("lower", [1.0e3, -1.0e3, 1.0e6])
def test_a_short_line_far_from_the_origin(lower) -> None:
    """Its length is only known to the spacing of its positions."""
    uniform = Line.graded_toward(lower, lower + 1e-3, 10, wall=1e-4)
    np.testing.assert_array_equal(uniform.nodes, np.linspace(lower, lower + 1e-3, 11))
    graded = Line.graded_toward(lower, lower + 1e-3, 40, wall=5e-6, walls="lower")
    new = Line.from_tags(graded, np.zeros(40, dtype=bool))
    np.testing.assert_array_equal(new.nodes, graded.nodes)


@pytest.mark.parametrize("kind", KINDS)
def test_a_bound_far_above_what_is_needed(kind) -> None:
    line = Line.graded_toward(0.0, 1.0, 20, wall=1e-3, kind=kind, max_ratio=1e300)
    width = np.diff(line.nodes)
    assert width[0] == pytest.approx(1e-3, rel=1e-9)
    assert width[-1] == pytest.approx(1e-3, rel=1e-9)
    assert line.nodes[-1] == 1.0 and ratio_of(line) < 200.0


def test_one_cell_and_the_flag_of_the_hierarchy() -> None:
    line = Line.graded_toward(0.0, 1.0, 1, wall=1.0)
    np.testing.assert_array_equal(line.nodes, [0.0, 1.0])
    assert line.graded is True


# from_tags --------------------------------------------------------------------------- #


def check_tagged(old: Line, new: Line, tags, split, ratio) -> None:
    """The bound, the ends, and tagged cells no larger than asked."""
    assert ratio_of(new) <= ratio * (1 + 1e-9)
    assert new.bounds == old.bounds
    assert new.periodic == old.periodic
    x, y = old.axis_nodes[0], new.axis_nodes[0]
    for i in np.flatnonzero(tags):
        inside = (y[:-1] >= x[i] - 1e-12) & (y[1:] <= x[i + 1] + 1e-12)
        assert inside.sum() >= split - 1
        assert np.diff(y)[inside].max() <= (x[i + 1] - x[i]) / split * (1 + 1e-9)


@pytest.mark.parametrize("period", [None, 10.0])
@pytest.mark.parametrize(
    "tagged", [[0], [1], [8], [9], [4, 5], [0, 9], list(range(10))]
)
@pytest.mark.parametrize("ratio", [1.1, 1.5])
def test_tagged_cells_are_split_and_graded(period, tagged, ratio) -> None:
    """With a tag at one end of a periodic line the grading runs over the seam."""
    old = Line(np.arange(10.0) if period else np.arange(11.0), period=period)
    tags = np.zeros(10, dtype=bool)
    tags[tagged] = True
    new = Line.from_tags(old, tags, split=4, max_ratio=ratio)
    check_tagged(old, new, tags, 4, ratio)


@pytest.mark.parametrize("period", [None, 6.0])
def test_the_cells_divide_the_integral_of_the_limited_size(period) -> None:
    """Against the size taken point by point: the smallest target plus slope times distance.

    The unequal cells between two tags make the two ramps cross inside a cell, and one of
    them reaches over the seam of the periodic line.
    """
    x = np.array([0.0, 0.5, 1.5, 2.5, 4.0, 4.4])
    old = Line(x, period=period) if period else Line(x)
    x = old.axis_nodes[0]
    tags = np.zeros(x.size - 1, dtype=bool)
    tags[[0, 2]] = True
    ratio = 1.5
    new = Line.from_tags(old, tags, split=2, max_ratio=ratio)
    target = np.where(tags, np.diff(x) / 2, np.diff(x))
    points = np.linspace(x[0], x[-1], 400_001)
    size = np.full(points.size, np.inf)
    for image in (-period, 0.0, period) if period else (0.0,):
        for a, b, h in zip(x[:-1] + image, x[1:] + image, target, strict=True):
            distance = np.maximum(np.maximum(a - points, points - b), 0.0)
            size = np.minimum(size, h + np.log(ratio) * distance)
    pieces = 0.5 * (1 / size[1:] + 1 / size[:-1]) * np.diff(points)
    count = np.append(0.0, np.cumsum(pieces))
    steps = np.diff(np.interp(new.axis_nodes[0], points, count))
    np.testing.assert_allclose(steps, count[-1] / steps.size, rtol=1e-4)
    assert steps.size == int(np.ceil(count[-1]))


def test_a_bound_broken_only_over_the_seam_is_graded() -> None:
    """Each step inside the line is within the bound, the one from the last cell is not."""
    nodes = np.cumsum([0.0, 1.0, 1.15, 1.32])
    old = Line(nodes, period=float(nodes[-1] + 1.52))
    new = Line.from_tags(old, np.zeros(4, dtype=bool))
    assert ratio_of(new) <= 1.2 * (1 + 1e-9)


def test_cells_far_from_the_tags_keep_their_size() -> None:
    tags = np.zeros(100, dtype=bool)
    tags[0] = True
    new = Line.from_tags(Line(np.arange(101.0)), tags, max_ratio=1.5)
    width = np.diff(new.nodes)
    np.testing.assert_allclose(width[new.nodes[:-1] > 5.0], 1.0, rtol=2e-2)
    assert new.nodes.size < 110


def test_no_tag_keeps_a_line_within_the_bound() -> None:
    old = Line.graded_toward(0.0, 1.0, 30, wall=0.01)
    new = Line.from_tags(old, np.zeros(30, dtype=bool))
    np.testing.assert_array_equal(new.nodes, old.nodes)


@pytest.mark.parametrize("period", [None, 8.0])
def test_a_line_that_breaks_the_bound_is_graded(period) -> None:
    old = Line([0.0, 1.0, 1.1, 4.0, 7.0], period=period)
    tags = np.zeros(old.axis_nodes[0].size - 1, dtype=bool)
    assert ratio_of(Line.from_tags(old, tags)) <= 1.2 * (1 + 1e-9)


def test_ratio_one_from_tags_is_the_uniform_line() -> None:
    tags = np.array([False, True, False, False])
    new = Line.from_tags(Line(np.arange(5.0)), tags, max_ratio=1.0)
    np.testing.assert_allclose(new.nodes, np.linspace(0.0, 4.0, 9), rtol=1e-12)


def test_a_periodic_line_keeps_at_least_two_cells() -> None:
    old = Line([0.0, 1.0], period=2.0)
    new = Line.from_tags(old, [True, True], split=1)
    assert new.nodes.size == 2


def test_tags_of_a_hierarchy_are_those_of_its_line() -> None:
    mesh = AMRHierarchy((8,), ((0.0, 1.0),))
    mesh.add_patch(level=1, box=((0, 4),))
    tags = np.zeros(10, dtype=bool)
    tags[0] = True
    new = Line.from_tags(mesh, tags)
    assert ratio_of(new) <= 1.2 * (1 + 1e-9)
    assert new.bounds == mesh.bounds


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"tags": [True, False]}, "one bool per cell"),
        ({"tags": [1, 0, 0, 0]}, "one bool per cell"),
        ({"split": 0}, "positive integer"),
        ({"split": 1.5}, "positive integer"),
        ({"max_ratio": 0.5}, "at least 1"),
    ],
)
def test_bad_arguments_of_a_line_from_tags(change, message) -> None:
    arguments = {"line": Line(np.arange(5.0)), "tags": [True] * 4, **change}
    with pytest.raises(ValueError, match=message):
        Line.from_tags(**arguments)


# Markers and solves ------------------------------------------------------------------ #


@pytest.mark.parametrize("period", [None, 1.0])
def test_a_deposit_on_the_new_line_holds_the_same_charge(period) -> None:
    old = Line(np.linspace(0.0, 1.0, 11)[: -1 if period else None], period=period)
    tags = np.zeros(10, dtype=bool)
    tags[[0, 6]] = True
    new = Line.from_tags(old, tags)
    rng = np.random.default_rng(3)
    # the walls and the seam included
    positions = np.concatenate([rng.uniform(0.0, 1.0, 1000), [0.0, 1.0]])[None]
    charges = rng.uniform(0.5, 1.5, positions.shape[1])
    for line in (old, new, Line.graded_toward(0.0, 1.0, 17, wall=0.03)):
        deposited = CompositeNodes(line).deposit(positions, charges)
        assert deposited.sum() == pytest.approx(charges.sum(), rel=1e-13)


def sheath_error(line: Line, debye: float) -> float:
    """The largest error of the potential ``exp(-x / debye)``, between the nodes too."""
    nodes = CompositeNodes(line)
    x = line.nodes
    potential = NodalPoisson(
        line,
        faces={
            "x_lower": Dirichlet(1.0),
            "x_upper": Dirichlet(float(np.exp(-1.0 / debye))),
        },
    ).solve(-np.exp(-x / debye) / debye**2)
    points = np.linspace(0.0, 1.0, 4001)
    values = nodes.evaluation(points[None]) @ potential
    return float(np.abs(values - np.exp(-points / debye)).max())


def test_a_sheath_is_solved_better_on_a_graded_line() -> None:
    debye, cells = 0.02, 64
    uniform = sheath_error(Line(np.linspace(0.0, 1.0, cells + 1)), debye)
    graded = sheath_error(
        Line.graded_toward(0.0, 1.0, cells, wall=0.003, walls="lower", length=0.3),
        debye,
    )
    assert graded < 0.2 * uniform, (graded, uniform)
