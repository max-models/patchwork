"""The refinement ratio of a hierarchy: one integer, one per axis, or either per level.

A ratio is written as ``AMRHierarchy(refinement_ratio=...)`` takes it: an integer for all
axes and levels, a tuple with one integer per axis (``(2, 1)`` refines only across the
first axis), or a list with one of these per level (``[2, (4, 2)]``: level 1 against the
base, level 2 against level 1), whose last entry holds for all finer levels too.
`normalized_ratio` checks it and gives the shortest equal form, so the same refinement
always compares equal: an integer where every axis of every level has the same one.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

#: The normalized form: an integer, a tuple per axis, or a tuple of those per level.
Ratio = int | tuple[int, ...] | tuple[tuple[int, ...], ...]


def _integer(value: Any) -> int:
    """``value`` as an integer; a `ValueError` for anything that is not a whole number."""
    try:
        whole = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            f"refinement_ratio must hold integers, got {value!r}"
        ) from error
    if whole != value or isinstance(value, bool):
        raise ValueError(f"refinement_ratio must hold integers, got {value!r}")
    return whole


def _per_axis(value: Any, ndim: int) -> tuple[int, ...]:
    """The ratio of one level along every axis."""
    if not isinstance(value, (tuple, list)):
        ratio = _integer(value)
        if ratio < 2:
            raise ValueError("refinement_ratio must be an integer of at least 2")
        return (ratio,) * ndim
    ratios = tuple(_integer(one) for one in value)
    if len(ratios) != ndim:
        raise ValueError(
            f"refinement_ratio needs one integer per axis, {ndim} of them, got {value!r}"
        )
    if min(ratios) < 1 or max(ratios) < 2:
        raise ValueError(
            "refinement_ratio must be at least 1 along every axis and at least 2 along "
            f"one of them, got {value!r}"
        )
    return ratios


def normalized_ratio(value: Any, ndim: int) -> Ratio:
    """The checked ratio in its shortest form, see the module docstring."""
    per_level = isinstance(value, list) or (
        isinstance(value, tuple)
        and any(isinstance(one, (tuple, list)) for one in value)
    )
    if not per_level:
        levels = [_per_axis(value, ndim)]
    elif not value:
        raise ValueError("refinement_ratio needs the ratio of at least one level")
    else:
        levels = [_per_axis(one, ndim) for one in value]
    while len(levels) > 1 and levels[-1] == levels[-2]:
        levels.pop()  # the last entry holds for all finer levels
    if len(levels) > 1:
        return tuple(levels)
    first = levels[0]
    return first[0] if len(set(first)) == 1 else first


def ratio_of_level(ratio: Ratio, ndim: int, level: int) -> tuple[int, ...]:
    """The cells of ``level`` (1 and up) along one cell of the level below, per axis."""
    if isinstance(ratio, int):
        return (ratio,) * ndim
    if isinstance(ratio[0], int):
        return ratio  # type: ignore[return-value]
    return ratio[min(level, len(ratio)) - 1]  # type: ignore[return-value]


def scale_of_level(
    ratio: Ratio, ndim: int, level: int, below: int = 0
) -> tuple[int, ...]:
    """The cells of ``level`` along one cell of level ``below``, per axis."""
    if isinstance(ratio, int):
        return (ratio ** (level - below),) * ndim
    scale = (1,) * ndim
    for finer in range(below + 1, level + 1):
        scale = tuple(
            a * b
            for a, b in zip(scale, ratio_of_level(ratio, ndim, finer), strict=True)
        )
    return scale


def stored_ratio(value: Any) -> Any:
    """The ratio read back from JSON, which knows no tuples."""
    if isinstance(value, int):
        return value
    return tuple(tuple(one) if isinstance(one, list) else one for one in value)


def powers_of_two(ratios: Iterable[tuple[int, ...]]) -> bool:
    """Whether every ratio is a power of two, the same along all axes."""
    return all(
        len(set(ratio)) == 1 and ratio[0] & (ratio[0] - 1) == 0 for ratio in ratios
    )
