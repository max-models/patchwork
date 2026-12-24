"""Which boxes of a set may overlap a query box, without testing them all."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

Box = tuple[tuple[int, int], ...]


def _keys(box: Box, size: tuple[int, ...]) -> list[range]:
    """The bins of ``size`` that a box touches, per axis."""
    return [
        range(lo // n, (hi - 1) // n + 1) for (lo, hi), n in zip(box, size, strict=True)
    ]


class BoxIndex:
    """Boxes in bins: which of them may overlap a query box.

    A bin is as long per axis as the extent of its boxes, rounded up to a power of
    two, so boxes of different sizes are in different grids of bins and every box is
    in at most two bins per axis. A query visits the bins it touches, or all bins of
    a grid when these are fewer. Adding boxes of similar sizes one by one, each after
    a query, is linear in their number, where testing every pair is quadratic.
    """

    def __init__(self, boxes: Iterable[Box] = ()) -> None:
        """Index ``boxes``, numbered in their order."""
        self._count = 0
        # by the size of the bins: the numbers of the boxes that touch each bin
        self._grids: dict[tuple[int, ...], dict[tuple[int, ...], list[int]]] = {}
        for box in boxes:
            self.add(box)

    def add(self, box: Box) -> None:
        """Add a non-empty box; it gets the next number, from 0."""
        size = tuple(1 << int(hi - lo - 1).bit_length() for lo, hi in box)
        grid = self._grids.setdefault(size, {})
        for key in itertools.product(*_keys(box, size)):
            grid.setdefault(key, []).append(self._count)
        self._count += 1

    def candidates(self, *boxes: Box) -> list[int]:
        """The numbers of the boxes that may overlap one of ``boxes``, in order."""
        found: set[int] = set()
        for box in boxes:
            if any(lo >= hi for lo, hi in box):
                continue
            for size, grid in self._grids.items():
                keys = _keys(box, size)
                if math.prod(map(len, keys)) <= len(grid):
                    for key in itertools.product(*keys):
                        found.update(grid.get(key, ()))
                else:
                    for key, numbers in grid.items():
                        if all(k in near for k, near in zip(key, keys, strict=True)):
                            found.update(numbers)
        return sorted(found)
