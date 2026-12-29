"""The inverse of a map by a table of it, to the rounding of the map itself.

The inverse of most maps is an iteration in NumPy, 0.4 to 20 us per point. A
`TableMap` of the map inverts a point in compiled code, 1e-8 to 1e-11 off. One
Newton step with the ``physical`` of the map and the Jacobian of the table takes
that error to rounding, for one more evaluation of the map.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from patchwork.maps.mapping import CoordinateMap, _declared_kinks
from patchwork.maps.table import TableMap

#: The fewest cells of the table along each axis, and the most that kinks may ask for.
TABLE_CELLS = (96, 192)
MOST_CELLS = 384
#: The side of the lookup grid: Newton converges from a coarser one than the default of
#: `TableMap`, which takes longer to build.
LOOKUP_SIZE = 64
#: Points are inverted in pieces of this many, which stay in the cache.
PIECE = 16384
#: The largest last step after which a point is accepted. This and the margins are in
#: widths of the domain; a point within a margin takes the inverse of the map.
LARGEST_STEP = 1.0e-7
KINK_MARGIN = 1.0e-6
CORNER_MARGIN = 1.0e-4
FACE_MARGIN = 1.0e-10


def _defined_at(mapping: Any, name: str) -> int:
    """How far up its classes a map defines ``name``; beyond all of them if none does."""
    order = type(mapping).__mro__
    return next((i for i, cls in enumerate(order) if name in vars(cls)), len(order))


def table_after(mapping: Any) -> int | None:
    """The number of points after which a table of ``mapping`` pays, None for never.

    ``mapping.table_after`` is about the inverse of the class that sets it: a subclass with
    an inverse of its own gets no table unless it sets ``table_after`` as well.
    """
    if mapping.ndim != 2:
        return None
    if _defined_at(mapping, "table_after") > _defined_at(mapping, "inverse"):
        return None
    return mapping.table_after


def _cells(lines: tuple[float, ...], bounds: tuple[float, float], fewest: int) -> int:
    """The smallest number of cells with a face at every kink, 0 if it is too large."""
    lower, upper = bounds
    places = (np.array(lines, dtype=float) - lower) / (upper - lower)
    for count in range(fewest, MOST_CELLS + 1):
        if np.all(np.abs(places * count - np.round(places * count)) <= 1.0e-9):
            return count
    return 0


def _stacked(function: Any, points: np.ndarray) -> np.ndarray:
    """What a method of a map gives for points ``(2, k)``, as such an array."""
    return np.stack(
        [
            np.broadcast_to(np.asarray(values, dtype=float), points.shape[1:])
            for values in function(tuple(points))
        ]
    )


class FastInverse:
    """The inverse of a map, by a table of it once enough points have come.

    The table takes 30 to 80 ms to build, so the first ``table_after(mapping)`` points take
    the inverse of the map, and so do all points of a map that has none or that no small
    table describes. The table changes a result by its rounding only, and never the
    cell of a point: points on a cell face, at a kink, at a degenerate corner, outside
    the domain or not finite always take the inverse of the map. A marker's owner therefore
    does not depend on when, or on which rank, the table was built.

    `Shaped`, `Extruded` and `Torus` maps are undone by their own formulas down to the 2D map
    inside, and the table is that map's.

    Args:
        mapping: The map.
        bounds: The logical box.
        periodic: The periodic logical axes.
    """

    def __init__(self, mapping: CoordinateMap, bounds: Any, periodic: Any) -> None:
        """No table yet."""
        #: The map that was given, and those around the 2D one inside, from the outermost.
        self.whole = mapping
        self.around: list[Any] = []
        while _defined_at(mapping, "_to_inner") <= _defined_at(mapping, "inverse"):
            if not hasattr(mapping, "_to_inner"):
                break
            self.around.append(mapping)
            mapping = mapping.inner  # type: ignore[attr-defined]
        self.mapping = mapping
        self.bounds = tuple(
            (float(low), float(high)) for low, high in bounds[: mapping.ndim]
        )
        self.periodic = tuple(periodic[: mapping.ndim])
        self.kinks = _declared_kinks(mapping, mapping.ndim)
        self.table: TableMap | None = None
        #: The points still to come before the table is built, None for never.
        self.remaining = table_after(mapping)
        if any(outer.table_after is None for outer in self.around):
            self.remaining = None

    def _by_table(
        self, table: TableMap, points: np.ndarray, faces: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        """The logical points ``(2, k)``, and which of them the map has to invert."""
        logical, failed = table._invert(points)
        again = (failed != 0) | ~np.isfinite(points).all(axis=0)
        for values, (lower, upper) in zip(logical, self.bounds, strict=True):
            values[again] = lower
            np.clip(values, lower, upper, out=values)  # where the map is defined
        with np.errstate(
            divide="ignore", invalid="ignore"
        ):  # DF may vanish at a corner
            step = table.apply_inverse_jacobian(
                logical, _stacked(self.mapping.physical, logical) - points
            )
        logical -= np.where(again, 0.0, step)
        corner = np.full(points.shape[1], self.mapping.singular_corners)
        for axis, (lower, upper) in enumerate(self.bounds):
            place = (logical[axis] - lower) / (upper - lower)
            again |= ~(np.abs(step[axis]) <= LARGEST_STEP * (upper - lower))
            on_lattice = place * faces[axis]
            again |= (
                np.abs(on_lattice - np.rint(on_lattice)) <= FACE_MARGIN * faces[axis]
            )
            if not self.periodic[axis]:
                again |= (place < 0.0) | (place > 1.0)
            corner &= np.abs(place - 0.5) >= 0.5 - CORNER_MARGIN
            for line in self.kinks[axis]:
                again |= np.abs(logical[axis] - line) <= KINK_MARGIN * (upper - lower)
        return logical, again | corner

    def _build(self) -> TableMap | None:
        """The table, or None if the map has no good one."""
        cells = tuple(
            _cells(lines, box, fewest)
            for lines, box, fewest in zip(
                self.kinks, self.bounds, TABLE_CELLS, strict=True
            )
        )
        if 0 in cells:
            return None
        try:
            table = TableMap(
                self.mapping,
                cells,  # type: ignore[arg-type]
                bounds=self.bounds,  # type: ignore[arg-type]
                periodic=self.periodic,  # type: ignore[arg-type]
                lookup_size=LOOKUP_SIZE,
            )
        except ValueError:  # not finite somewhere on the box
            return None
        # one point per cell: a table that sends many back to the map would cost time
        grid = np.meshgrid(
            *(
                low + (high - low) * (np.arange(count) + 0.4) / count
                for (low, high), count in zip(self.bounds, cells, strict=True)
            ),
            indexing="ij",
        )
        points = _stacked(self.mapping.physical, np.stack([g.ravel() for g in grid]))
        _, again = self._by_table(table, points, (1, 1))
        return table if np.mean(again) <= 0.01 else None

    def _inverse(
        self, physical: tuple[Any, ...], faces: Callable[[], tuple[int, ...]]
    ) -> tuple[Any, ...]:
        """The logical points of the 2D map inside."""
        if self.table is None and self.remaining is not None:
            self.remaining -= np.size(physical[0])
            if self.remaining <= 0:
                self.remaining = None
                self.table = self._build()
        if self.table is None:
            return self.mapping.inverse(physical)
        points = np.stack([np.ravel(values) for values in physical]).astype(float)
        logical = np.empty_like(points)
        again = np.empty(points.shape[1], dtype=bool)
        lattice = faces()
        for start in range(0, points.shape[1], PIECE):
            part = slice(start, start + PIECE)
            piece = np.ascontiguousarray(points[:, part])
            logical[:, part], again[part] = self._by_table(self.table, piece, lattice)
        if again.any():
            logical[:, again] = _stacked(self.mapping.inverse, points[:, again])
        return tuple(values.reshape(np.shape(physical[0])) for values in logical)

    def __call__(
        self, physical: tuple[Any, ...], faces: Callable[[], tuple[int, ...]]
    ) -> tuple[Any, ...]:
        """The logical points of physical ones, one array per axis.

        ``faces()`` is the number of cells of the finest level along each axis, asked for
        only if there is a table.
        """
        outside: tuple[Any, ...] = ()
        for outer in self.around:
            physical, third = outer._to_inner(physical)
            outside = (*third, *outside)
        return (*self._inverse(physical, faces), *outside)
