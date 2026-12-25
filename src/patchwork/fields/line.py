"""A line of sorted nodes with any spacing, as the line kernels take it.

`LineGrid` holds what the kernels ``scatter_line_1d``, ``gather_line_1d``,
``gather_edges_line_1d`` and ``deposit_paths_line_1d`` take after their arrays: the
boundaries of the cells and a table that finds the cell of a position without a search
over all nodes. They are the line versions of ``scatter_linear_1d``,
``gather_linear_1d``, ``gather_edges_1d`` and ``deposit_paths_1d``, for lines graded
towards a wall::

    from patchwork import LineGrid
    from patchwork.kernels.scatter_line_1d import kernel as scatter_line_1d

    line = LineGrid.from_nodes(nodes)
    scatter_line_1d(positions, values, density, *line.geometry)

The table splits the line into equal buckets, `BUCKETS_PER_CELL` times as many as cells,
and holds for every bucket the first and the last cell with a point in it: mostly one
cell, else a binary search between them.
"""

from __future__ import annotations

from typing import NamedTuple

import cunumpy as xp
import numpy as np

from patchwork.fields._types import Array

__all__ = ["BUCKETS_PER_CELL", "LineGrid"]

#: The size of the table. Most buckets then lie in one cell, whatever the spacing: with
#: about one bucket per cell but not in step with the nodes, the search of the kernels
#: branches at random, three times slower. Cells much smaller than the mean one share a
#: bucket instead of asking for a huge table.
BUCKETS_PER_CELL = 16


class LineGrid(NamedTuple):
    """The cells of a line of sorted nodes and the table that finds them.

    ``points`` are the ``num_cells + 1`` cell boundaries: the nodes, on a periodic line
    followed by the first node one period further. The cells that hold a point of bucket
    ``b`` (``inverse_bucket`` buckets per unit length from the first node on) are
    ``buckets[b]`` to ``buckets[b + 1]``. Build one with `from_nodes`.
    """

    points: Array
    buckets: Array
    inverse_bucket: float
    periodic: bool

    @classmethod
    def from_nodes(cls, nodes: Array, period: float | None = None) -> LineGrid:
        """Return the line of ``nodes``, bounded, or periodic with a ``period``.

        ``nodes`` are strictly increasing; on a periodic line the last one does not repeat
        the first (``period`` is larger than ``nodes[-1] - nodes[0]``). The arrays are
        on the side (CPU or GPU) of ``nodes``.

        Raises:
            ValueError: If the nodes are not a line: not 1D, too few (2 on a bounded
                line, 1 on a periodic one), not finite or not strictly increasing, or if
                the period is not finite or not larger than the length of the nodes.
        """
        points = np.array(xp.to_numpy(nodes), dtype=float)
        if points.ndim != 1:
            raise ValueError(f"the nodes of a line are a 1D array, got {points.shape}")
        fewest = 2 if period is None else 1
        if points.size < fewest:
            raise ValueError(f"a line needs at least {fewest} nodes, got {points.size}")
        if not np.isfinite(points).all():
            raise ValueError("the nodes of a line must be finite")
        with np.errstate(over="ignore"):
            if period is not None:
                points = np.append(points, points[0] + float(period))
                if not (np.isfinite(points[-1]) and points[-1] > points[-2]):
                    raise ValueError(
                        f"the period must be finite and larger than the length of the "
                        f"nodes {points[-2] - points[0]}, got {period}"
                    )
            widths = np.diff(points)
            length = points[-1] - points[0]
        if not np.isfinite(length):
            raise ValueError("the length of a line must be finite")
        if not (widths > 0.0).all():
            raise ValueError("the nodes of a line must be strictly increasing")
        num_buckets = BUCKETS_PER_CELL * widths.size
        with np.errstate(over="ignore"):
            inverse = float(num_buckets / length)
        if not np.isfinite(inverse):
            raise ValueError(f"a line of length {length} is too short")
        # The kernels' own expression for the bucket of a position, which rounding keeps
        # monotone: no point of a bucket lies outside the cells listed for it.
        bucket = ((points[:-1] - points[0]) * inverse).astype(np.int64)
        bucket = np.minimum(bucket, num_buckets - 1)
        below = np.searchsorted(bucket, np.arange(num_buckets + 1), side="left")
        buckets = np.maximum(below - 1, 0).astype(np.int32)
        lib = xp.get_array_module(nodes)
        return cls(
            points=lib.asarray(points),
            buckets=lib.asarray(buckets),
            inverse_bucket=inverse,
            periodic=period is not None,
        )

    @property
    def num_cells(self) -> int:
        """The number of cells."""
        return int(self.points.shape[0]) - 1

    @property
    def num_nodes(self) -> int:
        """The number of nodes, the length of a node or edge field on the line."""
        return self.num_cells + (0 if self.periodic else 1)

    @property
    def geometry(self) -> tuple[Array, Array, float, int]:
        """The trailing arguments of the line kernels."""
        return self.points, self.buckets, self.inverse_bucket, int(self.periodic)
