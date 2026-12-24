"""A line mesh: sorted nodes, bounded or periodic, for the 1D spaces and solves.

A composite mesh in 1D is a sorted list of nodes: nothing hangs and every leaf cell is one
edge. `Line` is that list, given directly (a sheath resolved by cells that shrink toward the
wall, see `graded_nodes`) or taken from a refined hierarchy (`AMRHierarchy.line`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from maybempi import MPI

from patchwork.mesh.hierarchy import AMRHierarchy

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import Patch


def _checked_nodes(nodes: Any) -> np.ndarray:
    """``nodes`` as a new float64 array; ``ValueError`` names the first bad index."""
    values = np.array(nodes, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError(
            f"a line needs a 1D array of at least 2 nodes, got shape {values.shape}"
        )
    bad = np.flatnonzero(~np.isfinite(values))
    if bad.size:
        raise ValueError(f"node {bad[0]} is not finite: {values[bad[0]]}")
    bad = np.flatnonzero(np.diff(values) <= 0.0)
    if bad.size:
        i = int(bad[0]) + 1
        what = "repeats" if values[i] == values[i - 1] else "lies below"
        raise ValueError(
            f"the nodes must increase strictly: node {i} ({values[i]!r}) {what} "
            f"node {i - 1} ({values[i - 1]!r})"
        )
    return values


class Line(AMRHierarchy):
    """A 1D mesh of sorted nodes, bounded or periodic, with one cell between neighbours.

    ``nodes`` are the positions of the nodes, strictly increasing, in any spacing; they
    are kept in float64. On a periodic line ``period`` is its length and the last node does
    not repeat the first: the cell after it ends at ``nodes[0] + period``.

    A line is a hierarchy of one level whose only axis is graded, so `CompositeNodes`,
    `CompositeEdges`, `CompositeCells`, `NodalPoisson` and `CellOperator` take it wherever
    they take a 1D hierarchy, and their nodes, edges and cells are numbered from left to
    right. It is not refined (`add_patch` raises): refine an `AMRHierarchy` and take its
    `AMRHierarchy.line`, or give the nodes of the finer line. `regrid` makes such a refined
    `AMRHierarchy` from a line, and `AMRHierarchy.load` reads a saved line as one of one level.

    Under MPI every rank holds the whole line on its own: a deposit is that of the rank's
    markers (sum it over the ranks), and the solves are serial, each rank computing the
    same solution.
    """

    def __init__(self, nodes: Sequence[float] | Any, *, period: float | None = None):
        """Make the line through ``nodes``, periodic with length ``period`` if given."""
        values = _checked_nodes(nodes)
        if period is not None:
            period = float(period)
            span = float(values[-1] - values[0])
            end = float(values[0]) + period
            # written so that a NaN fails, and a last cell lost to rounding too
            if not (np.isfinite(period) and period > span and end > values[-1]):
                raise ValueError(
                    f"the period ({period!r}) must be finite and exceed the span of the "
                    f"nodes ({span!r}): the last node does not repeat the first"
                )
            values = np.append(values, end)
        super().__init__(
            (values.size - 1,),
            periodic=(period is not None,),
            axis_nodes=(values,),
            comm=MPI.COMM_SELF,
        )

    @property
    def nodes(self) -> np.ndarray:
        """The positions of the nodes; on a periodic line without the image of the first."""
        nodes = self.axis_nodes[0]
        return nodes[:-1] if self.periodic[0] else nodes

    @property
    def period(self) -> float | None:
        """The length of a periodic line, ``None`` on a bounded one."""
        lower, upper = self.bounds[0]
        return upper - lower if self.periodic[0] else None

    def line(self) -> Line:
        """The line itself."""
        return self

    def add_patch(
        self,
        level: int,
        box: Sequence[Sequence[int]],
        ranks: int | Sequence[int] | None = None,
    ) -> Patch:
        """Not possible: a line has one level."""
        raise ValueError(
            "a Line is not refined by patches: refine an AMRHierarchy and take its "
            "line(), or give the nodes of the finer line"
        )

    @classmethod
    def load(cls, path: Any, **options: Any) -> AMRHierarchy:
        """`AMRHierarchy.load`: a saved line comes back as a hierarchy of one level."""
        return AMRHierarchy.load(path, **options)


def line_of(hierarchy: AMRHierarchy) -> Line:
    """The leaf nodes of a 1D ``hierarchy``, sorted, as a `Line` (`AMRHierarchy.line`)."""
    if hierarchy.ndim != 1:
        raise ValueError(f"only a 1D hierarchy has a line, not a {hierarchy.ndim}D one")
    if hierarchy.mapped:
        raise ValueError("a mapped hierarchy has no line: its nodes are logical")
    if (
        sum(p.shape[0] for p in hierarchy.patches_at_level(0))
        != hierarchy.base_shape[0]
    ):
        raise ValueError(
            "the base boxes leave a gap in the domain: a line is one interval"
        )
    finest = hierarchy.max_level
    ratio = hierarchy.refinement_ratio
    keys, positions = [], []
    for level in range(finest + 1):
        # the lower nodes of the cells that no finer patch covers, numbered on the finest
        # level, so that a node on two levels is counted once and the order is exact
        x = hierarchy.node_positions(level, 0)
        finer = [p.box[0] for p in hierarchy.patches_at_level(level + 1)]
        for patch in hierarchy.patches_at_level(level):
            ((lower, upper),) = patch.box
            leaf = np.ones(upper - lower, dtype=bool)
            for lo, hi in finer:
                leaf[max(lo // ratio - lower, 0) : max(hi // ratio - lower, 0)] = False
            i = lower + np.flatnonzero(leaf)
            keys.append(i * ratio ** (finest - level))
            positions.append(x[i])
    nodes = np.concatenate(positions)[np.argsort(np.concatenate(keys))]
    # the end to the last bit: a marker on the wall is inside on both
    lower, upper = hierarchy.bounds[0]
    if hierarchy.periodic[0]:
        return Line(nodes, period=upper - lower)
    return Line(np.append(nodes, upper))
