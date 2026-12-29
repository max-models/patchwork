"""A line mesh: sorted nodes, bounded or periodic, for the 1D spaces and solves.

A composite mesh in 1D is a sorted list of nodes: nothing hangs and every leaf cell is one
edge. `Line` is that list, given directly (a sheath resolved by cells that shrink toward the
wall, see `graded_nodes`) or taken from a refined hierarchy (`AMRHierarchy.line`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from maybempi import MPI
from methodcard import method

from patchwork.mesh.hierarchy import AMRHierarchy

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import Patch

#: The shapes of `Line.graded_toward`: the share of the growth at the distance ``t * length``.
GRADINGS: dict[str, Callable[[float], float]] = {
    "geometric": lambda t: min(t, 1.0),
    "tanh": math.tanh,
}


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


def _march(
    wall: float,
    growth: float,
    length: float,
    shape: Callable[[float], float],
    cells: int,
) -> tuple[list[float], float]:
    """The first ``cells`` sizes away from a wall, and the distance they cover."""
    sizes, x = [], 0.0
    for _ in range(cells):
        size = wall + growth * shape(x / length)
        sizes.append(size)
        x += size
    return sizes, x


def _rounding(lower: float, upper: float) -> float:
    """The relative error that positions in ``[lower, upper]`` leave in its length."""
    return max(
        1e-12, 4 * float(np.spacing(max(abs(lower), abs(upper)))) / (upper - lower)
    )


def _smallest_cells(
    wall: float,
    growth: float,
    length: float,
    shape: Callable[[float], float],
    span: float,
    sides: int,
    tolerance: float,
) -> int:
    """The smallest number of cells that cover ``span`` with the largest ``growth``."""
    if growth == 0.0:
        return math.ceil(span / wall * (1.0 - tolerance))
    x, k = 0.0, 0
    full = span * (1.0 - tolerance)
    while sides * x < full:
        share = shape(x / length)
        size = wall + growth * share
        if share == 1.0:
            # the cells stay as they are from here: skip all but the last of them
            skip = max(int((full - sides * x) / (sides * size)) - 1, 0)
            x += skip * size
            k += skip
        if sides == 2 and 2.0 * x + size >= full:
            return 2 * k + 1
        x += size
        k += 1
    return sides * k


def _equidistributed(
    x: np.ndarray, size: np.ndarray, slope: float, periodic: bool
) -> np.ndarray:
    """Nodes that cut the integral of ``1 / h`` into equal parts of at most 1.

    ``h`` is, in the cell between ``x[i]`` and ``x[i + 1]``, the smaller of ``size[i]`` and
    of the two ramps of slope ``slope`` from the neighbouring nodes, which is linear in up to
    three pieces and integrated exactly. ``h`` changes by at most ``slope`` per length, so
    two neighbouring cells differ by at most the factor ``exp(slope)``.
    """
    width = np.diff(x)
    # the value of h at the nodes: the smallest size anywhere, plus slope times distance
    node = np.minimum(np.append(size[:1], size), np.append(size, size[-1:]))
    if periodic:
        node[0] = node[-1] = min(size[0], size[-1])
    for _ in range(2 if periodic else 1):
        for i in range(width.size):
            node[i + 1] = min(node[i + 1], node[i] + slope * width[i])
        if periodic:
            node[0] = node[-1]
        for i in range(width.size - 1, -1, -1):
            node[i] = min(node[i], node[i + 1] + slope * width[i])
        if periodic:
            node[-1] = node[0]
    left, right = node[:-1], node[1:]
    # where the ramps reach the size of the cell, and where they cross if they do not
    if slope > 0.0:
        u1 = np.clip((size - left) / slope, 0.0, width)
        u2 = np.clip(width - (size - right) / slope, 0.0, width)
        cross = np.clip((right - left + slope * width) / (2 * slope), 0.0, width)
        u1, u2 = np.where(u1 < u2, u1, cross), np.where(u1 < u2, u2, cross)
    else:
        u1, u2 = np.zeros_like(width), width
    points = np.stack([np.zeros_like(width), u1, u2, width], axis=1)
    values = np.minimum(
        size[:, None],
        np.minimum(
            left[:, None] + slope * points,
            right[:, None] + slope * (width[:, None] - points),
        ),
    )
    start = (x[:-1, None] + points[:, :-1]).ravel()
    piece = np.diff(points, axis=1).ravel()
    h0, h1 = values[:, :-1].ravel(), values[:, 1:].ravel()
    keep = piece > 0.0
    start, piece, h0, h1 = start[keep], piece[keep], h0[keep], h1[keep]
    growth = (h1 - h0) / h0
    flat = np.abs(growth) < 1e-12
    factor = np.where(flat, 1.0, np.log1p(growth) / np.where(flat, 1.0, growth))
    count = np.append(0.0, np.cumsum(piece / h0 * factor))
    total = float(count[-1])
    # a periodic line has at least two cells
    cells = max(2 if periodic else 1, math.ceil(total * (1.0 - 1e-12)))
    targets = total * np.arange(1, cells) / cells
    j = np.clip(np.searchsorted(count, targets, side="right") - 1, 0, piece.size - 1)
    rest = targets - count[j]
    exponent = (h1[j] - h0[j]) / piece[j] * rest
    flat = np.abs(exponent) < 1e-12
    factor = np.where(flat, 1.0, np.expm1(exponent) / np.where(flat, 1.0, exponent))
    inner = start[j] + h0[j] * rest * factor
    return np.concatenate([x[:1], inner, x[-1:]])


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

    @classmethod
    @method(
        equations={
            "size": r"h_i = w + A\, f(d_i / \ell), \qquad \sum_i h_i = x_1 - x_0, \qquad 0 \le A \le (q - 1)\, \ell",
            "shape": r"f(t) = \min(t, 1) \ \text{(geometric)}, \qquad f(t) = \tanh t \ \text{(tanh)}",
        },
        assumptions=(
            r"$d_i$ is the distance of the near side of cell $i$ from the nearest graded wall, $w$ the cell at the wall",
            r"$0 \le f' \le 1$ and $f$ concave, so two neighbours differ by at most the factor $1 + A / \ell \le q$",
        ),
    )
    def graded_toward(
        cls,
        lower: float,
        upper: float,
        cells: int,
        *,
        wall: float,
        length: float | None = None,
        walls: str | Sequence[str] = ("lower", "upper"),
        kind: str = "geometric",
        max_ratio: float = 1.2,
    ) -> Line:
        """The line of ``cells`` cells on ``[lower, upper]`` that shrink toward the walls.

        ``wall`` is the size of the first cell at each of ``walls`` (``"lower"``,
        ``"upper"`` or both). Away from the wall the cells grow over the distance
        ``length`` (default: all of it, to the other wall or to the middle) as ``kind``
        says: ``"geometric"`` by a constant factor up to ``length``, then not at all;
        ``"tanh"`` fast at first and levelling off. How much they grow is what makes
        ``cells`` cells fill the interval. Two neighbouring cells differ by at most the
        factor ``max_ratio``; a ``ValueError`` gives the smallest number of cells that
        can where that cannot be met. ``wall = (upper - lower) / cells`` is the uniform
        line.

        Not ``graded``, which every hierarchy has as a flag. For cells that follow a
        given size instead, see `graded_nodes`.
        """
        lower, upper = float(lower), float(upper)
        span = upper - lower
        if not (np.isfinite(span) and span > 0.0):
            raise ValueError(f"upper ({upper}) must exceed lower ({lower})")
        if int(cells) != cells or cells < 1:
            raise ValueError(f"cells must be a positive integer, got {cells!r}")
        cells = int(cells)
        sides = (walls,) if isinstance(walls, str) else tuple(walls)
        if not sides or set(sides) - {"lower", "upper"}:
            raise ValueError(f"walls must be 'lower', 'upper' or both, got {walls!r}")
        if kind not in GRADINGS:
            raise ValueError(f"kind must be one of {list(GRADINGS)}, got {kind!r}")
        if not (np.isfinite(max_ratio) and max_ratio >= 1.0):
            raise ValueError(f"max_ratio must be at least 1, got {max_ratio!r}")
        both = len(set(sides)) == 2
        length = span / (2 if both else 1) if length is None else float(length)
        if not 0.0 < length <= span:
            raise ValueError(
                f"the grading length ({length}) must be positive and not longer "
                f"than the line ({span})"
            )
        wall = float(wall)
        tolerance = _rounding(lower, upper)
        if not 0.0 < wall * cells <= span * (1.0 + tolerance):
            raise ValueError(
                f"the cell at the wall ({wall}) must be positive and at most "
                f"(upper - lower) / cells = {span / cells}"
            )
        shape = GRADINGS[kind]
        half = cells // 2 if both else cells

        def fill(growth: float) -> tuple[list[float], list[float], float]:
            sizes, x = _march(wall, growth, length, shape, half)
            middle = [wall + growth * shape(x / length)] if both and cells % 2 else []
            return sizes, middle, (2 * x if both else x) + sum(middle)

        low, high = 0.0, (max_ratio - 1.0) * length
        if fill(high)[2] < span * (1.0 - tolerance):
            smallest = _smallest_cells(
                wall, high, length, shape, span, 1 + both, tolerance
            )
            advice = (
                f"it takes at least {smallest} cells"
                if smallest * wall <= span * (1.0 + tolerance)
                else f"no number of cells does, take wall <= {span / smallest}"
            )
            raise ValueError(
                f"{cells} cells from {wall} at the wall cannot fill {span} with "
                f"max_ratio = {max_ratio}: {advice}"
            )
        if wall * cells >= span * (1.0 - tolerance):
            return cls(np.linspace(lower, upper, cells + 1))
        # to the last bit: ``high`` can be many orders above the answer
        while low < (growth := 0.5 * (low + high)) < high:
            if fill(growth)[2] < span:
                low = growth
            else:
                high = growth
        sizes, middle, _ = fill(high)
        widths = np.array(sizes + middle + (sizes[::-1] if both else []))
        if not both and sides[0] == "upper":
            nodes = upper - np.append(0.0, np.cumsum(widths))[::-1]
        else:
            nodes = lower + np.append(0.0, np.cumsum(widths))
            if both:
                # from each wall on its own, so that rounding does not add up there
                mirrored = np.append(0.0, np.cumsum(sizes))
                nodes[cells - half :] = upper - mirrored[::-1]
        nodes[0], nodes[-1] = lower, upper
        return cls(nodes)

    @classmethod
    def from_tags(
        cls,
        line: AMRHierarchy,
        tags: Sequence[bool] | Any,
        *,
        split: int = 2,
        max_ratio: float = 1.2,
    ) -> Line:
        """A finer line where the cells of ``line`` are tagged, graded around them.

        ``tags`` is one bool per cell of ``line`` (a `Line` or a 1D hierarchy, which is
        taken as its `AMRHierarchy.line`). No new cell inside a tagged one is larger than
        the old cell divided by ``split`` (one that reaches past it may be somewhat
        larger); around them the size grows no faster than ``max_ratio`` from one cell
        to the next, over the seam of a periodic line too, so two neighbouring cells of
        the result never differ by more than that factor (also where ``line`` itself
        did). The walls, or the first node and the period, are
        kept; the other nodes move. Without a tag a line that already meets the bound
        is returned with the same nodes. Markers are positions: deposit them on the new
        line, which holds the same total charge.
        """
        old = line.line()
        x = old.axis_nodes[0]
        width = np.diff(x)
        periodic = bool(old.periodic[0])
        tagged = np.asarray(tags)
        if tagged.dtype != bool or tagged.shape != width.shape:
            raise ValueError(
                f"tags must be one bool per cell, {width.size}, got "
                f"{tagged.dtype} of shape {tagged.shape}"
            )
        if int(split) != split or split < 1:
            raise ValueError(f"split must be a positive integer, got {split!r}")
        if not (np.isfinite(max_ratio) and max_ratio >= 1.0):
            raise ValueError(f"max_ratio must be at least 1, got {max_ratio!r}")
        nodes = x
        pairs = np.append(width, width[0]) if periodic else width
        ratios = pairs[1:] / pairs[:-1]
        bound = max_ratio * (
            1.0 + max(1e-9, 2 * _rounding(x[0], x[-1]) * (x[-1] - x[0]) / width.min())
        )
        if tagged.any() or np.any((ratios > bound) | (ratios < 1.0 / bound)):
            size = np.where(tagged, width / int(split), width)
            nodes = _equidistributed(x, size, math.log(max_ratio), periodic)
        if periodic:
            return cls(nodes[:-1], period=old.period)
        return cls(nodes)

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
    keys, positions = [], []
    for level in range(finest + 1):
        # the lower nodes of the cells that no finer patch covers, numbered on the finest
        # level, so that a node on two levels is counted once and the order is exact
        x = hierarchy.node_positions(level, 0)
        (ratio,) = hierarchy.level_ratio(level + 1)
        (span,) = hierarchy.level_scale(finest, level)
        finer = [p.box[0] for p in hierarchy.patches_at_level(level + 1)]
        for patch in hierarchy.patches_at_level(level):
            ((lower, upper),) = patch.box
            leaf = np.ones(upper - lower, dtype=bool)
            for lo, hi in finer:
                leaf[max(lo // ratio - lower, 0) : max(hi // ratio - lower, 0)] = False
            i = lower + np.flatnonzero(leaf)
            keys.append(i * span)
            positions.append(x[i])
    nodes = np.concatenate(positions)[np.argsort(np.concatenate(keys))]
    # the end to the last bit: a marker on the wall is inside on both
    lower, upper = hierarchy.bounds[0]
    if hierarchy.periodic[0]:
        return Line(nodes, period=upper - lower)
    return Line(np.append(nodes, upper))
