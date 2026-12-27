r"""The leaf cells and nodes at any lattice points of a hierarchy, without a node space.

A rank that needs the composite nodes of a part of the domain can find them from the
patches' boxes, which every rank has: `LeafLattice` answers, for points of the finest
lattice,

- which patch's leaf cell covers a lattice cell (`patches_at`);
- which nodes a box of the domain holds, and which of them hang (`nodes`);
- which nodes with a value of their own a point takes its value from, and with what
  weights (`interpolation` from a coarser space, `reduction` for the hanging nodes).

A lattice point is a node if it is a corner of a leaf cell next to it, and it hangs if it
is no corner of the coarsest one: with spans that are powers of the refinement ratio, if
the largest span around it does not divide its coordinates. The numbers and weights are
those of `patchwork.spaces.nodes.CompositeNodes`; the cost grows with the points asked
for, not with the mesh.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sparse

from patchwork.spaces.boundaries import INNER, faces_of

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import AMRHierarchy

#: The largest table of patches over the blocks between their bounds; more points are split.
MAX_TABLE = 1 << 22
#: `unique_places` uses a table up to this many entries per key.
MAX_WIDTH = 4


def corner_offsets(ndim: int) -> np.ndarray:
    """The corners of a cell, ``(2**ndim, ndim)``, the first axis varying fastest."""
    return np.array(
        [[(k >> axis) & 1 for axis in range(ndim)] for k in range(2**ndim)],
        dtype=np.int64,
    )


def lattice_keys(points: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """One int64 key per lattice point ``(n, ndim)``, increasing in the order of the nodes."""
    key = np.zeros(points.shape[0], dtype=np.int64)
    for axis, n in enumerate(cells):
        key = key * (int(n) + 1) + points[:, axis]
    return key


def lattice_points(keys: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """The lattice points ``(n, ndim)`` of `lattice_keys`."""
    remainder = np.asarray(keys, dtype=np.int64)
    points = np.empty((remainder.size, len(cells)), dtype=np.int64)
    for axis in range(len(cells) - 1, -1, -1):
        remainder, points[:, axis] = np.divmod(remainder, int(cells[axis]) + 1)
    return points


def sorted_unique(keys: np.ndarray) -> np.ndarray:
    """The distinct values of ``keys``, increasing."""
    keys = np.sort(keys)
    return keys[np.concatenate(([True], keys[1:] != keys[:-1]))] if keys.size else keys


def unique_places(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The distinct values of ``keys``, increasing, and the place of every key among them.

    ``np.unique`` with the inverse, from a table instead of a sort where the keys are dense.
    """
    if keys.size:
        low = int(keys.min())
        width = int(keys.max()) - low + 1
        if width <= MAX_WIDTH * keys.size:
            shifted = keys - low
            present = np.zeros(width, dtype=bool)
            present[shifted] = True
            place = np.cumsum(present, dtype=np.int32 if width < 2**31 else np.int64)
            return np.flatnonzero(present) + low, place[shifted] - 1
    found, place = np.unique(keys, return_inverse=True)
    # of one type on every rank, whichever way was taken
    return found.astype(np.int64), place.reshape(-1)


class LeafLattice:
    """The composite mesh of ``hierarchy``, asked point by point (see the module docstring).

    Attributes:
        cells: The cells of the finest lattice along each axis.
        spans: The finest cells along a cell of each patch, in the order of the patches.
    """

    def __init__(self, hierarchy: AMRHierarchy) -> None:
        """Keep the patches' boxes in units of the finest lattice."""
        self.hierarchy = hierarchy
        self.ndim = hierarchy.ndim
        self.finest = hierarchy.max_level
        self.cells = np.asarray(hierarchy.level_shape(self.finest), dtype=np.int64)
        self.periodic = tuple(bool(p) for p in hierarchy.periodic)
        patches = hierarchy.patches
        ratio = int(hierarchy.refinement_ratio)
        self.levels = np.array([patch.level for patch in patches], dtype=np.int64)
        self.spans = ratio ** (self.finest - self.levels)
        boxes = np.array([patch.box for patch in patches], dtype=np.int64)
        boxes = boxes.reshape(-1, self.ndim, 2) * self.spans[:, None, None]
        self.lower, self.upper = boxes[..., 0], boxes[..., 1]
        self.corners = corner_offsets(self.ndim)
        #: The patches from the coarsest level up: a finer one covers those before it.
        self._painted = np.argsort(self.levels, kind="stable")
        base = self.levels == 0
        volume = np.prod((self.upper - self.lower)[base], axis=1).sum()
        #: Whether the base level fills the rectangle.
        self.filled = int(volume) == int(np.prod(self.cells))

    # Points ----------------------------------------------------------------------#
    def keys(self, points: np.ndarray) -> np.ndarray:
        """`lattice_keys` of points already wrapped into the domain."""
        return lattice_keys(points, self.cells)

    def points(self, keys: np.ndarray) -> np.ndarray:
        """The points of `keys`."""
        return lattice_points(keys, self.cells)

    def wrap(self, points: np.ndarray) -> np.ndarray:
        """``points`` with the periodic images taken back, in place."""
        for axis, periodic in enumerate(self.periodic):
            if periodic:
                points[..., axis] %= self.cells[axis]
        return points

    # Leaf cells ------------------------------------------------------------------#
    def _find(self, cells: np.ndarray, patches: np.ndarray) -> np.ndarray:
        """`patches_at` for cells inside the rectangle, among ``patches``."""
        if not len(cells):
            return np.zeros(0, dtype=np.int32)
        low, high = cells.min(axis=0), cells.max(axis=0) + 1
        near = np.all(
            (self.lower[patches] < high) & (self.upper[patches] > low), axis=1
        )
        patches = patches[near]
        lower = np.clip(self.lower[patches], low, high)
        upper = np.clip(self.upper[patches], low, high)
        # the bounds of the patches cut the box of the cells into blocks of one patch
        cuts = [
            np.unique(np.concatenate((lower[:, a], upper[:, a])))
            for a in range(self.ndim)
        ]
        shape = tuple(cut.size + 1 for cut in cuts)
        if np.prod(shape, dtype=float) > MAX_TABLE:
            axis = int(np.argmax(shape))
            side = cells[:, axis] < cuts[axis][cuts[axis].size // 2]
            result = np.empty(len(cells), dtype=np.int32)
            result[side] = self._find(cells[side], patches)
            result[~side] = self._find(cells[~side], patches)
            return result
        table = np.full(shape, -1, dtype=np.int32)
        first = [np.searchsorted(cut, lower[:, a]) + 1 for a, cut in enumerate(cuts)]
        last = [np.searchsorted(cut, upper[:, a]) + 1 for a, cut in enumerate(cuts)]
        for k, patch in enumerate(patches):
            box = tuple(slice(i[k], j[k]) for i, j in zip(first, last, strict=True))
            table[box] = patch
        index = []
        for a, cut in enumerate(cuts):
            block = np.searchsorted(cut, np.arange(low[a], high[a]), side="right")
            index.append(block[cells[:, a] - low[a]])
        return table[tuple(index)]

    def patches_at(self, cells: np.ndarray) -> np.ndarray:
        """The patch whose leaf cell covers each finest-lattice cell ``(n, ndim)``, or -1.

        A periodic axis wraps; -1 outside the domain.
        """
        cells = self.wrap(np.array(cells, dtype=np.int64))
        inside = np.all((cells >= 0) & (cells < self.cells), axis=1)
        if inside.all():
            return self._find(cells, self._painted)
        result = np.full(len(cells), -1, dtype=np.int32)
        result[inside] = self._find(cells[inside], self._painted)
        return result

    def around(self, points: np.ndarray) -> np.ndarray:
        """`patches_at` of the ``2**ndim`` lattice cells at each point, ``(n, 2**ndim)``.

        In the order of `corner_offsets`: 1 along an axis for the cell above the point.
        """
        cells = points[:, None, :] - 1 + self.corners
        return self.patches_at(cells.reshape(-1, self.ndim)).reshape(cells.shape[:2])

    def _spans_of(self, patches: np.ndarray) -> np.ndarray:
        """The spans of the cells of ``patches``; 0 for -1."""
        return np.append(self.spans, 0)[patches]

    # Nodes -----------------------------------------------------------------------#
    def hanging(self, points: np.ndarray) -> np.ndarray:
        """Whether each node ``(n, ndim)`` hangs: it is no corner of a leaf cell at it."""
        if self.finest == 0 or not len(points):
            return np.zeros(len(points), dtype=bool)
        return np.any(points % self.largest_spans(points)[:, None] != 0, axis=1)

    def largest_spans(self, points: np.ndarray) -> np.ndarray:
        """The span of the coarsest leaf cell at each node ``(n, ndim)``."""
        return self._spans_of(self.around(points)).max(axis=1)

    def refined_boundaries(self, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """The keys of the nodes on the boundaries of the refined patches near some boxes.

        Every node that hangs in one of the closed boxes ``lower ... upper`` ``(k, ndim)``
        is among them. A box may reach past a periodic face.
        """
        near = np.ones((self.spans.size, len(lower)), dtype=bool)
        for axis in range(self.ndim):
            shifts = [0, self.cells[axis], -self.cells[axis]]
            touch = np.zeros_like(near)
            for shift in shifts if self.periodic[axis] else shifts[:1]:
                touch |= (self.lower[:, axis, None] + shift <= upper[:, axis]) & (
                    self.upper[:, axis, None] + shift >= lower[:, axis]
                )
            near &= touch
        keys = [np.zeros(0, dtype=np.int64)]
        for number in np.flatnonzero(near.any(axis=1) & (self.levels > 0)):
            axes = [
                np.arange(lo, hi + 1, self.spans[number])
                for lo, hi in zip(self.lower[number], self.upper[number], strict=True)
            ]
            for axis in range(self.ndim):
                face = list(axes)
                face[axis] = axes[axis][[0, -1]]
                grid = np.stack(np.meshgrid(*face, indexing="ij"), axis=-1)
                keys.append(self.keys(self.wrap(grid.reshape(-1, self.ndim))))
        return sorted_unique(np.concatenate(keys))

    def nodes(
        self, low: np.ndarray | None = None, high: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The nodes with ``low <= point <= high`` in the order of their keys, and which hang.

        Of the whole domain by default. The nodes are the lattice points of all patches: a
        patch lies in patches of the level below, whose points under it are its own too.
        """
        low = np.zeros(self.ndim, dtype=np.int64) if low is None else low
        high = self.cells if high is None else high
        keys, suspects = [], []
        near = np.ones(self.spans.size, dtype=bool)
        for axis in range(self.ndim):
            if not self.periodic[axis]:
                near &= self.lower[:, axis] <= high[axis]
                near &= self.upper[:, axis] >= low[axis]
        # the patches of one shape together: there may be thousands of small ones
        near = np.flatnonzero(near)
        if not near.size:
            return np.zeros((0, self.ndim), dtype=np.int64), np.zeros(0, dtype=bool)
        counts = (self.upper - self.lower)[near] // self.spans[near, None]
        shapes = np.column_stack((counts, self.levels[near]))
        kinds, kind = np.unique(shapes, axis=0, return_inverse=True)
        order = np.argsort(kind.reshape(-1), kind="stable")
        ends = np.cumsum(np.bincount(kind.reshape(-1), minlength=len(kinds)))
        for (*count, level), alike in zip(
            kinds, np.split(near[order], ends[:-1]), strict=True
        ):
            span = self.spans[alike[0]]
            key = np.zeros((alike.size,) + (1,) * self.ndim, dtype=np.int64)
            edge = np.zeros(key.shape, dtype=bool)
            inside = np.ones(key.shape, dtype=bool)
            for axis, n in enumerate(count):
                values = self.lower[alike, axis, None] + np.arange(n + 1) * span
                if self.periodic[axis]:
                    values %= self.cells[axis]
                chosen = (values >= low[axis]) & (values <= high[axis])
                used = np.flatnonzero(chosen.any(axis=0))
                shape = [alike.size] + [1] * self.ndim
                shape[axis + 1] = used.size
                key = key * (int(self.cells[axis]) + 1) + values[:, used].reshape(shape)
                inside = inside & chosen[:, used].reshape(shape)
                shape[0] = 1
                edge = edge | ((used == 0) | (used == n)).reshape(shape)
            keys.append(key[inside])
            if level > 0:
                # a node hangs only on the boundary of a refined patch
                suspects.append(key[inside & edge])
        found = sorted_unique(np.concatenate(keys))
        hangs = np.zeros(found.size, dtype=bool)
        if suspects:
            suspect = sorted_unique(np.concatenate(suspects))
            suspect = suspect[self.hanging(self.points(suspect))]
            hangs[np.searchsorted(found, suspect)] = True
        return self.points(found), hangs

    def on_face(self, points: np.ndarray, face: str) -> np.ndarray:
        """Whether each node that does not hang is on a part of the boundary."""
        if face != INNER:
            axis, side = faces_of(self.ndim)[face]
            if self.periodic[axis]:
                return np.zeros(len(points), dtype=bool)
            return points[:, axis] == (self.cells[axis] if side else 0)
        result = np.zeros(len(points), dtype=bool)
        if self.filled or not len(points):
            return result
        # a cell of the domain beside a gap, across a side at the point
        inside = self.around(points) >= 0
        for axis in range(self.ndim):
            within = np.ones(len(points), dtype=bool)
            if not self.periodic[axis]:
                within = (points[:, axis] > 0) & (points[:, axis] < self.cells[axis])
            below = np.flatnonzero(self.corners[:, axis] == 0)
            differs = inside[:, below] != inside[:, below + (1 << axis)]
            result |= within & differs.any(axis=1)
        return result

    # Interpolation ---------------------------------------------------------------#
    def _in_cells(
        self, lower: np.ndarray, span: np.ndarray, fraction: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The corners with a weight of points at ``fraction`` of cells: row, key and weight."""
        weights = np.ones((len(lower), 1))
        for axis in range(self.ndim):
            part = fraction[:, axis, None]
            weights = np.concatenate((weights * (1.0 - part), weights * part), axis=1)
        row, corner = np.nonzero(weights)
        points = lower[row] + self.corners[corner] * span[row, None]
        return row, self.keys(self.wrap(points)), weights[row, corner]

    def reduction(self, keys: np.ndarray) -> tuple[np.ndarray, sparse.csr_matrix]:
        """What each node of ``keys`` takes its value from: keys and weights ``(n, found)``.

        A node that does not hang takes its own value. A hanging one takes the multilinear
        interpolant of the coarsest leaf cell at it, whose corners may hang themselves
        from coarser cells still.
        """
        count = keys.size
        points = self.points(keys)
        hangs = np.flatnonzero(self.hanging(points))
        if not hangs.size:
            found, column = unique_places(keys)
            ones = (np.ones(count), column, np.arange(count + 1))
            return found, sparse.csr_matrix(ones, shape=(count, found.size))
        points = points[hangs]
        spans = self._spans_of(self.around(points))
        coarsest = spans.argmax(axis=1)
        span = spans[np.arange(hangs.size), coarsest]
        lower = (points - 1 + self.corners[coarsest]) // span[:, None] * span[:, None]
        row, corner, weight = self._in_cells(
            lower, span, (points - lower) / span[:, None]
        )
        corners, column = unique_places(corner)
        below, chain = self.reduction(corners)
        own = np.setdiff1d(np.arange(count), hangs)
        found = np.union1d(below, keys[own])
        rows = sparse.csr_matrix(
            (weight, (row, column)), shape=(hangs.size, corners.size)
        )
        chained = sparse.coo_matrix(rows @ chain)
        matrix = sparse.csr_matrix(
            (
                np.concatenate((np.ones(own.size), chained.data)),
                (
                    np.concatenate((own, hangs[chained.row])),
                    np.concatenate(
                        (
                            np.searchsorted(found, keys[own]),
                            np.searchsorted(found, below)[chained.col],
                        )
                    ),
                ),
            ),
            shape=(count, found.size),
        )
        return found, matrix

    def interpolation(
        self, points: np.ndarray, finer: LeafLattice
    ) -> tuple[np.ndarray, sparse.csr_matrix]:
        """The composite interpolant of this mesh at lattice points of a ``finer`` one.

        Returns the keys of the nodes it takes values from, none of them hanging, and the
        weights ``(n, found)``. Every point must be in the domain.
        """
        scale = finer.cells // self.cells
        cell = points // scale
        on_plane = points % scale == 0
        patch = np.full(len(points), -1, dtype=np.int32)
        lower = np.zeros_like(cell)
        # the cell above the point, or below it on an upper wall or at a gap
        for bits in itertools.product((0, 1), repeat=self.ndim):
            step = np.array(bits, dtype=np.int64)
            missing = np.flatnonzero(
                (patch < 0) & np.all(on_plane | (step == 0), axis=1)
            )
            if not missing.size:
                continue
            tried = cell[missing] - step
            patch[missing] = self.patches_at(tried)
            lower[missing] = tried
        span = self._spans_of(patch)
        if not span.all():
            raise RuntimeError("a point to interpolate to is outside the domain")
        lower = lower // span[:, None] * span[:, None]
        fraction = np.empty(points.shape)
        for axis in range(self.ndim):
            position = np.arange(finer.cells[axis] + 1) / scale[axis]
            if self.hierarchy.axis_nodes[axis] is not None:
                # linear between the base nodes of this mesh, which has fewer of them
                nodes = finer.hierarchy.node_positions(finer.finest, axis)
                logical = self.hierarchy.to_logical(axis, nodes)
                logical = logical - self.hierarchy.bounds[axis][0]
                logical = logical / self.hierarchy.spacing(self.finest)[axis]
                shared = np.arange(position.size) % scale[axis] == 0
                position = np.where(shared, position, logical)
            fraction[:, axis] = (position[points[:, axis]] - lower[:, axis]) / span
        row, corner, weight = self._in_cells(lower, span, fraction)
        corners, column = unique_places(corner)
        found, chain = self.reduction(corners)
        rows = sparse.csr_matrix(
            (weight, (row, column)), shape=(len(points), corners.size)
        )
        return found, sparse.csr_matrix(rows @ chain)
