"""What stays of a space when a regrid moves some patches, and the rows of a matrix that stay.

A leaf cell depends only on the patches over it. The base cells under a patch
that came or went are the *region* of a move: outside it the leaf cells of the
two hierarchies are the same, in the same order, and so are the nodes away from
its closure. Everything here is decided from the patch list, which every rank
holds, so that all ranks of a communicator decide alike.
"""

from __future__ import annotations

import itertools
from bisect import bisect_left
from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import sparse

from patchwork.kernels import cells_touching, splice_rows, transpose_rows
from patchwork.kernels.cells_touching import cells_touching_numpy
from patchwork.kernels.splice_rows import splice_rows_numpy
from patchwork.kernels.transpose_rows import transpose_rows_numpy
from patchwork.mesh.ratios import scale_of_level

if TYPE_CHECKING:
    from collections.abc import Sequence

    from patchwork.spaces.cells import CompositeCells
    from patchwork.spaces.nodes import CompositeNodes

#: The share of the base cells in the region of a move above which nothing is
#: reused: rebuilding most rows costs more than a fresh setup.
MAX_MOVED_SHARE = 0.4


class Closure:
    """The closed set of some base cells: which nodes of a lattice lie in it."""

    def __init__(
        self, mask: np.ndarray, span: int | tuple[int, ...], periodic: tuple[bool, ...]
    ) -> None:
        """Take the base cells ``mask``, each of ``span`` lattice cells along an axis.

        ``span`` is one number per axis, or one for all axes.
        """
        ndim = mask.ndim
        spans = (span,) * ndim if isinstance(span, int) else tuple(int(s) for s in span)
        # base nodes at the even places, what is between them at the odd ones
        closed = np.zeros(tuple(2 * n + 1 for n in mask.shape), dtype=bool)
        closed[(slice(1, None, 2),) * ndim] = mask
        for axis in range(ndim):
            even = [slice(None)] * ndim
            odd = [slice(None)] * ndim
            odd[axis] = slice(1, None, 2)
            for place in (slice(0, -1, 2), slice(2, None, 2)):
                even[axis] = place
                closed[tuple(even)] |= closed[tuple(odd)]
            if periodic[axis]:
                even[axis], odd[axis] = slice(0, 1), slice(-1, None)
                ends = closed[tuple(even)] | closed[tuple(odd)]
                closed[tuple(even)] = ends
                closed[tuple(odd)] = ends
        self._closed = closed
        self._places = []
        for n, width in zip(mask.shape, spans, strict=True):
            steps = np.arange(n * width + 1)
            self._places.append(2 * (steps // width) + (steps % width != 0))

    def holds(self, lattice: np.ndarray) -> np.ndarray:
        """Whether the nodes with the coordinates ``lattice``, ``(n, ndim)``, lie in it."""
        return self._closed[
            tuple(place[lattice[:, axis]] for axis, place in enumerate(self._places))
        ]


class PatchMove:
    """The patches that differ between two hierarchies of the same domain and levels.

    Attributes:
        region: The base cells under the patches that came or went.
        ratio: The refinement ratio, as `hierarchy_layout` holds it.
        finest: The finest level of both hierarchies.
        lowest: The coarsest level on which a patch came or went.
        layouts: The two layouts (`hierarchy_layout`).
        same_ranks: Whether the patches that stay are on the same ranks.
    """

    def _base_bounds(self, patches: Sequence[tuple]) -> tuple[np.ndarray, np.ndarray]:
        """The base cells under ``patches`` (their level and box first), as lower and upper corners."""
        flat = itertools.chain.from_iterable
        bounds = list(flat(flat([entry[1] for entry in patches])))
        boxes = np.array(bounds, dtype=np.int64).reshape(-1, len(self.base_shape), 2)
        levels = np.array([entry[0] for entry in patches])
        scale = np.array(
            [self.level_scale(int(level)) for level in levels], dtype=np.int64
        ).reshape(-1, len(self.base_shape))
        return boxes[:, :, 0] // scale, -(-boxes[:, :, 1] // scale)

    def __init__(
        self, old: tuple, new: tuple, changed: list[tuple], same_ranks: bool = True
    ) -> None:
        """Mark the base cells of ``changed``, a list of ``(level, box)``."""
        self.base_shape = tuple(new[0])
        self.ratio = new[1]
        self.periodic = tuple(new[3])
        self._changed = changed
        self.layouts = (old, new)
        self.finest = int(new[-1][-1][0])
        self.lowest = min((level for level, _ in changed), default=self.finest + 1)
        self.same_ranks = same_ranks
        # every box adds one between its corners: the sum of steps at the corners
        ndim = len(self.base_shape)
        steps = np.zeros(tuple(n + 1 for n in self.base_shape), dtype=np.int64)
        lower, upper = self._base_bounds(changed)
        for ends in itertools.product((0, 1), repeat=ndim):
            corner = np.where(ends, upper, lower)
            np.add.at(steps, tuple(corner.T), (-1) ** sum(ends))
        for axis in range(ndim):
            np.cumsum(steps, axis=axis, out=steps)
        self.region = steps[(slice(-1),) * ndim] > 0

    def level_scale(self, level: int, below: int = 0) -> tuple[int, ...]:
        """The cells of ``level`` along one of ``below``, per axis."""
        return scale_of_level(self.ratio, len(self.base_shape), level, below)

    @classmethod
    def between(cls, old: tuple, new: tuple) -> PatchMove | None:
        """The move between two layouts (`hierarchy_layout`); ``None`` if a fresh setup is due.

        That is when the domain, its metric or map, the levels or the base
        boxes differ, or the move touches more than `MAX_MOVED_SHARE` of the base.
        """
        # the patches are in the order of their levels
        if old[:-1] != new[:-1] or old[-1][-1][0] != new[-1][-1][0]:
            return None
        # a patch that only changed its ranks is on both sides: twice in the list
        parts = sorted(
            entry[:2] for entry in set(old[-1]).symmetric_difference(new[-1])
        )
        changed = [part for part, count in Counter(parts).items() if count == 1]
        if any(level == 0 for level, _ in changed):
            return None
        move = cls(old, new, changed, 2 * len(changed) == len(parts) + len(changed))
        return move if move.region.mean() <= MAX_MOVED_SHARE else None

    def patches_over_region(self) -> list[int]:
        """The numbers of the new patches with a cell in the region."""
        entries = self.layouts[1][-1]
        lower, upper = self._base_bounds(entries)
        # the region's cells in a box, from its summed-area table
        table = np.zeros(tuple(n + 1 for n in self.region.shape), dtype=np.int64)
        table[(slice(1, None),) * self.region.ndim] = self.region
        for axis in range(self.region.ndim):
            np.cumsum(table, axis=axis, out=table)
        count = np.zeros(len(entries), dtype=np.int64)
        for ends in itertools.product((0, 1), repeat=self.region.ndim):
            sign = (-1) ** (self.region.ndim - sum(ends))
            count += (
                sign
                * table[
                    tuple(
                        (upper if end else lower)[:, axis]
                        for axis, end in enumerate(ends)
                    )
                ]
            )
        return np.flatnonzero(count).tolist()

    def restricted(self, top: int) -> PatchMove:
        """The move of the hierarchies without their levels above ``top``."""
        old, new = (
            (*layout[:-1], tuple(entry for entry in layout[-1] if entry[0] <= top))
            for layout in self.layouts
        )
        changed = [part for part in self._changed if part[0] <= top]
        return PatchMove(old, new, changed, self.same_ranks)

    def new_numbers(self) -> np.ndarray:
        """The new number of every old patch that stays (of the others, any)."""
        old = self.layouts[0][-1]
        # both lists are sorted: the numbers shift where a patch came or went
        shift = np.zeros(len(old) + 1, dtype=np.int64)
        for part in self._changed:
            at = bisect_left(old, part)
            gone = at < len(old) and old[at][:2] == part
            shift[at] += -1 if gone else 1
        return np.arange(len(old)) + np.cumsum(shift[:-1])

    def near(self, cells: np.ndarray) -> np.ndarray:
        """The base cells that touch ``cells`` (a mask), those included."""
        result = cells
        for axis in range(cells.ndim):
            grown = result.copy()
            lead = [slice(None)] * cells.ndim
            trail = [slice(None)] * cells.ndim
            lead[axis], trail[axis] = slice(1, None), slice(None, -1)
            grown[tuple(lead)] |= result[tuple(trail)]
            grown[tuple(trail)] |= result[tuple(lead)]
            if self.periodic[axis]:
                lead[axis], trail[axis] = slice(0, 1), slice(-1, None)
                grown[tuple(lead)] |= result[tuple(trail)]
                grown[tuple(trail)] |= result[tuple(lead)]
            result = grown
        return result

    def cells_in(self, mask: np.ndarray, lower: np.ndarray) -> np.ndarray:
        """Whether the cells with the finest-lattice corners ``lower`` lie in base cells ``mask``."""
        span = self.level_scale(self.finest)
        return mask[
            tuple(lower[:, axis] // span[axis] for axis in range(lower.shape[1]))
        ]

    def base_cells(self, lower: np.ndarray) -> np.ndarray:
        """The base cells (a mask) of the cells with the finest-lattice corners ``lower``."""
        span = self.level_scale(self.finest)
        mask = np.zeros(self.base_shape, dtype=bool)
        mask[tuple(lower[:, axis] // span[axis] for axis in range(lower.shape[1]))] = (
            True
        )
        return mask

    def closure(self, mask: np.ndarray, level: int | None = None) -> Closure:
        """The closure of the base cells ``mask``, for nodes on the lattice of ``level``.

        The finest one by default.
        """
        level = self.finest if level is None else level
        return Closure(mask, self.level_scale(level), self.periodic)


def any_corner(nodes: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Whether each cell has a corner among ``nodes`` (a mask); ``corners`` is ``(m, 2**ndim)``."""
    touching = np.empty(corners.shape[0], dtype=bool)
    run: Any = cells_touching.kernel
    if corners.dtype != np.int32:  # more nodes than the compiled kernel counts
        run = cells_touching_numpy.cells_touching
    run(nodes, corners, touching)
    return touching


def columns_of(matrix: sparse.csr_matrix, rows: np.ndarray) -> np.ndarray:
    """The columns of the entries in ``rows`` (their numbers, or a mask)."""
    if rows.dtype == bool:
        rows = np.flatnonzero(rows)
    start = matrix.indptr[rows].astype(np.intp)  # what `repeat` takes
    length = matrix.indptr[rows + 1] - start
    ends = np.cumsum(length)
    size = int(ends[-1]) if ends.size else 0
    return matrix.indices[np.arange(size) + np.repeat(start - ends + length, length)]


class NodeChange:
    """How the nodes and leaf cells of a moved hierarchy follow from the old ones.

    Attributes:
        move: The patches that came and went.
        old: The old nodes; dropped with this object once the new solver is built.
        to_new: For every old node its new number, -1 if it is gone.
        cells_old: The old leaf cells that stay, in order.
        cells_new: The same cells in the new numbering.
        came: Whether a new leaf cell came with the move.
        moved_rows: The new nodes whose row of the reduction changed.
    """

    def __init__(self, move: PatchMove, old: CompositeNodes) -> None:
        """Start from the old nodes; `CompositeNodes` fills in the rest."""
        self.move = move
        self.old = old
        empty = np.zeros(0, dtype=np.int64)
        self.to_new = empty
        self.cells_old = empty
        self.cells_new = empty
        self.came = np.zeros(0, dtype=bool)
        self.moved_rows = np.zeros(0, dtype=bool)

    def affected(
        self, nodes: CompositeNodes, moved: np.ndarray, cells: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The new and the old leaf cells (masks) whose share of an operator changed.

        Those that came or went, those with a corner in ``moved`` (a mask of the
        new nodes) and the new cells ``cells``.
        """
        new = self.came | any_corner(moved, nodes.cell_corners)
        if cells is not None:
            new |= cells
        old = np.ones(self.old.cell_span.shape[0], dtype=bool)
        old[self.cells_old] = new[self.cells_new]
        return new, old

    def reached(
        self, nodes: CompositeNodes, new: np.ndarray, old: np.ndarray
    ) -> np.ndarray:
        """The new nodes that the corners of the affected cells take their values from."""
        mask = np.zeros(nodes.num_nodes, dtype=bool)
        mask[nodes.cell_corners[new]] = True
        mask[columns_of(nodes.reduction, mask)] = True
        before = np.zeros(self.old.num_nodes, dtype=bool)
        before[self.old.cell_corners[old]] = True
        gone = self.to_new[columns_of(self.old.reduction, before)]
        mask[gone[gone >= 0]] = True
        return mask

    def cells_gone(self) -> np.ndarray:
        """The old leaf cells that are gone (a mask)."""
        gone = np.ones(self.old.cell_span.shape[0], dtype=bool)
        gone[self.cells_old] = False
        return gone


class CellChange:
    """How the leaf cells of a moved hierarchy (`CompositeCells`) follow from the old ones.

    Attributes:
        move: The patches that came and went.
        old: The old cells; dropped with this object once the new solver is built.
        to_new: For every old cell its new number, -1 if it is gone.
        source: For every new cell its old number, -1 if it came with the move.
    """

    def __init__(self, move: PatchMove, old: CompositeCells) -> None:
        """Start from the old cells; `CompositeCells` fills in the rest."""
        self.move = move
        self.old = old
        self.to_new = np.zeros(0, dtype=np.int64)
        self.source = np.zeros(0, dtype=np.int64)

    def take(self, old: np.ndarray, came: np.ndarray | bool) -> np.ndarray:
        """An array over the new cells: ``old`` for those that stay, ``came`` for the others."""
        new = np.empty((self.source.size, *old.shape[1:]), dtype=old.dtype)
        stays = self.source >= 0
        new[stays] = old[self.source[stays]]
        new[~stays] = came
        return new


def transposed_rows(
    matrix: sparse.csr_matrix, columns: np.ndarray
) -> sparse.csr_matrix:
    """The ``columns`` (a mask) of ``matrix`` as the rows of a matrix: some rows of ``M^T``."""
    integer = matrix.indices.dtype
    chosen, entries = int(np.count_nonzero(columns)), matrix.indices.size
    indptr = np.empty(chosen + 1, dtype=integer)
    indices, data = np.empty(entries, dtype=integer), np.empty(entries)
    run: Any = transpose_rows.kernel
    if integer != np.int32:  # more entries than the compiled kernel counts
        run = transpose_rows_numpy.transpose_rows
    run(
        matrix.indptr,
        matrix.indices,
        matrix.data,
        np.where(columns, np.cumsum(columns) - 1, -1),
        indptr,
        indices,
        data,
    )
    size = int(indptr[-1])
    return sparse.csr_matrix(
        (data[:size], indices[:size], indptr), shape=(chosen, int(np.shape(matrix)[0]))
    )


def rows_with(matrix: sparse.csr_matrix, columns: np.ndarray) -> np.ndarray:
    """The rows (a mask) with an entry in one of the ``columns`` (a mask)."""
    entries = np.flatnonzero(columns[matrix.indices])
    mask = np.zeros(int(np.shape(matrix)[0]), dtype=bool)
    mask[np.searchsorted(matrix.indptr, entries, side="right") - 1] = True
    return mask


def renumbering(old: np.ndarray, new: np.ndarray, to_new: np.ndarray) -> np.ndarray:
    """For each of the ``old`` numbers its place among the ``new`` ones, -1 if it is gone.

    ``old`` and ``new`` are increasing subsets of a numbering and of the next one,
    ``to_new`` the map between the two.
    """
    size = int(max(new.max(initial=-1), to_new.max(initial=-1))) + 1
    place = np.full(size + 1, -1, dtype=np.int64)  # the last for the ones that are gone
    place[new] = np.arange(new.size)
    return place[to_new[old]]


def is_identity(numbers: np.ndarray, size: int) -> bool:
    """Whether ``numbers`` maps ``size`` numbers to themselves: nothing came or went."""
    return numbers.size == size and bool((numbers == np.arange(size)).all())


def same_among_kept(old: np.ndarray, new: np.ndarray, to_new: np.ndarray) -> bool:
    """Whether the numbers that stay are in the subset ``new`` exactly if they were in ``old``.

    ``to_new`` is the new number of every old one, -1 if it is gone.
    """
    before = np.zeros(to_new.size, dtype=bool)
    before[old] = True
    size = int(max(new.max(initial=-1), to_new.max(initial=-1))) + 1
    after = np.zeros(size, dtype=bool)
    after[new] = True
    stays = to_new >= 0
    return bool((before[stays] == after[to_new[stays]]).all())


def inverse(to_new: np.ndarray, size: int) -> np.ndarray:
    """For each of ``size`` new numbers its old one, -1 if it is new."""
    result = np.full(size, -1, dtype=np.int64)
    stays = np.flatnonzero(to_new >= 0)
    result[to_new[stays]] = stays
    return result


def spliced(
    old: sparse.csr_matrix,
    fresh: sparse.csr_matrix,
    source: np.ndarray,
    columns: np.ndarray,
) -> sparse.csr_matrix:
    """The matrix with the rows ``source`` of ``old``, and those of ``fresh`` where it is -1.

    ``columns`` is the new number of every column of ``old`` (increasing, -1 for
    the columns that are gone, which no kept row may use); ``fresh`` has the
    new columns and one row for every -1, in order.
    """
    fresh = sparse.csr_matrix(fresh)
    fresh.sort_indices()
    size = int(old.indptr[-1]) + int(fresh.indptr[-1])  # at most
    integer = np.result_type(old.indices.dtype, fresh.indices.dtype)
    indptr = np.empty(source.size + 1, dtype=integer)
    indices, data = np.empty(size, dtype=integer), np.empty(size)
    run: Any = splice_rows.kernel
    if integer != np.int32:  # more entries than the compiled kernel counts
        run = splice_rows_numpy.splice_rows
    run(
        old.indptr,
        old.indices,
        old.data,
        fresh.indptr,
        fresh.indices,
        fresh.data,
        source,
        columns,
        indptr,
        indices,
        data,
    )
    size = int(indptr[-1])
    if size and indices[:size].min() < 0:
        # SciPy's compiled loops would write outside their arrays
        raise RuntimeError(
            "a row kept after a move has an entry in a column that is gone"
        )
    return sparse.csr_matrix(
        (data[:size], indices[:size], indptr),
        shape=(source.size, int(np.shape(fresh)[1])),
    )
