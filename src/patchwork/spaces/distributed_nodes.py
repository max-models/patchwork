r"""The composite nodes of a patch hierarchy held locally on each rank.

On several MPI ranks a solver that holds the rows of the nodes its patches reach
does not need the whole node space on every rank (`NodalPoisson` with a
distributed backend).  `DistributedNodes` builds, from the patches and the
patches next to them (their halos), only the leaf cells and nodes this rank
needs:

- every node is owned by the lowest rank of the leaf cells around it
  (``CompositeNodes.node_ranks``); a rank numbers the nodes it owns in lattice
  order and the global node numbers are the ranks' blocks in rank order, with
  offsets from a prefix sum (one integer per rank);
- a rank keeps the leaf cells it owns and the halo cells whose corners touch
  the nodes it needs, with the corners of hanging nodes and their parents;
- the leaf cells and hanging nodes next to the rank's patches are found from the
  patches' boxes (`LeafLattice`), only where the rank needs them; the interpolation of
  the hanging nodes is that of `CompositeNodes`.

The public attributes `owned`, `num_nodes`, `coordinates`, `lattice`,
`hanging`, `volumes` ... are the global ones when they do not cost a full node
space to answer, and otherwise are computed on demand. `deposit_owned`, `fetch`,
`node_sum`, `from_patches` and `to_patches` work from the rank's own part and what the
other ranks hold of the nodes it names. `deposit`, `evaluation` and `reduction` do so too,
but their results have the size of the whole mesh. All of them are collective.
"""

from __future__ import annotations

import itertools
import mmap
from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np
import scipy.sparse as sparse

from patchwork.spaces.boundaries import INNER, faces_of
from patchwork.spaces.leaf_lattice import (
    LeafLattice,
    alike,
    lattice_keys,
    sorted_unique,
    unique_places,
)
from patchwork.spaces.leaves import span_along, span_rows
from patchwork.spaces.owned import (
    Fetch,
    RankSum,
    _LocalView,
    _to_owners,
    raised_on_all,
)

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import AMRHierarchy, Patch

_MAX_RANK = np.iinfo(np.int64).max
#: What the deposit kernels give as the patch of a point off this rank's leaf cells.
_ELSEWHERE = -2
#: The largest finest lattice, in cells, with one map of all levels for the deposit (32 MB).
_SHARED_MAP = 1 << 22


def sparse_zeros(shape: tuple[int, ...]) -> np.ndarray:
    """int64 zeros that take memory only near the entries written, page by page.

    NumPy asks for huge pages for a large array, of 2 MB each: a few cells of every row of
    a lattice would then take the memory of the whole lattice.
    """
    count = int(np.prod(shape))
    if not count or not hasattr(mmap, "MADV_NOHUGEPAGE"):  # not Linux
        return np.zeros(shape, dtype=np.int64)
    pages = mmap.mmap(-1, 8 * count, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    try:
        pages.madvise(mmap.MADV_NOHUGEPAGE)
    except OSError:  # a kernel without huge pages
        pass
    return np.frombuffer(pages, dtype=np.int64).reshape(shape)


class _LeafMap:
    """The leaf cells of the finest lattice, looked up in the patches' boxes: their number, or -1."""

    def __init__(self, leaf: LeafLattice) -> None:
        self.leaf = leaf
        self.shape = tuple(leaf.cells.tolist())

    def __getitem__(self, index: tuple[np.ndarray, ...]) -> np.ndarray:
        patches = self.leaf.patches_at(np.column_stack(index))
        return np.where(patches >= 0, np.ravel_multi_index(index, self.shape), -1)


class DistributedNodes:
    """The local part of the composite nodes of ``hierarchy`` on every rank."""

    # Leaf cells ----------------------------------------------------------------#
    def _ranks_of_cells(self, patches: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """The rank of the leaf cells of ``patches`` at the finest-lattice ``rows``."""
        leaf = self._leaf
        row = (rows - leaf.lower[patches, 0]) // leaf.spans[patches, 0]
        return self._row_ranks[self._row_starts[patches] + row]

    def _own_grids(self) -> list[tuple[np.ndarray, ...]]:
        """The nodes and leaf cells of the parts of patches this rank holds.

        The parts of one shape together, ``k`` of them: which of the rank's parts they are,
        their patches, their first cells ``(k, ndim)``, which of their cells ``(k, *shape)``
        are leaf cells, the keys of their nodes ``(k, *(shape + 1))``, and how each node
        lies: 0 at no leaf cell of the part, 2 between leaf cells of the part only, 1 at
        some of them.
        """
        leaf, grids = self._leaf, []
        numbers, row, rows = self._own_parts
        spans = leaf.spans[numbers]
        first, last = leaf.lower[numbers] // spans, leaf.upper[numbers] // spans
        first[:, 0] += row
        last[:, 0] = first[:, 0] + rows
        shapes = last - first
        groups = alike(shapes)
        # which cells the patches of the next level cover: they hold all finer ones
        cells = [np.ones((same.size, *shapes[same[0]]), dtype=bool) for same in groups]
        view: list[np.ndarray] = [np.zeros(0)] * numbers.size
        for same, leaves in zip(groups, cells, strict=True):
            for part, block in zip(same.tolist(), leaves, strict=True):
                view[part] = block
        for level in range(leaf.finest):
            parts = np.flatnonzero(leaf.levels[numbers] == level)
            part, finer, _ = leaf.touching(
                (first * spans)[parts], (last * spans)[parts], [level + 1]
            )
            part = parts[part]
            low = np.maximum(leaf.lower[finer] // spans[part], first[part])
            high = np.minimum(leaf.upper[finer] // spans[part], last[part])
            inside = np.all(low < high, axis=1)
            part, low, high = part[inside], low[inside], high[inside]
            for k, start, stop in zip(
                part.tolist(),
                (low - first[part]).tolist(),
                (high - first[part]).tolist(),
                strict=True,
            ):
                view[k][tuple(map(slice, start, stop))] = False
        for same, leaves in zip(groups, cells, strict=True):
            some = every = np.pad(leaves, [(0, 0)] + [(1, 1)] * self.ndim)
            planes = []
            for axis in range(self.ndim):
                below = (slice(None),) * (axis + 1) + (slice(None, -1),)
                above = (slice(None),) * (axis + 1) + (slice(1, None),)
                some = some[below] | some[above]
                every = every[below] & every[above]
                plane = first[same, axis, None] + np.arange(shapes[same[0], axis] + 1)
                plane *= spans[same, axis, None]
                if self._periodic[axis]:
                    plane %= self._cells[axis]
                planes.append(plane)
            keys = leaf.grid_keys(planes)
            lies = some.astype(np.int8) + every
            grids.append((same, numbers[same], first[same], leaves, keys, lies))
        return grids

    def _cells_at(
        self, points: np.ndarray, patches: np.ndarray | None = None
    ) -> tuple[np.ndarray, ...]:
        """The leaf cells with a corner at each point: point, lower corner, patch and rank.

        ``patches`` is `LeafLattice.around` of the points, if it is known.
        """
        leaf = self._leaf
        if patches is None:
            patches = leaf.around(points)
        point, corner = np.nonzero(patches >= 0)
        patch = patches[point, corner].astype(np.int64)
        span = leaf.spans[patch]
        at_corner = np.all(points[point] % span == 0, axis=1)
        point, corner, patch = point[at_corner], corner[at_corner], patch[at_corner]
        span = span[at_corner]
        lower = leaf.wrap(points[point] - 1 + leaf.corners[corner]) // span * span
        return point, lower, patch, self._ranks_of_cells(patch, lower[:, 0])

    def _owners(self, points: np.ndarray) -> np.ndarray:
        """The owner rank of every lattice point (``_MAX_RANK`` if it is not a node)."""
        owner = np.full(len(points), _MAX_RANK, dtype=np.int64)
        point, _, _, ranks = self._cells_at(points)
        np.minimum.at(owner, point, ranks)
        return owner

    def _hanging_from(self, keys: np.ndarray) -> np.ndarray:
        """The keys of the hanging nodes that take a value from one of the nodes ``keys``."""
        leaf = self._leaf
        if leaf.finest == 0 or not keys.size:
            return np.zeros(0, dtype=np.int64)
        # a hanging node is at a corner of its cell from what it hangs from, and that at
        # one of a coarser cell: in all less than twice the largest cell at the node
        points = leaf.points(keys)
        around = leaf.around(points)
        reach = 2 * leaf.spans_of(around).max(axis=1)
        number = around.max(axis=1)
        order = np.argsort(number, kind="stable")
        starts = np.flatnonzero(np.diff(number[order], prepend=-1))
        lower = np.minimum.reduceat((points - reach)[order], starts)
        upper = np.maximum.reduceat((points + reach)[order], starts)
        found = leaf.refined_boundaries(lower, upper)
        found = found[leaf.hanging(leaf.points(found))]
        if not found.size:
            return found
        masters, rows = leaf.reduction(found)
        mine = np.isin(masters, keys, assume_unique=True)
        return found[np.asarray(rows[:, mine].getnnz(axis=1)) > 0]

    # Numbering and local space --------------------------------------------------#
    def _corner_points(self, lower: np.ndarray, span: np.ndarray) -> np.ndarray:
        """The corners of cells, wrapped into the domain, ``(m, 2**ndim, ndim)``."""
        return self._leaf.wrap(
            lower[:, None, :] + self._corners[None] * span[:, None, :]
        )

    def _resolve_global_ids(self, coords: np.ndarray, owners: np.ndarray) -> np.ndarray:
        """Global numbers of unique keys with known owner ranks (collective)."""
        keys = lattice_keys(coords, self._cells)
        result = np.empty(keys.size, dtype=np.int64)
        here = owners == self.rank
        if here.any():
            positions = np.searchsorted(self._owned_keys, keys[here])
            positions = np.minimum(positions, max(self._owned_keys.size - 1, 0))
            result[here] = self._node_offsets[self.rank] + positions
        requests: list[np.ndarray] = []
        places: list[np.ndarray] = []
        for owner in range(self.size):
            place = np.flatnonzero(owners == owner)
            places.append(place)
            requests.append(
                keys[place] if owner != self.rank else np.zeros(0, dtype=np.int64)
            )
        received = self.comm.alltoall(requests)
        replies: list[np.ndarray] = []
        for asked in received:
            if asked.size:
                pos = np.searchsorted(self._owned_keys, asked)
                pos = np.minimum(pos, max(self._owned_keys.size - 1, 0))
                replies.append(self._node_offsets[self.rank] + pos)
            else:
                replies.append(np.zeros(0, dtype=np.int64))
        answers = self.comm.alltoall(replies)
        for owner, answer in enumerate(answers):
            if answer.size:
                result[places[owner]] = answer
        return result

    def _find_boundary_local(self) -> None:
        """The boundary pieces of the local cells (domain faces and inner gaps)."""
        ndim = self.ndim
        cells = self._cells
        faces = faces_of(ndim)
        edges: dict[str, tuple[list, list, list]] = {
            face: ([], [], []) for face in (*faces, INNER)
        }
        if self.cell_lower.size:
            centre = self.cell_lower + 0.5 * span_rows(self.cell_span)
            for face, (axis, side) in faces.items():
                span = span_along(self.cell_span, axis)
                beyond = self.cell_lower[:, axis] + (span if side else -span)
                if self._periodic[axis]:
                    beyond = beyond % cells[axis]
                    at_rectangle = np.zeros(beyond.shape, dtype=bool)
                else:
                    at_rectangle = (beyond < 0) | (beyond >= cells[axis])
                where = self.cell_lower.copy()
                where[:, axis] = np.clip(beyond, 0, cells[axis] - 1)
                outside = at_rectangle
                if not self._leaf.filled:
                    outside = at_rectangle | (self._leaf.patches_at(where) < 0)
                midpoint = centre.copy()
                midpoint[:, axis] += (0.5 if side else -0.5) * span_along(
                    self.cell_span, axis
                )
                on_side = np.flatnonzero(self._corners[:, axis] == side)
                if ndim == 1:
                    on_side = np.repeat(on_side, 2)
                measure = np.prod(np.delete(self.cell_size, axis, axis=1), axis=1)
                for name, chosen in (
                    (face, np.flatnonzero(outside & at_rectangle)),
                    (INNER, np.flatnonzero(outside & ~at_rectangle)),
                ):
                    if chosen.size:
                        edges[name][0].append(self.cell_corners[chosen][:, on_side])
                        edges[name][1].append(measure[chosen])
                        edges[name][2].append(
                            self._origin + midpoint[chosen] * self._spacing
                        )
        width = max(2, 2 ** (ndim - 1))
        self._boundary = {}
        for face, (corners, measure, midpoint) in edges.items():
            if corners:
                self._boundary[face] = (
                    np.concatenate(corners).reshape(-1, width),
                    np.concatenate(measure),
                    np.concatenate(midpoint).reshape(-1, ndim),
                )
            else:
                self._boundary[face] = (
                    np.zeros((0, width), dtype=np.int64),
                    np.zeros(0),
                    np.zeros((0, ndim)),
                )

    def _build(self) -> None:
        ndim, leaf = self.ndim, self._leaf
        none = np.zeros(0, dtype=np.int64)
        grids = self._own_grids()
        # a node between leaf cells of one part of a patch is this rank's, does not hang and
        # nothing hangs from it: only the others are looked up
        inner = np.concatenate([none, *(keys[at == 2] for *_, keys, at in grids)])
        outer = sorted_unique(
            np.concatenate([none, *(keys[at == 1] for *_, keys, at in grids)])
        )
        points = leaf.points(outer)
        around = leaf.around(points)
        point, *beside = self._cells_at(points, around)
        outer_owner = np.full(outer.size, _MAX_RANK, dtype=np.int64)
        np.minimum.at(outer_owner, point, beside[-1])
        owned = outer_owner == self.rank
        mine = outer[owned]
        # in the order of the keys: the node order within a rank
        self._owned_keys = np.sort(np.concatenate((inner, mine)), kind="stable")
        counts = self.comm.allgather(int(self._owned_keys.size))
        self._node_offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        self.total_nodes = int(self._node_offsets[-1])
        self.num_nodes = self.total_nodes

        # the halo: the other ranks' cells around the owned nodes and around the nodes
        # that hang from them, whose equations go to the rows of the owned ones
        beside = [part[owned[point]] for part in beside]
        if leaf.finest > 0:
            hangs = leaf.hanging(points[owned], around[owned])
            reached = np.setdiff1d(
                self._hanging_from(mine[~hangs]), mine, assume_unique=True
            )
            _, *more = self._cells_at(leaf.points(reached))
            beside = [np.concatenate(pair) for pair in zip(beside, more, strict=True)]
        beside_lower, beside_patch, ranks = beside
        others = np.flatnonzero(ranks != self.rank)
        others = others[
            np.unique(leaf.keys(beside_lower[others]), return_index=True)[1]
        ]  # a leaf cell is known by its lower corner
        # the cells of one part after the other
        counts = np.zeros(self._own_parts[0].size, dtype=np.int64)
        for parts, _, _, leaves, *_ in grids:
            counts[parts] = np.count_nonzero(leaves.reshape(parts.size, -1), axis=1)
        starts = np.cumsum(counts) - counts
        owned_cells = int(counts.sum())
        lower = np.empty((owned_cells + others.size, ndim), dtype=np.int64)
        patch = np.empty(owned_cells + others.size, dtype=np.int64)
        lower[owned_cells:] = beside_lower[others]
        patch[owned_cells:] = beside_patch[others]
        places: list[Any] = []
        for parts, numbers, first, leaves, _, _ in grids:
            part, *cell = np.nonzero(leaves)
            place: Any = slice(starts[parts[0]], starts[parts[0]] + part.size)
            if parts.size > 1:
                count = counts[parts]
                before = starts[parts] - np.cumsum(count) + count
                place = before[part] + np.arange(part.size)
            spans = leaf.spans[numbers[part]]
            places.append(place)
            patch[place] = numbers[part]
            for axis, along in enumerate(cell):
                lower[place, axis] = (along + first[part, axis]) * spans[:, axis]
        rank = np.concatenate((np.full(owned_cells, self.rank), ranks[others]))
        span = leaf.spans[patch]

        # local nodes: the corners of the local cells and what the hanging ones hang from
        halo_corners = leaf.keys(
            self._corner_points(lower[owned_cells:], span[owned_cells:]).reshape(
                -1, ndim
            )
        )
        looked_up = sorted_unique(np.concatenate((outer, halo_corners)))
        masters, rows = leaf.reduction(looked_up)
        keys_sorted = np.sort(
            np.concatenate(
                (inner, sorted_unique(np.concatenate((looked_up, masters))))
            ),
            kind="stable",
        )
        coords_sorted = leaf.points(keys_sorted)
        self.local_keys = keys_sorted
        self.local_count = L = int(keys_sorted.size)
        self.local_lattice = coords_sorted
        place = np.searchsorted(keys_sorted, looked_up)
        master = np.searchsorted(keys_sorted, masters)
        self.local_hanging = np.zeros(L, dtype=bool)
        self.local_hanging[place] = True
        self.local_hanging[master] = False
        # the interpolation T of the local nodes; what is only hung from does not hang
        entries = rows.tocoo()
        itself = np.ones(L, dtype=bool)
        itself[place] = False
        own = np.flatnonzero(itself)
        self.local_reduction = sparse.csr_matrix(
            (
                np.concatenate((entries.data, np.ones(own.size))),
                (
                    np.concatenate((place[entries.row], own)),
                    np.concatenate((master[entries.col], own)),
                ),
            ),
            shape=(L, L),
        )

        # local cells and their corners, those of a patch from the numbers on its nodes
        self.cell_lower = lower
        self.cell_span = span[:, 0] if self._isotropic else span
        self.cell_patch = patch
        self.cell_ranks = rank
        self._local_cells = lower.shape[0]
        self.cell_corners = np.empty((self._local_cells, 2**ndim), dtype=np.int64)
        owners = np.full(L, _MAX_RANK, dtype=np.int64)
        for place, (_, _, _, leaves, keys, at) in zip(places, grids, strict=True):
            numbers = np.searchsorted(keys_sorted, keys.reshape(-1)).reshape(keys.shape)
            owners[numbers[at == 2]] = self.rank
            for k, corner in enumerate(self._corners):
                shifted = numbers[
                    (
                        slice(None),
                        *(
                            slice(c, c + n)
                            for c, n in zip(corner, leaves.shape[1:], strict=True)
                        ),
                    )
                ]
                self.cell_corners[place, k] = shifted[leaves]
        self.cell_corners[owned_cells:] = np.searchsorted(
            keys_sorted, halo_corners
        ).reshape(-1, 2**ndim)
        owners[np.searchsorted(keys_sorted, outer)] = outer_owner
        unknown = np.flatnonzero(owners == _MAX_RANK)
        owners[unknown] = self._owners(coords_sorted[unknown])
        if (owners == _MAX_RANK).any():
            raise RuntimeError("a local node has no leaf cell around it")
        self.owner_ranks = owners
        self._owned_local = np.flatnonzero(owners == self.rank)
        ghosts = np.flatnonzero(owners != self.rank)
        self.global_ids = np.empty(L, dtype=np.int64)
        # the owned nodes are in the order of their numbers
        self.global_ids[self._owned_local] = self._node_offsets[self.rank] + np.arange(
            self._owned_local.size
        )
        self.global_ids[ghosts] = self._resolve_global_ids(
            coords_sorted[ghosts], owners[ghosts]
        )
        self._owned_global = self.global_ids[self._owned_local]
        self._owned_position = np.full(L, -1, dtype=np.int64)
        self._owned_position[self._owned_local] = np.arange(self._owned_local.size)
        self._owned_slot = np.full(self._owned_local.size, -1, dtype=np.int64)
        self._owned_slot[~self.local_hanging[self._owned_local]] = np.arange(
            int(np.count_nonzero(~self.local_hanging[self._owned_local]))
        )

        spacing = self._spacing
        self._cell_size = span * spacing[None, :]
        self.logical_lower = self.cell_lower
        self.logical_span = self.cell_span
        self.local_coordinates = np.column_stack(
            [
                self.hierarchy.node_positions(self._finest, axis)[
                    coords_sorted[:, axis]
                ]
                for axis in range(ndim)
            ]
        )
        # control volumes from the local cells
        if L:
            cells_corners = 2**ndim
            weights = np.prod(self.cell_size, axis=1) / cells_corners
            self.local_volumes = np.bincount(
                self.cell_corners.reshape(-1),
                weights=np.repeat(weights, cells_corners),
                minlength=L,
            )
        else:
            self.local_volumes = np.zeros(0)
        self._find_boundary_local()

    def __init__(self, hierarchy: AMRHierarchy) -> None:
        """Build the local leaf cells, nodes, hanging constraints and boundary."""
        self.hierarchy = hierarchy
        self.comm = comm = hierarchy.comm
        self.rank = int(comm.Get_rank())
        self.size = int(comm.Get_size())
        self.ndim = ndim = hierarchy.ndim
        self._finest = finest = hierarchy.max_level
        self._cells = np.asarray(hierarchy.level_shape(finest), dtype=np.int64)
        self._periodic = tuple(bool(p) for p in hierarchy.periodic)
        self._spacing = np.array(hierarchy.spacing(finest), dtype=float)
        self._origin = np.asarray(hierarchy.lower_bound, dtype=float)
        self.mapped = False
        self._isotropic = hierarchy.isotropic
        self.logical_lower: np.ndarray = np.zeros((0, ndim), dtype=np.int64)
        self.logical_span: np.ndarray = np.zeros((0, ndim), dtype=np.int64)
        self._patches = list(hierarchy.patches)
        self._leaf = leaf = LeafLattice(hierarchy)
        self._spans = leaf.spans
        # the parts of the patches on their ranks, as `np.array_split` cuts the rows of cells
        patches = self._patches
        parts = np.array([len(patch.ranks) for patch in patches])
        ranks = np.fromiter(
            itertools.chain.from_iterable(patch.ranks for patch in patches),
            dtype=np.int64,
        )
        number = np.repeat(np.arange(parts.size), parts)
        place = np.arange(ranks.size) - np.repeat(np.cumsum(parts) - parts, parts)
        rows = (leaf.upper[:, 0] - leaf.lower[:, 0]) // leaf.spans[:, 0]
        least, more = np.divmod(rows[number], parts[number])
        count = least + (place < more)
        # the rank of every row of cells of every patch, one patch after the other
        self._row_ranks = np.repeat(ranks, count)
        self._row_starts = np.cumsum(rows) - rows
        #: The parts this rank holds: the patch, the first row of it and the rows.
        own = np.flatnonzero((ranks == self.rank) & (count > 0))
        self._own_parts = (
            number[own],
            (place * least + np.minimum(place, more))[own],
            count[own],
        )
        self._numbers = {(p.level, p.box): k for k, p in enumerate(self._patches)}
        #: Where `from_patches` takes and sends the values, for the blocks it was made for.
        self._reads: tuple[Any, ...] | None = None
        #: What `deposit` and `deposit_owned` need, made at their first call.
        self._maps: list[tuple[Any, ...]] | None = None
        self._deposit_plan: tuple[Any, ...] | None = None
        self._corners = leaf.corners
        self._build()

    def _lookup(self, *index: np.ndarray) -> np.ndarray:
        """Local numbers of local finest-lattice points, -1 where none is here."""
        coords = np.column_stack([np.asarray(axis, dtype=np.int64) for axis in index])
        for axis in range(self.ndim):
            if self._periodic[axis]:
                coords[:, axis] %= self._cells[axis]
        keys = lattice_keys(coords, self._cells)
        if not self.local_count:
            return np.full(keys.size, -1, dtype=np.int64)
        pos = np.searchsorted(self.local_keys, keys)
        pos = np.minimum(pos, self.local_count - 1)
        return np.where(self.local_keys[pos] == keys, pos, -1)

    def arm_lengths(self, nodes: np.ndarray, axis: int, step: np.ndarray) -> np.ndarray:
        """Physical distances from local ``nodes`` along ``axis`` by ``step`` lattice units."""
        return np.abs(np.asarray(step, dtype=float)) * self._spacing[axis]

    def face_pieces(self, face: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The sides of local leaf cells on a part of the boundary (local node numbers)."""
        return self._boundary[face]

    def face_edges(
        self, face: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The local cell edges on a face of a 1D or 2D mesh (see `face_pieces`)."""
        if self.ndim == 3:
            raise ValueError("a 3D boundary is made of faces: use face_pieces")
        corners, measure, midpoint = self._boundary[face]
        return corners[:, 0], corners[:, -1], measure, midpoint

    def face_nodes(self, face: str) -> np.ndarray:
        """Local numbers of the nodes on a part of the boundary."""
        return np.unique(self._boundary[face][0])

    def face_measure(self, face: str) -> np.ndarray:
        """Measure of a part of the boundary that belongs to every local node."""
        corners, measure, _ = self._boundary[face]
        share = np.zeros(self.local_count)
        np.add.at(
            share,
            corners.reshape(-1),
            np.repeat(measure / corners.shape[1], corners.shape[1]),
        )
        return share

    def mass(self, lumped: bool = True, **_: Any) -> sparse.csr_matrix:
        """The lumped node mass matrix on the local nodes."""
        if not lumped:
            raise NotImplementedError("the distributed nodes build lumped mass only")
        return sparse.csr_matrix(sparse.diags(self.local_volumes))

    # Values between owners and local nodes -------------------------------------#
    def owned_positions(self, global_ids: np.ndarray) -> np.ndarray:
        """Position in its owner's owned block (global id minus the block offset)."""
        ids = np.asarray(global_ids, dtype=np.int64)
        return ids - self._node_offsets[self.owners_of(ids)]

    def owners_of(self, global_ids: np.ndarray) -> np.ndarray:
        """The rank that owns each of the nodes ``global_ids``."""
        ids = np.asarray(global_ids, dtype=np.int64)
        return np.searchsorted(self._node_offsets, ids, side="right") - 1

    @property
    def owned_numbers(self) -> np.ndarray:
        """Global numbers of the nodes this rank owns, the hanging ones too."""
        return self._owned_global

    def local_numbers(self, owned_ids: np.ndarray) -> np.ndarray:
        """Local numbers of nodes this rank owns, from their global numbers."""
        return self._owned_local[np.asarray(owned_ids) - self._node_offsets[self.rank]]

    def query_owned_field(
        self, global_ids: np.ndarray, values_owned: np.ndarray
    ) -> np.ndarray:
        """Values of arbitrary global nodes from their owners' ``values_owned`` (collective)."""
        ids = np.asarray(global_ids, dtype=np.int64)
        owners = self.owners_of(ids)
        values = np.asarray(values_owned)
        result = np.empty(ids.size, dtype=values.dtype)
        requests, places = [], []
        for owner in range(self.size):
            place = np.flatnonzero(owners == owner)
            places.append(place)
            requests.append((ids[place] - self._node_offsets[owner]).astype(np.int64))
        received = self.comm.alltoall(requests)
        replies = []
        for positions in received:
            replies.append(
                values[positions] if positions.size else np.zeros(0, dtype=values.dtype)
            )
        answers = self.comm.alltoall(replies)
        for owner in range(self.size):
            if places[owner].size:
                result[places[owner]] = answers[owner]
        return result

    def exchange_owned_field(self, values_owned: np.ndarray) -> np.ndarray:
        """Values from the owners, for every local node (collective).

        ``values_owned`` has one entry per node this rank owns, in its global block
        order (global id ``node_offsets[rank] + position``).  Returns the values
        at every local node, asked from its owner.
        """
        values = np.asarray(values_owned)
        result = np.empty(self.local_count, dtype=values.dtype)
        requests = []
        places = []
        for owner in range(self.size):
            place = np.flatnonzero(self.owner_ranks == owner)
            places.append(place)
            positions = self.global_ids[place] - self._node_offsets[owner]
            requests.append(positions.astype(np.int64))
        received = self.comm.alltoall(requests)
        replies = []
        for positions in received:
            if positions.size:
                replies.append(values[positions])
            else:
                replies.append(np.zeros(0, dtype=values.dtype))
        answers = self.comm.alltoall(replies)
        for owner in range(self.size):
            if places[owner].size:
                result[places[owner]] = answers[owner]
        return result

    def gather_owned_field(self, values_owned: np.ndarray) -> np.ndarray:
        """All nodes' values from each rank's owned block (collective)."""
        values = np.ascontiguousarray(np.asarray(values_owned))
        if self.size == 1:
            return values.copy()
        return np.concatenate(self.comm.allgather(values))

    def owned_field(self, values_local: np.ndarray) -> np.ndarray:
        """This rank's owned values in global block order, from local node values."""
        return np.asarray(values_local)[self._owned_local]

    @property
    def coordinates(self) -> np.ndarray:
        """Physical coordinates of all nodes, in global node order (collective, cached)."""
        cached = getattr(self, "_global_coordinates", None)
        if cached is None:
            cached = self.gather_owned_field(self.local_coordinates[self._owned_local])
            self._global_coordinates = cached
        return cached

    @property
    def lattice(self) -> np.ndarray:
        """Finest-lattice coordinates of all nodes, in global node order (collective, cached)."""
        cached = getattr(self, "_global_lattice", None)
        if cached is None:
            cached = self.gather_owned_field(self.local_lattice[self._owned_local])
            self._global_lattice = cached
        return cached

    @property
    def volumes(self) -> np.ndarray:
        """Control volume of all nodes, in global node order (collective, cached)."""
        cached = getattr(self, "_global_volumes", None)
        if cached is None:
            cached = self.gather_owned_field(self.local_volumes[self._owned_local])
            self._global_volumes = cached
        return cached

    @property
    def hanging(self) -> np.ndarray:
        """Whether every node is hanging, in global node order (collective, cached)."""
        cached = getattr(self, "_global_hanging", None)
        if cached is None:
            owned = self.local_hanging[self._owned_local]
            cached = self.gather_owned_field(owned)
            self._global_hanging = cached
        return cached

    @property
    def node_ranks(self) -> np.ndarray:
        """Owner rank of every node, in global node order (collective, cached)."""
        cached = getattr(self, "_global_node_ranks", None)
        if cached is None:
            cached = self.gather_owned_field(self.owner_ranks[self._owned_local])
            self._global_node_ranks = cached
        return cached

    @property
    def owned(self) -> np.ndarray:
        """Global numbers of this rank's non-hanging owned nodes, in node order."""
        mask = ~self.local_hanging[self._owned_local]
        return self._owned_global[mask]

    @property
    def owned_nonhanging_local(self) -> np.ndarray:
        """Local indices of the non-hanging owned nodes (in ``owned`` order)."""
        return self._owned_local[~self.local_hanging[self._owned_local]]

    @property
    def owned_index(self) -> np.ndarray:
        """Every node's place in its owner's ``owned`` (-1 hanging), global node order."""
        cached = getattr(self, "_global_owned_index", None)
        if cached is None:
            cached = np.concatenate(self.comm.allgather(self._owned_slot))
            self._global_owned_index = cached
        return cached

    def _patch_node_coords(self, patch: Patch) -> tuple[np.ndarray, tuple[int, ...]]:
        """Finest-lattice coordinates and shape of the node grid of ``patch``."""
        span = self._spans[self._numbers[patch.level, patch.box]]
        axes = [
            np.arange(lo, hi + 1, dtype=np.int64) * span[axis]
            for axis, (lo, hi) in enumerate(patch.box)
        ]
        shape = tuple(axis.size for axis in axes)
        grid = np.meshgrid(*axes, indexing="ij")
        coords = np.column_stack([part.reshape(-1) for part in grid])
        for axis in range(self.ndim):
            if self._periodic[axis]:
                coords[:, axis] %= self._cells[axis]
        return coords, shape

    def _global_ids_of_coords(self, coords: np.ndarray) -> np.ndarray:
        """Global node numbers of arbitrary lattice points (collective)."""
        coords = np.asarray(coords, dtype=np.int64).reshape(-1, self.ndim)
        owners = np.full(len(coords), self.rank, dtype=np.int64)
        others = np.flatnonzero(
            ~np.isin(lattice_keys(coords, self._cells), self._owned_keys)
        )
        owners[others] = self._owners(coords[others])
        missing = owners == _MAX_RANK
        if self.size > 1:
            any_missing = max(self.comm.allgather(int(missing.any())))
        else:
            any_missing = int(missing.any())
        if any_missing:
            raise RuntimeError("a patch node is not a node of the composite mesh")
        return self._resolve_global_ids(coords, owners)

    def patch_nodes(self, patch: Patch) -> np.ndarray:
        """Global node numbers of the nodes of ``patch``, in its node shape. Collective.

        Every rank must call it equally often: for the patches of a rank, of which another
        may have more or fewer, use `nodes_of_patches`.
        """
        return self.nodes_of_patches([patch])[0]

    def nodes_of_patches(self, patches: Sequence[Patch]) -> list[np.ndarray]:
        """`patch_nodes` of each of ``patches``, any number on every rank, in one exchange.

        Collective: a rank without patches calls it with an empty list.
        """
        points = [np.zeros((0, self.ndim), dtype=np.int64)]
        shapes = []
        with raised_on_all(self.comm, "number the nodes of its patches"):
            for patch in patches:
                coords, shape = self._patch_node_coords(patch)
                points.append(coords)
                shapes.append(shape)
        ids = self._global_ids_of_coords(np.concatenate(points))
        # the parts are views of one array
        ids.flags.writeable = False
        ends = np.cumsum([len(coords) for coords in points])
        return [
            ids[start:stop].reshape(shape)
            for start, stop, shape in zip(ends[:-1], ends[1:], shapes, strict=True)
        ]

    def to_patches(self, values: np.ndarray, name: str) -> None:
        """Write node values ``(total_nodes,)`` into the node-centered field ``name``."""
        values = xp.to_numpy(values)
        patches = self.hierarchy.local_patches
        for patch, numbers in zip(patches, self.nodes_of_patches(patches), strict=True):
            array = patch.field(name)
            block = tuple(slice(b0, b1) for b0, b1 in array.layout.index_bounds)
            part = values[numbers][block]
            array.local[...] = xp.to_cupy(part) if xp.is_gpu(array.local) else part

    def _plan_reads(self, layouts: dict) -> tuple[Any, ...]:
        """The places in this rank's blocks of the nodes it gives, and in the owned ones.

        A node shared by several patches is read from the finest, the last of that level in
        the order of the patches; one that a patch holds twice, on a periodic seam, from the
        upper copy (`CompositeNodes.from_patches`): both are sent and it arrives last, as a
        patch's rows go to its ranks in increasing order. Collective.
        """
        leaf = self._leaf
        numbers, blocks = [], []
        chosen: list[np.ndarray] = []
        for patch in self.hierarchy.local_patches:
            number = self._numbers[patch.level, patch.box]
            members, replicated = layouts[number]
            chosen.append(np.zeros(0, dtype=np.int64))
            if replicated and members[0][0] != self.rank:
                numbers.append(-1)
                blocks.append(((0, 0),) * self.ndim)
                continue
            numbers.append(number)
            blocks.append(dict(members)[self.rank])
        number = np.array(numbers, dtype=np.int64)
        held = np.flatnonzero(number >= 0)
        bounds = np.array(blocks, dtype=np.int64).reshape(-1, self.ndim, 2)
        shape = bounds[..., 1] - bounds[..., 0]
        span = leaf.spans[number]
        first = leaf.lower[number] + bounds[..., 0] * span
        mine = [np.ones(sides, dtype=bool) for sides in shape.tolist()]
        # the nodes of the later patches, and of their periodic images
        block, later, shift = leaf.touching(
            first[held], (first + (shape - 1) * span)[held], range(leaf.finest + 1)
        )
        block = held[block]
        after = later > number[block]
        block, later, shift = block[after], later[after], shift[after]
        low = leaf.lower[later] - shift - first[block]
        high = leaf.upper[later] - shift - first[block]
        start = np.maximum(-(-low // span[block]), 0)
        stop = np.maximum(high // span[block] + 1, 0)
        for k, begin, end in zip(
            block.tolist(), start.tolist(), stop.tolist(), strict=True
        ):
            mine[k][tuple(map(slice, begin, end))] = False
        points = [np.zeros((0, self.ndim), dtype=np.int64)]
        for k in held.tolist():
            chosen[k] = np.flatnonzero(mine[k])
            at = np.column_stack(np.unravel_index(chosen[k], mine[k].shape))
            points.append(leaf.wrap(first[k] + at * span[k]))
        ids = self._global_ids_of_coords(np.concatenate(points))
        owners = self.owners_of(ids)
        sent = [np.flatnonzero(owners == owner) for owner in range(self.size)]
        arrived = self.comm.alltoall(
            [ids[s] - self._node_offsets[q] for q, s in enumerate(sent)]
        )
        return chosen, sent, arrived

    def from_patches(self, name: str) -> np.ndarray:
        """Node values on all nodes from the node-centered field ``name``.

        The values `CompositeNodes.from_patches` takes, from the patches this rank holds.
        Collective. Fields on the device give a device array.
        """
        if name not in self.hierarchy.field_names:
            raise KeyError(f"the hierarchy has no field {name!r}")
        centering = self.hierarchy.centering(name)
        if centering != "node":
            raise ValueError(f"field {name!r} is {centering}-centered, not node")
        self.hierarchy._needs_scalar(name, "DistributedCompositeNodes.from_patches")
        layouts = self.hierarchy._field_blocks(name)
        if self._reads is None or self._reads[0] != layouts:
            self._reads = (layouts, *self._plan_reads(layouts))
        _, chosen, sent, arrived = self._reads
        blocks = [p.field(name).local for p in self.hierarchy.local_patches]
        values = np.concatenate(
            [
                np.zeros(0),
                *(
                    xp.to_numpy(block).reshape(-1)[places]
                    for block, places in zip(blocks, chosen, strict=True)
                ),
            ]
        )
        owned = np.empty(self._owned_keys.size)
        parts = self.comm.alltoall([values[places] for places in sent])
        for places, part in zip(arrived, parts, strict=True):
            owned[places] = part
        result = self.gather_owned_field(owned)
        return xp.to_cupy(result) if any(map(xp.is_gpu, blocks)) else result

    # Points ---------------------------------------------------------------------#
    def _level_maps(self) -> list[tuple[Any, ...]]:
        """The arguments of the deposit kernels for the local leaf cells, level by level.

        As those of `CompositeNodes`. Each level is on its own lattice: a map of the finest
        one would take the memory of the whole mesh on every rank. Where that is little
        (`_SHARED_MAP`) all levels share it, one pass over the points instead of one per
        level. One more cell, number 0, lies where the map has no local cell: its corners are
        a node after the local ones, its patch is `_ELSEWHERE`.
        """
        if self._maps is None:
            from patchwork.spaces.nodes import paint_cells

            levels = []
            spans = span_rows(self.cell_span)
            units, counts = np.unique(spans, axis=0, return_counts=True)
            # the level with the most cells first; one without cells if there are none
            units = units[np.argsort(-counts, kind="stable")]
            # one map for all levels only when their spans are scalars alike
            shared = (
                np.prod(self._cells, dtype=float) <= _SHARED_MAP and self._isotropic
            )
            if shared or not len(units):
                units = np.ones((1, self.ndim), dtype=np.int64)
            for unit in units:
                if shared:
                    here = np.arange(self.cell_span.shape[0])
                    relative = spans[:, 0] // unit[0]
                else:
                    here = np.flatnonzero(np.all(spans == unit, axis=1))
                    relative = np.ones(here.size, dtype=np.int64)
                lower = self.cell_lower[here] // unit
                cells = self._cells // unit
                leaf = sparse_zeros(tuple(cells.tolist()))
                paint_cells(leaf, lower, relative, np.arange(1, here.size + 1))
                outside = np.full((1, 2**self.ndim), self.local_count)
                levels.append(
                    (
                        self._origin,
                        self._spacing * unit,
                        cells,
                        np.asarray(self._periodic, dtype=np.int64),
                        leaf,
                        np.vstack((outside, self.cell_corners[here])),
                        np.vstack((np.zeros_like(outside[:, : self.ndim]), lower)),
                        np.concatenate(([1], relative)),
                        np.concatenate(([_ELSEWHERE], self.cell_patch[here])),
                    )
                )
            self._maps = levels
        return self._maps

    def _maps_on(self, level: int, maps: tuple[Any, ...], on_device: bool) -> Any:
        """The ``maps`` of a level for the kernels, on the device if asked."""
        if on_device:
            copies = self.hierarchy._device_copies
            return copies.get(("deposit", id(self), level), maps)
        return maps

    def _point_corners(
        self, points: np.ndarray, *, logical: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The leaf cells of any points ``(ndim, k)``, from the patches' boxes.

        Returns the patch of every point (as `CompositeNodes.deposit` gives it), the keys of
        the corners of its leaf cell and their weights ``(k, 2**ndim)``, zero outside.
        """
        from patchwork.kernels.deposit_nodes_1d.deposit_nodes_1d_numpy import (
            cells_across_walls,
        )
        from patchwork.spaces.nodes import logical_points

        ndim, cells = self.ndim, self._cells
        if points.shape[0] != ndim:
            raise ValueError(
                f"points of a {ndim}D mesh are ({ndim}, k), got {points.shape}"
            )
        if not logical:
            points = logical_points(self.hierarchy, points)
        position = (points - self._origin[:, None]) / self._spacing[:, None]
        valid = ((position > -1.0e300) & (position < 1.0e300)).all(axis=0)
        cell, local = [], []
        for axis in range(ndim):
            safe = np.where(valid, position[axis], 0.0)
            if self._periodic[axis]:
                safe = safe - cells[axis] * np.floor(safe / cells[axis])
            else:
                valid &= (safe >= 0.0) & (safe <= cells[axis])
            index = np.floor(np.clip(safe, 0, cells[axis])).astype(np.int64)
            cell.append(np.minimum(index, cells[axis] - 1))
            local.append(safe)
        leaf_map = _LeafMap(self._leaf)
        number = leaf_map[tuple(cell)]
        inside = valid & (number >= 0)
        patch = np.full(valid.size, -1, dtype=np.int64)
        patch[inside] = self._leaf.patches_at(np.column_stack(cell)[inside])
        number[~valid] = 0  # takes no leaf cell across a wall
        cells_across_walls(
            number, cell, local, leaf_map, self._origin, self._spacing, cells,
            self._periodic,
        )  # fmt: skip
        valid &= number >= 0
        at = np.column_stack(np.unravel_index(number[valid], leaf_map.shape))
        span = self._spans[self._leaf.patches_at(at)]
        lower = at // span * span
        keys = np.zeros((valid.size, 1 << ndim), dtype=np.int64)
        keys[valid] = self._leaf.keys(
            self._corner_points(lower, span).reshape(-1, ndim)
        ).reshape(-1, 1 << ndim)
        weights = np.zeros(keys.shape)
        part = np.ones((lower.shape[0], 1))
        for axis in range(ndim):
            fraction = ((local[axis][valid] - lower[:, axis]) / span[:, axis])[:, None]
            part = np.hstack((part * (1.0 - fraction), part * fraction))
        weights[valid] = part
        return patch, keys, weights

    def _numbers_of(self, keys: np.ndarray) -> np.ndarray:
        """Global numbers of the nodes with the unique ``keys``, on any rank. Collective."""
        return self._global_ids_of_coords(self._leaf.points(keys))

    def _deposit_local(
        self, points: Any, charges: Any, patches: Any, logical: bool
    ) -> tuple[Any, np.ndarray, np.ndarray]:
        """This rank's points on the local nodes, and those off the local cells by key.

        Returns the charges on the local nodes (of the array type of the points), and the
        keys of the corners of the other points' leaf cells with the charges there.
        """
        from patchwork.spaces.nodes import deposit_points

        module = xp.get_array_module(points, charges)
        if patches is None:
            patches = module.empty(int(np.size(charges)), dtype=np.int64)
        charge: Any = 0.0
        away: Any = slice(None)
        # every level takes the points that those before it have left
        for level, maps in enumerate(self._level_maps()):
            some, found = points, patches
            if level:
                some = module.asarray(points)[:, away]
                found = module.empty(away.size, dtype=np.int64)
            charge = charge + deposit_points(
                self.hierarchy,
                some,
                module.asarray(charges).reshape(-1)[away],
                partial(self._maps_on, level, maps),
                self.local_count + 1,
                patches=found,
                logical=logical,
            )
            if level:
                patches[away] = found
            away = module.nonzero(patches == _ELSEWHERE)[0]
            if not away.size:
                return charge[:-1], np.zeros(0, dtype=np.int64), np.zeros(0)
        far = np.asarray(xp.to_numpy(module.asarray(points)[:, away]), dtype=float)
        value = xp.to_numpy(module.asarray(charges).reshape(-1)[away])
        found, keys, weights = self._point_corners(far, logical=logical)
        patches[away] = module.asarray(found)
        used = weights != 0.0
        corners, place = unique_places(keys[used])
        weights = (weights * np.asarray(value, dtype=float)[:, None])[used]
        return charge[:-1], corners, np.bincount(place, weights, corners.size)

    def deposit(
        self,
        points: np.ndarray,
        charges: np.ndarray,
        *,
        patches: np.ndarray | None = None,
        logical: bool = False,
    ) -> np.ndarray:
        """The charges of this rank's points on all nodes, in the distributed numbering.

        The arguments of `CompositeNodes.deposit`. Collective: a point may be off this
        rank's cells, on nodes that only another rank can number.
        """
        with raised_on_all(self.comm, "deposit its points"):
            charge, keys, more = self._deposit_local(points, charges, patches, logical)
        numbers = self._numbers_of(keys)
        module = xp.get_array_module(charge)
        result = module.zeros(self.total_nodes)
        result[module.asarray(self.global_ids)] = charge
        result[module.asarray(numbers)] += module.asarray(more)
        return result

    def _plan_deposit(self) -> tuple[Any, ...]:
        """The nodes this rank's own cells reach, ``T^T`` to them, and the sum on their owners.

        Collective.
        """
        transposed = sparse.csr_matrix(self.local_reduction.T)
        # the rank's own cells come before those of the halo
        own = int(np.count_nonzero(self.cell_ranks == self.rank))
        reached = np.zeros(self.local_count)
        reached[self.cell_corners[:own]] = 1.0
        inside = transposed @ reached > 0.0
        support = np.flatnonzero(inside)
        view = _LocalView(self)
        plan = _to_owners(view, self.global_ids[support])
        return support, transposed, plan, ~inside, view

    def _add_on_owners(self, keys: np.ndarray, values: np.ndarray) -> np.ndarray:
        """The sum over the ranks of ``values`` at nodes, on those this rank holds. Collective."""
        owners = self._owners(self._leaf.points(keys))
        parts = [np.flatnonzero(owners == rank) for rank in range(self.size)]
        arrived = self.comm.alltoall([(keys[part], values[part]) for part in parts])
        at = np.searchsorted(self._owned_keys, np.concatenate([k for k, _ in arrived]))
        weights = np.concatenate([v for _, v in arrived])
        return np.bincount(at, weights, self._owned_keys.size).astype(float)

    def deposit_owned(
        self, points: Any, charges: Any, *, patches: Any = None
    ) -> np.ndarray:
        """The charge of every rank's points on this rank's `owned` nodes; collective.

        As `CompositeNodes.deposit_owned`. Points on this rank's cells go by one exchange,
        made for the mesh at the first call; those that have not migrated yet by a second
        one, when any rank has some.
        """
        if self._deposit_plan is None:
            self._deposit_plan = self._plan_deposit()
        support, transposed, plan, outside, view = self._deposit_plan
        with raised_on_all(self.comm, "deposit its points"):
            charge, keys, more = self._deposit_local(points, charges, patches, False)
        reduced = transposed @ np.asarray(xp.to_numpy(charge), dtype=float)
        result = plan(reduced[support])
        # charge on nodes that only the halo cells reach, and of points farther away
        stray = np.flatnonzero(outside & (reduced != 0.0))
        if self.comm.allreduce(int(stray.size + keys.size)) > 0:
            masters, rows = self._leaf.reduction(keys)
            result = result + self._add_on_owners(
                np.concatenate((self.local_keys[stray], masters)),
                np.concatenate((reduced[stray], rows.T @ more)),
            )
        return view.unpack(result)

    def reduction_rows(
        self, numbers: np.ndarray
    ) -> tuple[np.ndarray, sparse.csr_matrix]:
        """The rows of ``T`` of any nodes, from their owners. Collective.

        Returns the global numbers of the nodes they use, increasing, and the weights on
        these.
        """
        numbers = np.asarray(numbers, dtype=np.int64)
        owners = self.owners_of(numbers)
        order = np.argsort(owners, kind="stable")
        bounds = np.searchsorted(owners[order], np.arange(self.size + 1))
        asked = self.comm.alltoall(
            [numbers[order[a:b]] for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
        )
        replies = []
        for ids in asked:
            rows = self.local_reduction[self.local_numbers(ids)]
            replies.append(
                (np.diff(rows.indptr), self.global_ids[rows.indices], rows.data)
            )
        # in the order of the owners
        counts, columns, data = (
            np.concatenate(parts)
            for parts in zip(*self.comm.alltoall(replies), strict=True)
        )
        used, column = np.unique(columns, return_inverse=True)
        place = (np.repeat(order, counts), column.reshape(-1))
        shape = (numbers.size, used.size)
        return used, sparse.csr_matrix((data, place), shape=shape)

    def fetch(self, wanted: Any) -> Fetch:
        """The `Fetch` of the nodes ``wanted`` from their owners; collective.

        As `CompositeNodes.fetch`, with the numbers of this space.
        """
        return Fetch(self, wanted)

    def node_sum(self, support: Any) -> RankSum:
        """The `RankSum` of this rank's values on the nodes ``support``; collective.

        As `CompositeNodes.node_sum`, with the numbers of this space.
        """
        return RankSum(self, support)

    def evaluation(self, points: np.ndarray) -> sparse.csr_matrix:
        """The composite interpolant at ``points`` ``(ndim, k)``, on all nodes: ``(k, n)``.

        As `CompositeNodes.evaluation`, with the numbers of this space. Collective: a point
        may be off this rank's cells.
        """
        with raised_on_all(self.comm, "locate its points"):
            points = self.hierarchy.as_points(np.asarray(points))
            _, keys, weights = self._point_corners(points)
        used = weights != 0.0
        nodes, place = unique_places(keys[used])
        starts = np.concatenate(([0], np.cumsum(used.sum(axis=1))))
        matrix = sparse.csr_matrix(
            (weights[used], self._numbers_of(nodes)[place], starts),
            shape=(points.shape[1], self.total_nodes),
        )
        matrix.sum_duplicates()  # a periodic axis one cell wide: a node twice
        return matrix

    @property
    def reduction(self) -> sparse.csr_matrix:
        """The interpolation T of all nodes, in their global numbers (collective, cached)."""
        cached = getattr(self, "_global_reduction", None)
        if cached is None:
            rows = self.local_reduction[self._owned_local]
            columns = self.global_ids[rows.indices]
            parts = self.comm.allgather((np.diff(rows.indptr), columns, rows.data))
            counts, columns, data = map(np.concatenate, zip(*parts, strict=True))
            starts = np.concatenate(([0], np.cumsum(counts)))
            cached = sparse.csr_matrix(
                (data, columns, starts), shape=(self.total_nodes,) * 2
            )
            cached.sort_indices()
            self._global_reduction = cached
        return cached

    @property
    def cell_size(self) -> np.ndarray:
        """Physical edge lengths of the local leaf cells, ``(m, ndim)``."""
        return self._cell_size

    @property
    def cell_centers(self) -> np.ndarray:
        """Physical centres of the local leaf cells, ``(m, ndim)``."""
        centre = self.cell_lower + 0.5 * span_rows(self.cell_span)
        return self._origin + centre * self._spacing
