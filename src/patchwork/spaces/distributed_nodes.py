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
- hanging nodes are found at the coarse-fine interfaces next to the rank's
  patches (and its patches' direct children); their interpolation is composed
  as in `CompositeNodes`.

The public attributes `owned`, `num_nodes`, `coordinates`, `lattice`,
`hanging`, `volumes` ... are the global ones when they do not cost a full node
space to answer, and otherwise are computed on demand (or the method builds a
full `CompositeNodes` as a fallback).
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sparse

from patchwork.spaces.boundaries import INNER, faces_of

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import AMRHierarchy, Patch
    from patchwork.spaces.nodes import CompositeNodes

_MAX_RANK = np.iinfo(np.int64).max


def _corner_offsets(ndim: int) -> np.ndarray:
    """The corners of a cell, ``(2**ndim, ndim)``, the first axis varying fastest."""
    return np.array(
        [[(k >> axis) & 1 for axis in range(ndim)] for k in range(2**ndim)],
        dtype=np.int64,
    )


def _keys_of(coords: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """One int64 key per lattice point, same for periodic images."""
    key = np.zeros(coords.shape[0], dtype=np.int64)
    for axis, n in enumerate(cells):
        key = key * (int(n) + 1) + coords[:, axis]
    return key


def _decode_keys(keys: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Lattice coordinates of encoded keys (``_keys_of`` inverse)."""
    keys = np.asarray(keys, dtype=np.int64)
    coords = np.empty((keys.size, cells.size), dtype=np.int64)
    remainder = keys.copy()
    for axis in range(cells.size - 1, -1, -1):
        base = int(cells[axis]) + 1
        coords[:, axis] = remainder % base
        remainder = remainder // base
    return coords


class DistributedNodes:
    """The local part of the composite nodes of ``hierarchy`` on every rank."""

    # Patch helpers -------------------------------------------------------------#
    def _is_leaf_indices(self, patch_number: int, idx: np.ndarray) -> np.ndarray:
        """Whether patch-local cell indices ``idx`` ``(k, ndim)`` are leaf cells."""
        keep = np.ones(idx.shape[0], dtype=bool)
        for lo, hi in self._covers[patch_number]:
            inside = np.all((idx >= lo) & (idx < hi), axis=1)
            keep &= ~inside
        return keep

    def _cell_rank(self, patch_number: int, idx0: np.ndarray) -> np.ndarray:
        offset = self._patches[patch_number].box[0][0]
        return self._row_rank[patch_number][idx0 - offset]

    def _cells_from_patch_indices(
        self, patch_number: int, idx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Leaf cells of patch ``patch_number`` from local cell indices ``idx``."""
        if not idx.size:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty, empty, empty
        span = int(self._spans[patch_number])
        # within the patch box
        patch = self._patches[patch_number]
        inside = np.ones(idx.shape[0], dtype=bool)
        for axis, (lo, hi) in enumerate(patch.box):
            inside &= (idx[:, axis] >= lo) & (idx[:, axis] < hi)
        idx = idx[inside]
        if not idx.size:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty, empty, empty
        leaf = self._is_leaf_indices(patch_number, idx)
        idx = idx[leaf]
        if not idx.size:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty, empty, empty
        lower = idx * span
        span_array = np.full(idx.shape[0], span, dtype=np.int64)
        patch_array = np.full(idx.shape[0], patch_number, dtype=np.int64)
        ranks = self._cell_rank(patch_number, idx[:, 0])
        return lower, span_array, patch_array, ranks

    def _own_leaf_cells(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The leaf cells held by this rank (its patches' exposed cells)."""
        lowers, spans, patches, ranks = [], [], [], []
        for number, patch in enumerate(self._patches):
            if self.rank not in patch.ranks:
                continue
            chunks = np.array_split(np.arange(patch.shape[0]), len(patch.ranks))
            position = patch.ranks.index(self.rank)
            rows = chunks[position] + patch.box[0][0]
            if not rows.size:
                continue
            axes = [
                np.arange(rows[0], rows[-1] + 1, dtype=np.int64),
                *(
                    np.arange(patch.box[axis][0], patch.box[axis][1], dtype=np.int64)
                    for axis in range(1, self.ndim)
                ),
            ]
            grids = np.meshgrid(*axes, indexing="ij")
            idx = np.column_stack([g.reshape(-1) for g in grids])
            parts = self._cells_from_patch_indices(number, idx)
            lowers.append(parts[0])
            spans.append(parts[1])
            patches.append(parts[2])
            ranks.append(parts[3])
        nonempty = [i for i, part in enumerate(lowers) if part.size]
        if not nonempty:
            empty = np.zeros((0, self.ndim), dtype=np.int64)
            zeros = np.zeros(0, dtype=np.int64)
            return empty, zeros, zeros, zeros
        return (
            np.concatenate([lowers[i] for i in nonempty]),
            np.concatenate([spans[i] for i in nonempty]),
            np.concatenate([patches[i] for i in nonempty]),
            np.concatenate([ranks[i] for i in nonempty]),
        )

    # Candidate cells around keys -------------------------------------------------#
    def _cells_around_keys(
        self, keys_coords: np.ndarray, *, skip_own_rank: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """All leaf cells having any of ``keys_coords`` as a corner.

        Returns ``(lower, span, patch, rank)``, one per leaf cell (deduplicated).
        With ``skip_own_rank`` the cells this rank owns are left out (they are
        already in the rank's own leaf cells).
        """
        if not keys_coords.size:
            empty = np.zeros((0, self.ndim), dtype=np.int64)
            zeros = np.zeros(0, dtype=np.int64)
            return empty, zeros, zeros, zeros
        coords = np.asarray(keys_coords, dtype=np.int64)
        m = coords.shape[0]
        lower_parts: list[np.ndarray] = []
        span_parts: list[np.ndarray] = []
        patch_parts: list[np.ndarray] = []
        rank_parts: list[np.ndarray] = []
        for number, patch in enumerate(self._patches):
            if skip_own_rank and patch.ranks == (self.rank,):
                continue
            span = int(self._spans[number])
            mask = np.ones(m, dtype=bool)
            for axis in range(self.ndim):
                mask &= (coords[:, axis] % span) == 0
                lo = patch.box[axis][0] * span
                hi = patch.box[axis][1] * span
                if self._periodic[axis]:
                    if not (patch.box[axis][0] == 0 and hi == self._cells[axis]):
                        mask &= ((coords[:, axis] >= lo) & (coords[:, axis] <= hi)) | (
                            (hi == self._cells[axis]) & (coords[:, axis] == 0)
                        )
                else:
                    mask &= (coords[:, axis] >= lo) & (coords[:, axis] <= hi)
            if not mask.any():
                continue
            c = coords[mask]
            options = []
            for axis in range(self.ndim):
                n = int(self._cells[axis])
                first = c[:, axis].copy()
                valid_first = (first >= 0) & (first <= n - span)
                second = c[:, axis] - span
                if self._periodic[axis]:
                    second = second % n
                    valid_second = np.ones(c.shape[0], dtype=bool)
                else:
                    valid_second = second >= 0
                options.append(((first, valid_first), (second, valid_second)))
            for bits in itertools.product((0, 1), repeat=self.ndim):
                valid = np.ones(c.shape[0], dtype=bool)
                chosen = []
                for axis, bit in enumerate(bits):
                    lower_axis, valid_axis = options[axis][bit]
                    valid &= valid_axis
                    chosen.append(lower_axis)
                if not valid.any():
                    continue
                lower = np.column_stack([part[valid] for part in chosen])
                idx = lower // span
                parts = self._cells_from_patch_indices(number, idx)
                if skip_own_rank and parts[0].size:
                    keep = parts[3] != self.rank
                    parts = tuple(part[keep] for part in parts)
                if parts[0].size:
                    lower_parts.append(parts[0])
                    span_parts.append(parts[1])
                    patch_parts.append(parts[2])
                    rank_parts.append(parts[3])
        if not lower_parts:
            empty = np.zeros((0, self.ndim), dtype=np.int64)
            zeros = np.zeros(0, dtype=np.int64)
            return empty, zeros, zeros, zeros
        lower = np.concatenate(lower_parts)
        span = np.concatenate(span_parts)
        patch_number = np.concatenate(patch_parts)
        ranks = np.concatenate(rank_parts)
        # deduplicate cells by (patch, lower)
        key = _keys_of(lower, self._cells) * max(len(self._patches), 1) + patch_number
        _, first = np.unique(key, return_index=True)
        first = np.sort(first)
        return lower[first], span[first], patch_number[first], ranks[first]

    def _owner_ranks_of_keys(self, keys_coords: np.ndarray) -> np.ndarray:
        """The owner rank of every key (``_MAX_RANK`` if it is not a node)."""
        coords = np.asarray(keys_coords, dtype=np.int64)
        m = coords.shape[0]
        owner = np.full(m, _MAX_RANK, dtype=np.int64)
        if not m:
            return owner
        for number, patch in enumerate(self._patches):
            span = int(self._spans[number])
            mask = np.ones(m, dtype=bool)
            for axis in range(self.ndim):
                mask &= (coords[:, axis] % span) == 0
                lo = patch.box[axis][0] * span
                hi = patch.box[axis][1] * span
                if self._periodic[axis]:
                    if not (patch.box[axis][0] == 0 and hi == self._cells[axis]):
                        mask &= ((coords[:, axis] >= lo) & (coords[:, axis] <= hi)) | (
                            (hi == self._cells[axis]) & (coords[:, axis] == 0)
                        )
                else:
                    mask &= (coords[:, axis] >= lo) & (coords[:, axis] <= hi)
            if not mask.any():
                continue
            found = np.nonzero(mask)[0]
            c = coords[found]
            options = []
            for axis in range(self.ndim):
                n = int(self._cells[axis])
                first = c[:, axis].copy()
                valid_first = (first >= 0) & (first <= n - span)
                second = c[:, axis] - span
                if self._periodic[axis]:
                    second = second % n
                    valid_second = np.ones(c.shape[0], dtype=bool)
                else:
                    valid_second = second >= 0
                options.append(((first, valid_first), (second, valid_second)))
            for bits in itertools.product((0, 1), repeat=self.ndim):
                valid = np.ones(c.shape[0], dtype=bool)
                chosen = []
                for axis, bit in enumerate(bits):
                    lower_axis, valid_axis = options[axis][bit]
                    valid &= valid_axis
                    chosen.append(lower_axis)
                if not valid.any():
                    continue
                lower = np.column_stack([part[valid] for part in chosen])
                idx = lower // span
                inside = np.ones(idx.shape[0], dtype=bool)
                for axis, (lo, hi) in enumerate(patch.box):
                    inside &= (idx[:, axis] >= lo) & (idx[:, axis] < hi)
                if not inside.any():
                    continue
                idx = idx[inside]
                keys_here = found[valid][inside]
                leaf = self._is_leaf_indices(number, idx)
                if not leaf.any():
                    continue
                idx = idx[leaf]
                keys_here = keys_here[leaf]
                ranks = self._cell_rank(number, idx[:, 0])
                np.minimum.at(owner, keys_here, ranks)
        return owner

    # Hanging nodes at the coarse-fine interfaces --------------------------------#
    def _interface_constraints(self) -> None:
        """Find hanging nodes next to the coarse patches' children and their parents."""
        ndim = self.ndim
        cells = self._cells
        corner = _corner_offsets(ndim)
        slave_parts, lower_parts, span_parts, weight_parts = [], [], [], []
        for number, patch in enumerate(self._patches):
            span = int(self._spans[number])
            if span <= 1:
                continue
            children = [
                child for child in self._patches if child.level == patch.level + 1
            ]
            if not children:
                continue
            # coarse leaf cells near the children (one layer around their boxes)
            level_shape = np.asarray(
                self.hierarchy.level_shape(patch.level), dtype=np.int64
            )
            candidate_idx = []
            for child in children:
                ranges = []
                for axis, box in enumerate(child.box):
                    values = np.arange(
                        box[0] // self._ratio - 1,
                        box[1] // self._ratio + 1,
                        dtype=np.int64,
                    )
                    if self._periodic[axis]:
                        values = np.unique(values % level_shape[axis])
                    ranges.append(values)
                grids = np.meshgrid(*ranges, indexing="ij")
                candidate_idx.append(np.column_stack([g.reshape(-1) for g in grids]))
            if not candidate_idx:
                continue
            idx = np.concatenate(candidate_idx)
            inside = np.all((idx >= 0) & (idx < level_shape), axis=1)
            idx = idx[inside]
            if not idx.size:
                continue
            # unique patch cell indices
            idx_key = _keys_of(idx, level_shape)
            _, first = np.unique(idx_key, return_index=True)
            idx = idx[first]
            lower, span_array, patch_array, ranks = self._cells_from_patch_indices(
                number, idx
            )
            if not lower.size:
                continue
            # finest-lattice closure boxes of the child patches
            child_boxes = []
            for child in children:
                child_span = span // self._ratio
                lo = np.array(
                    [box[0] * child_span for box in child.box], dtype=np.int64
                )
                hi = np.array(
                    [box[1] * child_span for box in child.box], dtype=np.int64
                )
                child_boxes.append((lo, hi))
            # boundary points of the coarse cell, corners left out
            grid = np.stack(
                np.meshgrid(*([np.arange(span + 1)] * ndim), indexing="ij"), axis=-1
            ).reshape(-1, ndim)
            on_boundary = np.any((grid == 0) | (grid == span), axis=1)
            is_corner = np.all((grid == 0) | (grid == span), axis=1)
            offsets = grid[on_boundary & ~is_corner]
            if not offsets.size:
                continue
            # process in chunks of coarse cells
            chunk = max(1, 200_000 // max(offsets.shape[0], 1))
            for start in range(0, lower.shape[0], chunk):
                stop = min(start + chunk, lower.shape[0])
                c_lower = lower[start:stop]
                c_span = span_array[start:stop]
                points = c_lower[:, None, :] + offsets[None, :, :]
                inside_child = np.zeros(points.shape[:2], dtype=bool)
                for lo, hi in child_boxes:
                    in_box = np.ones(points.shape[:2], dtype=bool)
                    for axis in range(self.ndim):
                        if self._periodic[axis]:
                            n = int(self._cells[axis])
                            wrapped = points[:, :, axis] % n
                            if lo[axis] == 0 and hi[axis] == n:
                                axis_in = np.ones(wrapped.shape, dtype=bool)
                            elif hi[axis] == n:
                                axis_in = (wrapped >= lo[axis]) | (wrapped == 0)
                            else:
                                axis_in = (wrapped >= lo[axis]) & (wrapped <= hi[axis])
                        else:
                            axis_in = (points[:, :, axis] >= lo[axis]) & (
                                points[:, :, axis] <= hi[axis]
                            )
                        in_box &= axis_in
                    inside_child |= in_box
                if not inside_child.any():
                    continue
                point_flat = points[inside_child]
                offset_flat = np.broadcast_to(offsets[None, :, :], points.shape)[
                    inside_child
                ]
                lower_flat = np.broadcast_to(c_lower[:, None, :], points.shape)[
                    inside_child
                ]
                cspan_flat = np.broadcast_to(c_span[:, None], points.shape[:2])[
                    inside_child
                ]
                frac = offset_flat / cspan_flat[:, None]
                weights = np.prod(
                    np.where(
                        corner[None, :, :] == 1,
                        frac[:, None, :],
                        1.0 - frac[:, None, :],
                    ),
                    axis=2,
                )
                slave = point_flat.copy()
                for axis in range(self.ndim):
                    if self._periodic[axis]:
                        slave[:, axis] %= self._cells[axis]
                slave_parts.append(slave)
                lower_parts.append(lower_flat)
                span_parts.append(cspan_flat)
                weight_parts.append(weights)
        if not slave_parts:
            self._constraints: dict[int, int] = {}
            self._constraint_keys = np.zeros(0, dtype=np.int64)
            self._constraint_slave = np.zeros((0, self.ndim), dtype=np.int64)
            self._constraint_lower = np.zeros((0, self.ndim), dtype=np.int64)
            self._constraint_span = np.zeros(0, dtype=np.int64)
            self._constraint_weights = np.zeros((0, 2**self.ndim))
            return
        slave = np.concatenate(slave_parts)
        lower = np.concatenate(lower_parts)
        span = np.concatenate(span_parts)
        weights = np.concatenate(weight_parts)
        keys = _keys_of(slave, cells)
        # coarsest cell wins per hanging node; duplicates keep a stable order
        order = np.lexsort((-span, keys))
        keys_sorted = keys[order]
        first = np.concatenate(([True], keys_sorted[1:] != keys_sorted[:-1]))
        chosen = order[first]
        slave = slave[chosen]
        lower = lower[chosen]
        span = span[chosen]
        weights = weights[chosen]
        keys = keys[chosen]
        # only points that are actual nodes have a leaf cell around them
        owners = self._owner_ranks_of_keys(slave)
        exists = owners != _MAX_RANK
        slave = slave[exists]
        lower = lower[exists]
        span = span[exists]
        weights = weights[exists]
        keys = keys[exists]
        self._constraint_keys = keys
        self._constraint_slave = slave
        self._constraint_lower = lower
        self._constraint_span = span
        self._constraint_weights = weights
        self._constraints = {int(k): i for i, k in enumerate(keys)}

    def _prepare_masters(self) -> None:
        """Master node keys and coordinates of every constraint, once."""
        if hasattr(self, "_constraint_master_keys"):
            return
        if not self._constraint_keys.size:
            self._constraint_master_keys = np.zeros((0, 2**self.ndim), dtype=np.int64)
            self._constraint_master_coords = np.zeros(
                (0, 2**self.ndim, self.ndim), dtype=np.int64
            )
            return
        coords = (
            self._constraint_lower[:, None, :]
            + self._corners[None, :, :] * self._constraint_span[:, None, None]
        )
        for axis in range(self.ndim):
            if self._periodic[axis]:
                coords[:, :, axis] %= self._cells[axis]
        self._constraint_master_coords = coords
        master_keys = _keys_of(coords.reshape(-1, self.ndim), self._cells).reshape(
            coords.shape[:2]
        )
        self._constraint_master_keys = master_keys
        if self._constraint_keys.size:
            flat = master_keys.reshape(-1)
            pos = np.minimum(
                np.searchsorted(self._constraint_keys, flat),
                self._constraint_keys.size - 1,
            )
            self._constraint_master_hanging = (
                self._constraint_keys[pos] == flat
            ).reshape(master_keys.shape)
        else:
            self._constraint_master_hanging = np.zeros(master_keys.shape, dtype=bool)

    def _immediate_masters(self, key: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Master node keys, weights and lattice coordinates of ``key``'s constraint."""
        self._prepare_masters()
        index = self._constraints[int(key)]
        return (
            self._constraint_master_keys[index],
            self._constraint_weights[index],
            self._constraint_master_coords[index],
        )

    def _compose(
        self,
        key: int,
        cache: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The non-hanging masters of a node, composed through hanging masters."""
        if cache is None:
            cache = {}
        cached = cache.get(key)
        if cached is not None:
            return cached
        if key not in self._constraints:
            result = (np.array([int(key)], dtype=np.int64), np.ones(1))
            cache[key] = result
            return result
        self._prepare_masters()
        index = self._constraints[key]
        masters = self._constraint_master_keys[index]
        weights = self._constraint_weights[index]
        hanging = self._constraint_master_hanging[index]
        if not hanging.any():
            nonzero = weights != 0.0
            result = (masters[nonzero].astype(np.int64), weights[nonzero].copy())
            cache[key] = result
            return result
        combined: dict[int, float] = {}
        for mk, weight, is_hanging in zip(masters, weights, hanging, strict=True):
            if weight == 0.0:
                continue
            if is_hanging:
                sub_keys, sub_weights = self._compose(int(mk), cache)
                for k, w in zip(sub_keys, sub_weights, strict=True):
                    combined[int(k)] = combined.get(int(k), 0.0) + float(
                        weight
                    ) * float(w)
            else:
                combined[int(mk)] = combined.get(int(mk), 0.0) + float(weight)
        keys = np.array([k for k, v in combined.items() if v != 0.0], dtype=np.int64)
        values = np.array([combined[int(k)] for k in keys], dtype=float)
        result = (keys, values)
        cache[key] = result
        return result

    def _depends_on(self, key: int, target: set[int], memo: dict[int, bool]) -> bool:
        """Whether a hanging node's composed row has a nonzero weight on ``target``."""
        if key in memo:
            return memo[key]
        if key not in self._constraints:
            answer = False
        else:
            masters, weights, _ = self._immediate_masters(key)
            answer = False
            for mk, weight in zip(masters, weights, strict=True):
                if weight == 0.0:
                    continue
                mk_int = int(mk)
                if mk_int in target:
                    # a target is a non-hanging node (owned_nonanh) by construction
                    answer = True
                    break
                if mk_int in self._constraints and self._depends_on(
                    mk_int, target, memo
                ):
                    answer = True
                    break
        memo[key] = answer
        return answer

    # Numbering and local space --------------------------------------------------#
    def _unique_corners(
        self, lower: np.ndarray, span: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Unique corner keys and lattice coordinates of a set of cells."""
        if not lower.size:
            return np.zeros(0, dtype=np.int64), np.zeros((0, self.ndim), dtype=np.int64)
        corner = self._corners
        key_parts = []
        for each_span in np.unique(span):
            selected = lower[span == each_span]
            coords = selected[:, None, :] + corner[None, :, :] * int(each_span)
            for axis in range(self.ndim):
                if self._periodic[axis]:
                    coords[:, :, axis] %= self._cells[axis]
            keys = _keys_of(coords.reshape(-1, self.ndim), self._cells)
            del coords
            keys.sort()
            keep = np.empty(keys.size, dtype=bool)
            keep[0] = True
            if keys.size > 1:
                keep[1:] = keys[1:] != keys[:-1]
            key_parts.append(keys[keep])
        keys = np.concatenate(key_parts)
        if len(key_parts) > 1 and keys.size > 1:
            keys.sort()
            keep = np.empty(keys.size, dtype=bool)
            keep[0] = True
            keep[1:] = keys[1:] != keys[:-1]
            keys = keys[keep]
        return keys, _decode_keys(keys, self._cells)

    def _combine_cells(
        self,
        parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Concatenate leaf cell parts and drop duplicates (same patch and lower)."""
        parts = [part for part in parts if part[0].size]
        if not parts:
            return (
                np.zeros((0, self.ndim), dtype=np.int64),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int64),
            )
        lower = np.concatenate([part[0] for part in parts])
        span = np.concatenate([part[1] for part in parts])
        patch = np.concatenate([part[2] for part in parts])
        rank = np.concatenate([part[3] for part in parts])
        key = _keys_of(lower, self._cells) * max(len(self._patches), 1) + patch
        _, first = np.unique(key, return_index=True)
        first = np.sort(first)
        return lower[first], span[first], patch[first], rank[first]

    def _resolve_global_ids(self, coords: np.ndarray, owners: np.ndarray) -> np.ndarray:
        """Global numbers of unique keys with known owner ranks (collective)."""
        keys = _keys_of(coords, self._cells)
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
            base_span = self._base_span
            centre = self.cell_lower + 0.5 * self.cell_span[:, None]
            for face, (axis, side) in faces.items():
                beyond = self.cell_lower[:, axis] + (
                    self.cell_span if side else -self.cell_span
                )
                if self._periodic[axis]:
                    beyond = beyond % cells[axis]
                    at_rectangle = np.zeros(beyond.shape, dtype=bool)
                else:
                    at_rectangle = (beyond < 0) | (beyond >= cells[axis])
                where = self.cell_lower.copy()
                where[:, axis] = np.clip(beyond, 0, cells[axis] - 1)
                base_cell = where // base_span
                inside = np.zeros(base_cell.shape[0], dtype=bool)
                for lo, hi in self._base_boxes:
                    inside |= np.all((base_cell >= lo) & (base_cell < hi), axis=1)
                outside = at_rectangle | ~inside
                midpoint = centre.copy()
                midpoint[:, axis] += (0.5 if side else -0.5) * self.cell_span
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
        ndim = self.ndim
        # the cells this rank holds, and its owned nodes from their corners
        own_cells = self._own_leaf_cells()
        own_cells = self._combine_cells([own_cells])
        own_keys, own_coords = self._unique_corners(own_cells[0], own_cells[1])
        if own_keys.size:
            own_owner = (
                np.zeros(own_keys.size, dtype=np.int64)
                if self.rank == 0
                else self._owner_ranks_of_keys(own_coords)
            )
            mine = own_owner == self.rank
            owned_keys = own_keys[mine]
            owned_coords = own_coords[mine]
        else:
            own_owner = np.zeros(0, dtype=np.int64)
            owned_keys = np.zeros(0, dtype=np.int64)
            owned_coords = np.zeros((0, ndim), dtype=np.int64)
        # sort by key; the node order within a rank
        order = np.argsort(owned_keys)
        owned_keys = owned_keys[order]
        owned_coords = owned_coords[order]
        self._owned_keys = owned_keys
        counts = self.comm.allgather(int(owned_keys.size))
        self._node_offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        self.total_nodes = int(self._node_offsets[-1])
        self.num_nodes = self.total_nodes

        self._interface_constraints()
        constraint_keys = self._constraint_keys
        self._owned_hanging = np.isin(owned_keys, constraint_keys)
        owned_nonanh = owned_keys[~self._owned_hanging]
        support_idx = []
        if owned_nonanh.size:
            target = {int(k) for k in owned_nonanh}
            memo: dict[int, bool] = {}
            for idx, key in enumerate(constraint_keys):
                if self._depends_on(int(key), target, memo):
                    support_idx.append(idx)
        self._support_slave_keys = constraint_keys[support_idx]
        support_coords = self._constraint_slave[support_idx]

        # local cells: own cells plus halo cells around owned and support keys
        halo_owned = self._cells_around_keys(owned_coords, skip_own_rank=True)
        halo_support = self._cells_around_keys(support_coords, skip_own_rank=True)
        halo_cells = self._combine_cells([halo_owned, halo_support])
        lower, span, patch, rank = self._combine_cells([own_cells, halo_cells])

        # local nodes: corners of the local cells, closed under hanging parents
        halo_keys, halo_coords = self._unique_corners(halo_cells[0], halo_cells[1])
        if own_keys.size and halo_keys.size:
            node_keys = np.concatenate([own_keys, halo_keys])
            node_coords = np.concatenate([own_coords, halo_coords], axis=0)
            order_nodes0 = np.argsort(node_keys)
            node_keys = node_keys[order_nodes0]
            node_coords = node_coords[order_nodes0]
            keep_first = np.concatenate(([True], node_keys[1:] != node_keys[:-1]))
            node_keys = node_keys[keep_first]
            node_coords = node_coords[keep_first]
        elif own_keys.size:
            node_keys, node_coords = own_keys, own_coords
        else:
            node_keys, node_coords = halo_keys, halo_coords
        compose_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        constraint_count = constraint_keys.size
        if node_keys.size and constraint_count:
            cpos = np.searchsorted(constraint_keys, node_keys)
            cpos_clamped = np.minimum(cpos, constraint_count - 1)
            hanging_mask = (cpos < constraint_count) & (
                constraint_keys[cpos_clamped] == node_keys
            )
        else:
            hanging_mask = np.zeros(node_keys.size, dtype=bool)
        composed_for_local: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if constraint_count and node_keys.size:
            master_parts = []
            for idx in np.flatnonzero(hanging_mask):
                key = int(node_keys[idx])
                entry = self._compose(key, compose_cache)
                composed_for_local[key] = entry
                master_parts.append(entry[0])
            if master_parts:
                candidates = np.unique(np.concatenate(master_parts))
                if candidates.size:
                    probe = np.searchsorted(node_keys, candidates)
                    clamped = np.minimum(probe, node_keys.size - 1)
                    absent = probe >= node_keys.size
                    present_mask = ~absent & (node_keys[clamped] == candidates)
                    new_keys = candidates[~present_mask]
                else:
                    new_keys = np.zeros(0, dtype=np.int64)
                if new_keys.size:
                    new_coords = _decode_keys(new_keys, self._cells)
                    all_keys = np.concatenate([node_keys, new_keys])
                    all_coords = np.concatenate([node_coords, new_coords], axis=0)
                    all_hanging = np.concatenate(
                        [hanging_mask, np.zeros(new_keys.size, dtype=bool)]
                    )
                    order_nodes = np.argsort(all_keys)
                    node_keys = all_keys[order_nodes]
                    node_coords = all_coords[order_nodes]
                    hanging_mask = all_hanging[order_nodes]
        keys_sorted = node_keys
        coords_sorted = node_coords
        self.local_keys = keys_sorted
        self.local_count = L = int(keys_sorted.size)
        self.local_lattice = coords_sorted
        self.local_hanging = hanging_mask.astype(bool, copy=True)
        # owner ranks: reuse the owners already found for own-cell corners
        owners = np.full(L, _MAX_RANK, dtype=np.int64)
        if L:
            if own_keys.size:
                opos = np.searchsorted(own_keys, keys_sorted)
                opos_c = np.minimum(opos, own_keys.size - 1)
                known = (opos < own_keys.size) & (own_keys[opos_c] == keys_sorted)
                owners[known] = own_owner[opos_c[known]]
            unknown = np.flatnonzero(owners == _MAX_RANK)
            if unknown.size:
                owners[unknown] = self._owner_ranks_of_keys(coords_sorted[unknown])
        if L and (owners == _MAX_RANK).any():
            raise RuntimeError("a local node has no leaf cell around it")
        self.owner_ranks = owners
        self.global_ids = self._resolve_global_ids(coords_sorted, owners)
        self._key_to_local_keys = keys_sorted
        self._owned_local = np.flatnonzero(owners == self.rank)
        self._owned_global = self.global_ids[self._owned_local]
        self._owned_position = np.full(L, -1, dtype=np.int64)
        self._owned_position[self._owned_local] = np.arange(self._owned_local.size)
        self._owned_slot = np.full(self._owned_local.size, -1, dtype=np.int64)
        self._owned_slot[~self.local_hanging[self._owned_local]] = np.arange(
            int(np.count_nonzero(~self.local_hanging[self._owned_local]))
        )

        # local cells and their corners
        self.cell_lower = lower
        self.cell_span = span
        self.cell_patch = patch
        self.cell_ranks = rank
        self._local_cells = lower.shape[0]
        if L:
            corner = self._corners
            corners = lower[:, None, :] + corner[None, :, :] * span[:, None, None]
            for axis in range(ndim):
                if self._periodic[axis]:
                    corners[:, :, axis] %= self._cells[axis]
            corner_keys = _keys_of(corners.reshape(-1, ndim), self._cells)
            pos = np.searchsorted(self.local_keys, corner_keys)
            pos = np.minimum(pos, L - 1)
            found = np.where(self.local_keys[pos] == corner_keys, pos, -1).reshape(
                corners.shape[:2]
            )
            if (found < 0).any():
                raise RuntimeError("a local corner is not a local node")
            self.cell_corners = found
        else:
            self.cell_corners = np.zeros((0, 2**ndim), dtype=np.int64)
        spacing = self._spacing
        cell_size = span[:, None] * spacing[None, :]
        cell_centers = (
            self._origin[None, :] + (lower + 0.5 * span[:, None]) * spacing[None, :]
        )
        self.local_cell_size = cell_size
        self.local_cell_centers = cell_centers
        self.logical_lower = self.cell_lower
        self.logical_span = self.cell_span
        self.local_coordinates = self._origin[None, :] + (
            coords_sorted * spacing[None, :]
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
        # the local interpolation T (non-hanging rows identity, hanging rows composed)
        rows_parts, cols_parts, data_parts = [], [], []
        nonhanging = np.flatnonzero(~self.local_hanging)
        if nonhanging.size:
            rows_parts.append(nonhanging)
            cols_parts.append(nonhanging)
            data_parts.append(np.ones(nonhanging.size))
        hanging_indices = np.flatnonzero(self.local_hanging)
        if hanging_indices.size:
            hanging_rows, hanging_masters, hanging_weights = [], [], []
            for i in hanging_indices:
                key_int = int(keys_sorted[i])
                entry = composed_for_local.get(key_int)
                if entry is None:
                    entry = self._compose(key_int, compose_cache)
                masters, weights = entry
                hanging_rows.append(np.full(masters.size, int(i), dtype=np.int64))
                hanging_masters.append(masters)
                hanging_weights.append(weights)
            rows_parts.append(np.concatenate(hanging_rows))
            master_all = np.concatenate(hanging_masters)
            cols_parts.append(np.searchsorted(keys_sorted, master_all))
            data_parts.append(np.concatenate(hanging_weights))
        if rows_parts:
            rows_array = np.concatenate(rows_parts)
            cols_array = np.concatenate(cols_parts)
            data_array = np.concatenate(data_parts)
        else:
            rows_array = cols_array = np.zeros(0, dtype=np.int64)
            data_array = np.zeros(0)
        self.local_reduction = sparse.csr_matrix(
            (data_array, (rows_array, cols_array)), shape=(L, L)
        )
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
        self._ratio = ratio = int(hierarchy.refinement_ratio)
        self.mapped = False
        self.logical_lower: np.ndarray = np.zeros((0, ndim), dtype=np.int64)
        self.logical_span: np.ndarray = np.zeros((0, ndim), dtype=np.int64)
        self._full_to_dist = np.zeros(0, dtype=np.int64)
        self._dist_to_full = np.zeros(0, dtype=np.int64)
        self._patches = list(hierarchy.patches)
        self._spans = np.array(
            [ratio ** (finest - p.level) for p in self._patches], dtype=np.int64
        )
        self._covers: list[list[tuple[np.ndarray, np.ndarray]]] = []
        self._row_rank: list[np.ndarray] = []
        for patch in self._patches:
            covers = []
            for child in self._patches:
                if child.level == patch.level + 1:
                    lo = np.array(
                        [box[0] // ratio for box in child.box], dtype=np.int64
                    )
                    hi = np.array(
                        [box[1] // ratio for box in child.box], dtype=np.int64
                    )
                    covers.append((lo, hi))
            self._covers.append(covers)
            chunks = np.array_split(np.arange(patch.shape[0]), len(patch.ranks))
            self._row_rank.append(
                np.repeat(
                    np.array(patch.ranks, dtype=np.int64),
                    np.array([chunk.size for chunk in chunks], dtype=np.int64),
                )
            )
        self._base_boxes = [
            (
                np.array([box[0] for box in patch.box], dtype=np.int64),
                np.array([box[1] for box in patch.box], dtype=np.int64),
            )
            for patch in self._patches
            if patch.level == 0
        ]
        self._base_span = ratio**finest
        self._corners = _corner_offsets(ndim)
        self._build()

    def _lookup(self, *index: np.ndarray) -> np.ndarray:
        """Local numbers of local finest-lattice points, -1 where none is here."""
        coords = np.column_stack([np.asarray(axis, dtype=np.int64) for axis in index])
        for axis in range(self.ndim):
            if self._periodic[axis]:
                coords[:, axis] %= self._cells[axis]
        keys = _keys_of(coords, self._cells)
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
        owner = np.searchsorted(self._node_offsets, ids, side="right") - 1
        return ids - self._node_offsets[owner]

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
        owners = np.searchsorted(self._node_offsets, ids, side="right") - 1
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

    # Compatibility API with a full CompositeNodes --------------------------------#
    def _full_maps(self) -> None:
        """A full `CompositeNodes` and the permutations between its numbering and the distributed one."""
        if getattr(self, "_full_nodes", None) is not None:
            return
        from patchwork.spaces.nodes import CompositeNodes

        full = CompositeNodes(self.hierarchy)
        our_lattice = self.lattice
        our_keys = _keys_of(our_lattice, self._cells)
        order = np.argsort(our_keys)
        sorted_our = our_keys[order]
        full_keys = _keys_of(full.lattice, self._cells)
        pos = np.searchsorted(sorted_our, full_keys)
        if np.any(pos >= sorted_our.size) or np.any(
            sorted_our[np.minimum(pos, sorted_our.size - 1)] != full_keys
        ):
            raise RuntimeError("the distributed and full node numbering disagree")
        full_to_dist = order[pos].astype(np.int64)
        dist_to_full = np.empty_like(full_to_dist)
        dist_to_full[full_to_dist] = np.arange(full_to_dist.size, dtype=np.int64)
        self._full_nodes = full
        self._full_to_dist = full_to_dist
        self._dist_to_full = dist_to_full

    def _require_full(self) -> CompositeNodes:
        """The full `CompositeNodes` of the compatibility paths, built if needed."""
        self._full_maps()
        full: CompositeNodes | None = getattr(self, "_full_nodes", None)
        if full is None:  # pragma: no cover - `_full_maps` sets it
            raise RuntimeError("the full nodes were not built")
        return full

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
        number = next(
            i
            for i, item in enumerate(self._patches)
            if item.level == patch.level and item.box == patch.box
        )
        span = int(self._spans[number])
        axes = [np.arange(lo, hi + 1, dtype=np.int64) * span for lo, hi in patch.box]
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
        owners = self._owner_ranks_of_keys(coords)
        missing = owners == _MAX_RANK
        if self.size > 1:
            any_missing = max(self.comm.allgather(int(missing.any())))
        else:
            any_missing = int(missing.any())
        if any_missing:
            raise RuntimeError("a patch node is not a node of the composite mesh")
        return self._resolve_global_ids(coords, owners)

    def patch_nodes(self, patch: Patch) -> np.ndarray:
        """Global node numbers of the nodes of ``patch``, in its node shape."""
        coords, shape = self._patch_node_coords(patch)
        ids = self._global_ids_of_coords(coords).reshape(shape)
        ids.flags.writeable = False
        return ids

    def to_patches(self, values: np.ndarray, name: str) -> None:
        """Write node values ``(total_nodes,)`` into the node-centered field ``name``."""
        values = np.asarray(values)
        patches = self.hierarchy.local_patches
        coords_list = []
        shapes = []
        for patch in patches:
            coords, shape = self._patch_node_coords(patch)
            coords_list.append(coords)
            shapes.append(shape)
        if coords_list:
            all_coords = np.concatenate(coords_list)
        else:
            all_coords = np.zeros((0, self.ndim), dtype=np.int64)
        ids = self._global_ids_of_coords(all_coords)
        offset = 0
        for patch, shape in zip(patches, shapes, strict=True):
            size = int(np.prod(shape))
            local_ids = ids[offset : offset + size].reshape(shape)
            offset += size
            array = patch.field(name)
            block = tuple(slice(b0, b1) for b0, b1 in array.layout.index_bounds)
            array.local[...] = values[local_ids][block]

    def from_patches(self, name: str) -> np.ndarray:
        """Node values on all nodes from the node-centered field ``name``."""
        full_values = self._require_full().from_patches(name)
        result = np.empty(self.total_nodes, dtype=full_values.dtype)
        result[self._full_to_dist] = full_values
        return result

    def deposit(
        self,
        points: np.ndarray,
        charges: np.ndarray,
        *,
        patches: np.ndarray | None = None,
        logical: bool = False,
    ) -> np.ndarray:
        """The deposited charges on all nodes, in the distributed numbering."""
        values = self._require_full().deposit(
            points, charges, patches=patches, logical=logical
        )
        result = np.empty(self.total_nodes, dtype=values.dtype)
        result[self._full_to_dist] = values
        return result

    def deposit_owned(
        self, points: Any, charges: Any, *, patches: Any = None
    ) -> np.ndarray:
        """The deposited charge on this rank's non-hanging owned nodes."""
        full = self._require_full()
        values = full.deposit_owned(points, charges, patches=patches)
        full_owned = full.owned
        dist_ids = self._full_to_dist[full_owned]
        # order the full owned values as this rank's owned nodes
        order = np.argsort(dist_ids)
        ordered_ids = dist_ids[order]
        owned = self.owned
        if not np.array_equal(ordered_ids, owned):
            raise RuntimeError("owned node numbering mismatch")
        return np.asarray(values)[order]

    def _wanted_ids(self, wanted: Any) -> np.ndarray:
        """Validate node numbers in the distributed numbering."""
        ids = np.asarray(wanted, dtype=np.int64).reshape(-1)
        bad = (ids < 0) | (ids >= self.total_nodes)
        if bad.any():
            raise IndexError(
                f"node {int(ids[bad][0])} is not one of the {self.total_nodes} nodes"
            )
        return ids

    def fetch(self, wanted: Any) -> Any:
        """A fetch of the values at ``wanted`` (distributed node numbers)."""
        wanted_ids = self._wanted_ids(wanted)
        full = self._require_full()
        serial_wanted = self._dist_to_full[wanted_ids].astype(np.int64)
        full_fetch = full.fetch(serial_wanted)
        # from this rank's full owned order to the distributed owned order
        full_owned = full.owned
        dist_ids = self._full_to_dist[full_owned]
        positions = np.searchsorted(self.owned, dist_ids)
        dist_nodes_owned = self.owned

        class _Fetch:
            def __init__(self) -> None:
                self.wanted = wanted_ids
                self.needed = full_fetch.needed

            def __call__(self, values: Any) -> np.ndarray:
                values = np.ascontiguousarray(np.asarray(values, dtype=float)).reshape(
                    -1
                )
                if values.size != dist_nodes_owned.size:
                    raise ValueError(
                        f"expected the values of the {dist_nodes_owned.size} owned nodes, "
                        f"got {values.size}"
                    )
                return full_fetch(values[positions])

        return _Fetch()

    def node_sum(self, support: Any) -> Any:
        """A rank sum of values on ``support`` (distributed node numbers)."""
        support_ids = self._wanted_ids(support)
        if np.unique(support_ids).size != support_ids.size:
            raise ValueError("the support of a sum names a node twice")
        full = self._require_full()
        serial_support = self._dist_to_full[support_ids].astype(np.int64)
        plan = full.node_sum(serial_support)
        full_owned = full.owned
        dist_ids = self._full_to_dist[full_owned]
        positions = np.searchsorted(self.owned, dist_ids)
        owned_count = self.owned.size

        class _Sum:
            def __init__(self) -> None:
                self.support = support_ids

            def __call__(self, values: Any) -> np.ndarray:
                values = np.ascontiguousarray(np.asarray(values, dtype=float)).reshape(
                    -1
                )
                if values.size != support_ids.size:
                    raise ValueError(
                        f"expected the values of the {support_ids.size} support nodes, "
                        f"got {values.size}"
                    )
                return plan(values)

            def to_owned(self, values: Any) -> np.ndarray:
                values = np.ascontiguousarray(np.asarray(values, dtype=float)).reshape(
                    -1
                )
                if values.size != support_ids.size:
                    raise ValueError(
                        f"expected the values of the {support_ids.size} support nodes, "
                        f"got {values.size}"
                    )
                result = plan.to_owned(values)
                # full owned order -> distributed owned order
                out = np.empty(owned_count, dtype=result.dtype)
                out[positions] = result
                return out

        return _Sum()

    def evaluation(self, points: np.ndarray) -> sparse.csr_matrix:
        """The composite interpolant at points, with columns in distributed node numbers."""
        full = self._require_full()
        matrix = full.evaluation(points).tocoo()
        columns = self._full_to_dist[matrix.col]
        return sparse.csr_matrix(
            (matrix.data, (matrix.row, columns)),
            shape=(int(points.shape[1]), self.total_nodes),
        )

    @property
    def reduction(self) -> sparse.csr_matrix:
        """The interpolation T in distributed global node numbers (collective, full)."""
        cached = getattr(self, "_global_reduction", None)
        if cached is None:
            full = self._require_full()
            T = sparse.csr_matrix(full.reduction)
            # renumber rows and columns: serial -> distributed
            # T_dist[i_dist, j_dist] = T_serial[dist_to_full[i_dist], dist_to_full[j_dist]]
            T = T[self._dist_to_full][:, self._dist_to_full].tocsr()
            self._global_reduction = T
            cached = T
        return cached

    @property
    def cell_size(self) -> np.ndarray:
        """Physical edge lengths of the local leaf cells, ``(m, ndim)``."""
        return self.local_cell_size

    @property
    def cell_centers(self) -> np.ndarray:
        """Physical centres of the local leaf cells, ``(m, ndim)``."""
        return self.local_cell_centers
