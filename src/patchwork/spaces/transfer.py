r"""Edge and face values between the composite spaces and the patch fields.

A composite edge value is a line integral and a face value a flux; a patch
field of centering ``x-edge`` or ``x-face`` holds the mean tangential or normal
component on every edge or face of the patch's level (the staggered, Yee
field). `StaggeredTransfer` moves values between the two:

- ``from_patches``: every composite edge (face) is an edge (face) of the
  patches of its level; its value is the patch's mean times its length (area),
  from the finest patch that holds it, the last of the patches in their order;
- ``to_patches``: a patch edge (face) is a composite one, or is tiled by finer
  composite ones (a coarse patch under finer cells): its mean is the sum of the
  integrals over the pieces divided by their total length (area), after the
  hanging pieces are filled (``T``).

``to_patches(from_patches(...))`` leaves the patch values where the patch is
leaf unchanged and replaces those under finer patches by the means of the finer
values: the restriction of an edge or face field, as `AMRHierarchy.restrict`
does it.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import Any

import cunumpy as xp
import numpy as np
import scipy.sparse as sparse
from methodcard import method

from patchwork.mesh.hierarchy import Patch

#: Finds composite entities: ``find(axis, lower, span)`` the numbers, -1 where none.
Finder = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


@method(
    equations={
        "from_patches": r"e_k = \bar E_k\, |k|, \quad \text{from the finest patch holding } k",
        "to_patches": r"\bar E_p = \frac{\sum_{k \subset p} (T e)_k}{\sum_{k \subset p} |k|}, \quad k \text{ the composite pieces that tile } p",
    },
    assumptions=(
        "patch fields hold means (Yee components), composite vectors integrals",
        "a patch edge or face is a composite one or tiled by finer composite ones",
    ),
)
class StaggeredTransfer:
    """Moves edge or face values between a composite space and patch fields.

    Built by `CompositeEdges` and `CompositeFaces`; ``kind`` is ``"edge"`` or
    ``"face"``. A field is given per axis: ``names[a]`` holds the ``a``-edges
    (``a``-faces) of every patch.
    """

    def __init__(
        self,
        hierarchy: Any,
        kind: str,
        count: int,
        find: Finder,
        measure: np.ndarray,
        reduction: sparse.csr_matrix,
    ) -> None:
        """Keep the space's lookup; the per-patch maps are built at first use."""
        self.hierarchy = hierarchy
        self.kind = kind
        self.count = count
        self._find = find
        self.measure = measure
        self.reduction = reduction
        self._finest = max(patch.level for patch in hierarchy.patches)
        self._maps: dict[tuple, sparse.csr_matrix] = {}
        self._reads: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}

    # Geometry of the patch fields ----------------------------------------------#
    def _staggered(self, axis: int, ndim: int) -> tuple[bool, ...]:
        """Whether the points of an ``axis`` field are nodes along each axis."""
        if self.kind == "edge":
            return tuple(a != axis for a in range(ndim))
        return tuple(a == axis for a in range(ndim))

    def _span(self, level: int, axis: int) -> Any:
        """The span of a level's entities as the space's lookup takes it."""
        scale = self.hierarchy.level_scale(self._finest, level)
        if self.kind == "edge" or self.hierarchy.isotropic:
            return scale[axis]
        return np.where(np.arange(len(scale)) == axis, 0, scale)

    def _points(self, patch: Patch, axis: int) -> tuple[np.ndarray, tuple]:
        """Finest-lattice lower corners ``(k, ndim)`` and the field shape."""
        ndim = self.hierarchy.ndim
        scale = np.array(self.hierarchy.level_scale(self._finest, patch.level))
        nodal = self._staggered(axis, ndim)
        ranges = [
            np.arange(lo, hi + 1 if node else hi)
            for (lo, hi), node in zip(patch.box, nodal, strict=True)
        ]
        shape = tuple(r.size for r in ranges)
        grid = np.meshgrid(*ranges, indexing="ij")
        lower = np.stack([g.reshape(-1) for g in grid], axis=1) * scale
        return lower, shape

    def _pieces(self, axis: int, level: int) -> np.ndarray:
        """Offsets on the finest lattice of a level's pieces of an entity one level coarser."""
        ndim, ratio = self.hierarchy.ndim, self.hierarchy.level_ratio(level)
        along = [axis] if self.kind == "edge" else [a for a in range(ndim) if a != axis]
        offsets = []
        for steps in itertools.product(*(range(ratio[a]) for a in along)):
            offset = np.zeros(ndim, dtype=np.int64)
            offset[along] = steps
            offsets.append(offset)
        return np.array(offsets) * np.array(
            self.hierarchy.level_scale(self._finest, level)
        )

    def _tiling(self, patch: Patch, axis: int) -> sparse.csr_matrix:
        """The 0/1 matrix ``(k, count)`` of the composite pieces of every patch entity."""
        key = (patch.level, patch.box, axis)
        tiling = self._maps.get(key)
        if tiling is not None:
            return tiling
        ndim = self.hierarchy.ndim
        lower, _ = self._points(patch, axis)
        level = patch.level
        directions = np.full(lower.shape[0], axis)
        owners = np.arange(lower.shape[0])
        rows, columns = [], []
        while owners.size:
            found = self._find(directions, lower, self._span(level, axis))
            hit = found >= 0
            rows.append(owners[hit])
            columns.append(found[hit])
            if hit.all():
                break
            if level == self._finest:
                raise RuntimeError(
                    f"a patch {self.kind} is neither a composite {self.kind} "
                    f"nor tiled by finer ones"
                )
            level += 1
            pieces = self._pieces(axis, level)
            miss = ~hit
            lower = (lower[miss][:, None, :] + pieces[None]).reshape(-1, ndim)
            owners = np.repeat(owners[miss], len(pieces))
            directions = np.full(owners.size, axis)
        row = np.concatenate(rows)
        column = np.concatenate(columns)
        count = int(np.prod(self._points(patch, axis)[1]))
        tiling = sparse.csr_matrix(
            (np.ones(row.size), (row, column)), shape=(count, self.count)
        )
        self._maps[key] = tiling
        return tiling

    def _check(self, names: Sequence[str]) -> tuple[str, ...]:
        """The field names, one per axis, with the centering checked."""
        ndim = self.hierarchy.ndim
        if isinstance(names, str) or len(names) != ndim:
            raise ValueError(
                f"give one {self.kind} field per axis ({ndim} names), got {names!r}"
            )
        for axis, name in enumerate(names):
            wanted = f"{'xyz'[axis]}-{self.kind}"
            centering = self.hierarchy.centering(name)
            if centering != wanted:
                raise ValueError(
                    f"field {name!r} is {centering}-centered, expected {wanted}"
                )
            self.hierarchy._needs_scalar(name, f"the transfer of {self.kind} values")
        return tuple(names)

    # Transfers -----------------------------------------------------------------#
    def to_patches(self, values: Any, names: Sequence[str]) -> None:
        """Write the means of ``values`` ``(count,)`` into the patch fields ``names``."""
        names = self._check(names)
        values = np.asarray(xp.to_numpy(values), dtype=float).reshape(-1)
        if values.size != self.count:
            raise ValueError(
                f"expected the values of the {self.count} {self.kind}s, got {values.size}"
            )
        filled = self.reduction @ values
        for patch in self.hierarchy.local_patches:
            for axis, name in enumerate(names):
                tiling = self._tiling(patch, axis)
                shape = self._points(patch, axis)[1]
                mean = (tiling @ filled) / (tiling @ self.measure)
                array = patch.field(name)
                block = tuple(slice(b0, b1) for b0, b1 in array.layout.index_bounds)
                local = array.local
                local[...] = xp.get_array_module(local).asarray(
                    mean.reshape(shape)[block]
                )

    def _patch_reads(self, axis: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """For every patch, the entities read from it and their flat places in it."""
        reads = self._reads.get(axis)
        if reads is None:
            patches = self.hierarchy.patches
            holder = np.full(self.count, -1, dtype=np.int64)
            place = np.zeros(self.count, dtype=np.int64)
            for number, patch in enumerate(patches):
                lower, _ = self._points(patch, axis)
                count = lower.shape[0]
                found = self._find(
                    np.full(count, axis), lower, self._span(patch.level, axis)
                )
                hit = found >= 0
                # an exact match has the patch's span: the patches of one level hold
                # an entity, or of two where the finer is not refined along it (then
                # the finer is read); the last of them in their order is read
                holder[found[hit]] = number
                place[found[hit]] = np.nonzero(hit)[0]
            reads = [
                (np.nonzero(holder == n)[0], place[holder == n])
                for n in range(len(patches))
            ]
            self._reads[axis] = reads
        return reads

    def from_patches(self, names: Sequence[str]) -> np.ndarray:
        """The integrals ``(count,)`` of the means in the patch fields ``names``.

        Collective: every patch array is gathered (on one rank, read in
        place). Hanging entities are read like the others.
        """
        names = self._check(names)
        hierarchy = self.hierarchy
        serial = hierarchy.comm.Get_size() == 1
        means = np.full(self.count, np.nan)
        for axis, name in enumerate(names):
            for patch, (entities, place) in zip(
                hierarchy.patches, self._patch_reads(axis), strict=True
            ):
                data = (
                    patch.field(name).local if serial else hierarchy.gather(patch, name)
                )
                means[entities] = np.asarray(xp.to_numpy(data)).reshape(-1)[place]
        if np.isnan(means).any():
            raise RuntimeError(f"a composite {self.kind} is in no patch")
        return means * self.measure
