"""The cell space of a patch hierarchy: the lowest-order L² (Q0) space.

One value per *leaf cell* (a cell of a patch that no finer patch covers).
`CompositeCells` holds the leaf cells, their volumes, the faces between them
(with their areas) and the maps to and from the patches, in the Cartesian plane
or the axisymmetric r–z plane; `cell_body` makes a body of leaf cells. The
operators on these cells are `patchwork.solvers.cell_operator.CellOperator`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np
from methodcard import method

from patchwork.spaces.boundaries import EmbeddedDirichlet, EmbeddedFloating
from patchwork.spaces.leaves import leaf_cells, span_along, span_rows
from patchwork.spaces.moves import inverse

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import AMRHierarchy
    from patchwork.spaces.moves import CellChange

#: A coefficient or source on the leaf cells: a number, an array over the cells,
#: or a function of the cell-centre coordinates: ``(x,)`` in 1D, ``(x, y)`` in 2D
#: (``(r, z)`` in r–z).
CellValue = float | complex | np.ndarray | Callable[..., Any]


@method(
    equations={
        "leaf_cells": r"\text{leaf} = \text{cells of a patch that no finer patch covers}, \qquad \text{span} = r^{L_\mathrm{max} - L} \text{ lattice cells}",
        "volumes": r"V_i = \Delta x\,\Delta y \ \text{(plane)}, \qquad V_i = 2\pi r_c\,\Delta r\,\Delta z \ \text{(}r\text{–}z\text{)}",
        "face_areas": r"A_f = t_1 - t_0 \ \text{(plane)}, \qquad A_{r} = 2\pi r_f (z_1 - z_0), \quad A_{z} = \pi (r_1^2 - r_0^2) \ \text{(}r\text{–}z\text{)}",
    },
    assumptions=(
        "a face is a run of finest-lattice faces between one pair of leaf cells",
        "in 1D a face is a point of area 1",
    ),
    components=("patchwork.mesh.hierarchy.AMRHierarchy",),
)
class CompositeCells:
    """The leaf cells of a hierarchy, their faces and the maps to its patches.

    Cells are addressed on the *finest lattice*: the cells of the finest level
    extended over the whole domain. A leaf cell of level ``L`` spans
    ``ratio**(finest - L)`` lattice cells along each axis. The arrays below
    have one column per axis (``ndim``, 1, 2 or 3).

    Attributes:
        hierarchy: The patch hierarchy.
        patch: Index into ``hierarchy.patches`` of every leaf cell, ``(n,)``.
        index: Level indices of every leaf cell, ``(n, ndim)``.
        lattice: Finest-lattice lower corner of every leaf cell, ``(n, ndim)``.
        span: Edge length of every leaf cell on the finest lattice, ``(n,)``.
        centers: Physical cell centres, ``(n, ndim)``.
        sizes: Physical edge lengths, ``(n, ndim)``.
        volumes: Cell volumes, ``(n,)``: lengths in 1D (per unit area), areas
            in the Cartesian plane (per unit length out of it), ring volumes
            ``2 pi r dr dz`` in r–z.
        owner: The leaf cell over every finest-lattice cell, -1 outside the
            domain (``AMRHierarchy(base_boxes=...)``).
    """

    def _patch_boxes(self) -> tuple[np.ndarray, np.ndarray]:
        """The lower corners and the shapes of the patches, ``(patches, ndim)``."""
        if "boxes" not in self._cache:
            flat = itertools.chain.from_iterable
            bounds = list(flat(flat([one.box for one in self.hierarchy.patches])))
            boxes = np.array(bounds, dtype=np.int64)
            boxes = boxes.reshape(-1, self.hierarchy.ndim, 2)
            self._cache["boxes"] = boxes[:, :, 0], boxes[:, :, 1] - boxes[:, :, 0]
        return self._cache["boxes"]

    def _order_keys(
        self, patch: np.ndarray, lower: np.ndarray, span: np.ndarray
    ) -> np.ndarray:
        """Integers that increase with the numbering: by patch, then in C order within it."""
        first, sizes = self._patch_boxes()
        # the key of a cell: its steps along the axes from the start of its patch
        steps = np.ones_like(sizes)
        steps[:, :-1] = np.cumprod(sizes[:, :0:-1], axis=1)[:, ::-1]
        cells = sizes.prod(axis=1)
        key = (np.cumsum(cells) - cells - (first * steps).sum(axis=1))[patch]
        for axis in range(self.hierarchy.ndim):
            key += lower[:, axis] // span_along(span, axis) * steps[patch, axis]
        return key

    # The geometry of cells with the finest-lattice corners ``lattice`` and spans ``span``
    def _logical(
        self, lattice: np.ndarray, span: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The logical lower corners and spans of cells."""
        lower = np.asarray(self.hierarchy.lower_bound, dtype=float)
        return lower + lattice * self._spacing, span_rows(span) * self._spacing

    def _logical_centers(
        self, lattice: np.ndarray, span: np.ndarray
    ) -> tuple[np.ndarray, ...]:
        """The logical centres of cells, one array per axis."""
        lower, size = self._logical(lattice, span)
        return tuple((lower + 0.5 * size).T)

    def _find_centers(self, lattice: np.ndarray, span: np.ndarray) -> np.ndarray:
        """The physical centres of cells."""
        hierarchy = self.hierarchy
        if self.mapped:
            return np.column_stack(
                hierarchy.physical_points(self._logical_centers(lattice, span))
            )
        centers = np.empty(lattice.shape)
        for axis, positions in enumerate(self._positions):
            first, along = lattice[:, axis], span_along(span, axis)
            if hierarchy.axis_nodes[axis] is None:
                lower = float(hierarchy.lower_bound[axis])
                centers[:, axis] = lower + (first + 0.5 * along) * self._spacing[axis]
            else:
                centers[:, axis] = 0.5 * (positions[first] + positions[first + along])
        return centers

    def _find_sizes(self, lattice: np.ndarray, span: np.ndarray) -> np.ndarray:
        """The physical edge lengths of cells."""
        hierarchy = self.hierarchy
        if self.mapped:
            jacobian = hierarchy.map.jacobian(  # type: ignore[union-attr]
                self._logical_centers(lattice, span)
            )
            return (
                self._logical(lattice, span)[1] * np.sqrt(np.sum(jacobian**2, axis=0)).T
            )
        sizes = np.empty(lattice.shape)
        for axis, positions in enumerate(self._positions):
            first, along = lattice[:, axis], span_along(span, axis)
            if hierarchy.axis_nodes[axis] is None:
                sizes[:, axis] = along * self._spacing[axis]
            else:
                sizes[:, axis] = positions[first + along] - positions[first]
        return sizes

    def _find_volumes(self, lattice: np.ndarray, span: np.ndarray) -> np.ndarray:
        """The volumes of cells."""
        if self.mapped:
            from patchwork.spaces.mapped import cell_volumes as mapped_volumes

            mapping = self.hierarchy.map
            assert mapping is not None
            return mapped_volumes(mapping, *self._logical(lattice, span))
        volumes = np.prod(self._find_sizes(lattice, span), axis=1)
        if self.hierarchy.cylindrical:
            volumes *= 2.0 * np.pi * self._find_centers(lattice, span)[:, 0]
        return volumes

    def _splice(self, change: CellChange) -> None:
        """The leaf cells after a move: the old ones outside its region, new in it."""
        move, old = change.move, change.old
        lower, span, patch = leaf_cells(self.hierarchy, move)
        stays = np.flatnonzero(~move.cells_in(move.region, old.lattice))
        numbers = move.new_numbers()[old.patch[stays]]
        # the cells follow each other by patch, then in C order within it: both parts
        # are in that order already
        kept_keys = self._order_keys(numbers, old.lattice[stays], old.span[stays])
        keys = self._order_keys(patch, lower, span)
        came = np.searchsorted(kept_keys, keys) + np.arange(keys.size)
        at = np.searchsorted(keys, kept_keys) + np.arange(stays.size)
        change.to_new = np.full(old.num_cells, -1, dtype=np.int64)
        change.to_new[stays] = at
        change.source = inverse(change.to_new, stays.size + came.size)
        cache = self._cache
        cache["count"] = change.source.size
        cache["patch"] = np.empty(change.source.size, dtype=np.int64)
        cache["patch"][at] = numbers
        cache["patch"][came] = patch
        lower, span = lower.astype(np.int64), span.astype(np.int64)
        cache["lattice"] = change.take(old.lattice, lower)
        cache["span"] = change.take(old.span, span)
        for name, compute in (
            ("centers", self._find_centers),
            ("sizes", self._find_sizes),
            ("volumes", self._find_volumes),
        ):
            if name in old._cache:
                cache[name] = change.take(old._cache[name], compute(lower, span))

    def __init__(
        self, hierarchy: AMRHierarchy, *, change: CellChange | None = None
    ) -> None:
        """Keep the hierarchy; the leaf-cell arrays are built on first use.

        With ``change`` (the old cells and the patches that moved since) the arrays
        that the old cells have are taken over outside the region of the move.
        """
        self.hierarchy = hierarchy
        finest = hierarchy.max_level
        self.mapped = bool(hierarchy.mapped)
        self._spacing = np.asarray(hierarchy.spacing(finest), dtype=float)
        self._positions = tuple(
            np.asarray(hierarchy.node_positions(finest, axis))
            for axis in range(hierarchy.ndim)
        )
        self._cache: dict[str, Any] = {}
        self._segment_cache: dict[int, tuple[np.ndarray, ...]] = {}
        if change is not None:
            self._splice(change)

    def _list(self) -> None:
        """Find the patch, corner and span of every leaf cell."""
        lower, span, patch = leaf_cells(self.hierarchy)
        self._cache["lattice"] = lower.astype(np.int64)
        self._cache["span"] = span.astype(np.int64)
        self._cache["patch"] = patch.astype(np.int64)

    @property
    def num_cells(self) -> int:
        """Number of leaf cells."""
        if "count" not in self._cache:
            _, sizes = self._patch_boxes()
            hierarchy = self.hierarchy
            cells = sizes.prod(axis=1)
            levels = np.array([patch.level for patch in hierarchy.patches])
            count = int(cells.sum())
            # a fine patch lies over whole cells of the level below
            for level in range(1, hierarchy.max_level + 1):
                under = math.prod(hierarchy.level_ratio(level))
                count -= int(cells[levels == level].sum()) // under
            self._cache["count"] = count
        return self._cache["count"]

    @property
    def patch(self) -> np.ndarray:
        """Patch number of every leaf cell, ``(n,)``."""
        if "patch" not in self._cache:
            self._list()
        return self._cache["patch"]

    @property
    def index(self) -> np.ndarray:
        """Level indices of every leaf cell, ``(n, ndim)``."""
        if "index" not in self._cache:
            self._cache["index"] = self.lattice // span_rows(self.span)
        return self._cache["index"]

    @property
    def span(self) -> np.ndarray:
        """Edge length of every leaf cell on the finest lattice, ``(n,)``.

        ``(n, ndim)``, one per axis, where a level is refined more along one axis than
        along another (`AMRHierarchy.isotropic`).
        """
        if "span" not in self._cache:
            self._list()
        return self._cache["span"]

    @property
    def level(self) -> np.ndarray:
        """Level of every leaf cell, ``(n,)``."""
        if "level" not in self._cache:
            levels = np.array([patch.level for patch in self.hierarchy.patches])
            self._cache["level"] = levels[self.patch]
        return self._cache["level"]

    @property
    def lattice(self) -> np.ndarray:
        """Finest-lattice lower corner of every leaf cell, ``(n, ndim)``."""
        if "lattice" not in self._cache:
            self._list()
        return self._cache["lattice"]

    @property
    def owner(self) -> np.ndarray:
        """The leaf cell over every finest-lattice cell, -1 outside the domain."""
        if "owner" not in self._cache:
            hierarchy = self.hierarchy
            finest = hierarchy.max_level
            shape = hierarchy.level_shape(finest)
            small = int(np.prod(shape)) < np.iinfo(np.int32).max
            owner = np.full(
                hierarchy.level_shape(0), -1, dtype=np.int32 if small else np.int64
            )
            # level by level: the cells of one below their children, then its leaves
            for level in range(finest + 1):
                if level:
                    for axis, ratio in enumerate(hierarchy.level_ratio(level)):
                        owner = np.repeat(owner, ratio, axis=axis)
                spans = hierarchy.level_scale(finest, level)
                mine = np.flatnonzero(self.level == level)
                # one number at a time: an array of them would widen the 32-bit lattice
                corner = self.lattice[mine].T
                owner[tuple(x // s for x, s in zip(corner, spans, strict=True))] = mine
            self._cache["owner"] = owner
        return self._cache["owner"]

    @property
    def logical_lower(self) -> np.ndarray:
        """Logical lower corners of the leaf cells, ``(m, ndim)``."""
        if "logical_lower" not in self._cache:
            self._cache["logical_lower"] = self._logical(self.lattice, self.span)[0]
        return self._cache["logical_lower"]

    @property
    def logical_span(self) -> np.ndarray:
        """Logical spans of the leaf cells, ``(m, ndim)``."""
        if "logical_span" not in self._cache:
            self._cache["logical_span"] = self._logical(self.lattice, self.span)[1]
        return self._cache["logical_span"]

    @property
    def centers(self) -> np.ndarray:
        """Physical cell centres, ``(n, ndim)``."""
        if "centers" not in self._cache:
            self._cache["centers"] = self._find_centers(self.lattice, self.span)
        return self._cache["centers"]

    @property
    def sizes(self) -> np.ndarray:
        """Physical edge lengths, ``(n, ndim)``."""
        if "sizes" not in self._cache:
            self._cache["sizes"] = self._find_sizes(self.lattice, self.span)
        return self._cache["sizes"]

    @property
    def volumes(self) -> np.ndarray:
        """Cell volumes, ``(n,)``."""
        if "volumes" not in self._cache:
            self._cache["volumes"] = self._find_volumes(self.lattice, self.span)
        return self._cache["volumes"]

    def locate(self, points: np.ndarray) -> np.ndarray:
        """The leaf cell of every point ``(ndim, k)``; -1 outside the domain.

        Periodic axes wrap; a point on a face belongs to the cell above it, the
        upper faces of the domain to the last cell. Non-finite points (NaN or
        infinity) are outside and give -1.
        """
        points = self.hierarchy.as_points(np.asarray(points))
        if points.ndim != 2 or points.shape[0] != self.hierarchy.ndim:
            raise ValueError(
                f"points must be ({self.hierarchy.ndim}, k), got {points.shape}"
            )
        finite = np.all(np.isfinite(points), axis=0)
        result = np.full(points.shape[1], -1, dtype=np.int64)
        if not np.any(finite):
            return result
        selected = points[:, finite]
        if (
            not self.hierarchy.mapped
        ):  # a map's periodic axes are logical: wrapped below
            selected = self.hierarchy.wrapped(selected)
        selected = np.array(self.hierarchy.logical_points(tuple(selected)), dtype=float)
        lower = np.asarray(self.hierarchy.lower_bound, dtype=float)
        shape = np.asarray(self.owner.shape)
        lattice = np.floor((selected.T - lower) / self._spacing).astype(np.int64)
        inside = np.all((lattice >= 0) & (lattice <= shape), axis=1)
        lattice = np.minimum(lattice, shape - 1)
        found = np.full(selected.shape[1], -1, dtype=np.int64)
        found[inside] = self.owner[tuple(lattice[inside].T)]
        result[finite] = found
        return result

    def locate_logical(self, points: np.ndarray) -> np.ndarray:
        """The leaf cell of every logical point ``(ndim, k)``; -1 outside the domain.

        The inverse of `locate` on a mapped hierarchy: ``points`` are logical
        coordinates already, so no map is inverted. A point on a face belongs to
        the cell above it, the upper faces of the domain to the last cell.
        """
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[0] != self.hierarchy.ndim:
            raise ValueError(
                f"points must be ({self.hierarchy.ndim}, k), got {points.shape}"
            )
        finite = np.all(np.isfinite(points), axis=0)
        result = np.full(points.shape[1], -1, dtype=np.int64)
        if not np.any(finite):
            return result
        selected = points[:, finite]
        lower = np.asarray(self.hierarchy.lower_bound, dtype=float)
        shape = np.asarray(self.owner.shape)
        lattice = np.floor((selected.T - lower) / self._spacing).astype(np.int64)
        inside = np.all((lattice >= 0) & (lattice <= shape), axis=1)
        lattice = np.minimum(lattice, shape - 1)
        found = np.full(selected.shape[1], -1, dtype=np.int64)
        found[inside] = self.owner[tuple(lattice[inside].T)]
        result[finite] = found
        return result

    def evaluate(self, value: CellValue, dtype: Any = float) -> np.ndarray:
        """A `CellValue` on the leaf cells, ``(n,)``."""
        if callable(value):
            value = value(*self.centers.T)
        result = np.asarray(value, dtype=dtype)
        return np.broadcast_to(result, (self.num_cells,)).copy()

    def deposit(
        self,
        points: np.ndarray,
        charges: np.ndarray,
        *,
        cut_cells: Any | None = None,
        patches: np.ndarray | None = None,
        comm: Any | None = None,
    ) -> np.ndarray:
        """Deposit point charges on the leaf cells: a Q0 pile of ``(n,)``.

        A charge in a leaf cell gets the full weight one on that cell (the
        piecewise-constant cell field); a point outside the domain deposits
        nothing. With ``cut_cells`` (a `CutCellGeometry` on this mesh), a
        point in the body deposits nothing as well, by the geometry's closed
        membership rule: a point on the cut surface counts as body and a point
        just outside it deposits its full weight. ``patches`` of length ``k``,
        if given, receives the patch of every point in the same pass (``-1``
        outside the domain). ``comm``, if given, sums the deposits of all
        ranks into the same global cell field (collective).
        """
        points = self.hierarchy.as_points(np.asarray(points))
        if points.ndim != 2 or points.shape[0] != self.hierarchy.ndim:
            raise ValueError(
                f"points must be ({self.hierarchy.ndim}, k), got {points.shape}"
            )
        charge_values = np.asarray(charges).reshape(-1)
        count = charge_values.size
        if count > points.shape[1]:
            raise ValueError(f"{points.shape[1]} points but {count} charges")
        if patches is not None:
            if patches.shape != (count,):
                raise ValueError(
                    f"patches must be an array of {count}, got {patches.shape}"
                )
        cell = self.locate(points[:, :count])
        inside = cell >= 0
        keep = inside.copy()
        if cut_cells is not None:
            keep &= cut_cells.in_fluid(points[:, :count])
        dtype = complex if np.iscomplexobj(charge_values) else float
        charge = np.zeros(self.num_cells, dtype=dtype)
        np.add.at(charge, cell[keep], charge_values[keep])
        if patches is not None:
            patches[:] = -1
            patches[inside] = self.patch[cell[inside]]
        if comm is not None and comm.Get_size() > 1:
            from maybempi import MPI

            charge = comm.allreduce(charge, op=MPI.SUM)
        return charge

    def gather(
        self,
        points: np.ndarray,
        values: np.ndarray,
        *,
        cut_cells: Any | None = None,
    ) -> np.ndarray:
        """Pick the cell-field values at ``points``: a Q0 gather ``(k,)``.

        A point outside the domain, and with ``cut_cells`` a point in the body
        (closed rule), gives zero; a point in a fluid leaf cell gives that
        cell's value with weight one.
        """
        points = self.hierarchy.as_points(np.asarray(points))
        if points.ndim != 2 or points.shape[0] != self.hierarchy.ndim:
            raise ValueError(
                f"points must be ({self.hierarchy.ndim}, k), got {points.shape}"
            )
        values = np.asarray(values)
        if values.shape != (self.num_cells,):
            raise ValueError(
                f"expected values on {self.num_cells} cells, got {values.shape}"
            )
        cell = self.locate(points)
        keep = cell >= 0
        if cut_cells is not None:
            keep &= cut_cells.in_fluid(points)
        result = np.zeros(points.shape[1], dtype=values.dtype)
        result[keep] = values[cell[keep]]
        return result

    def _find_segments(self, axis: int, of: np.ndarray | None = None):
        """`_segments`, found on the lattice; with ``of`` (a mask) only those of these cells."""
        # the cells along ``axis`` first, the other axis (if any) flattened after it
        n = self.owner.shape[axis]
        own = np.moveaxis(self.owner, axis, 0).reshape(n, -1)
        m = own.shape[1]
        outside = np.full((1, m), -1, dtype=own.dtype)
        # the planes between lattice cells k - 1 and k, from 0 to n
        sides = [(own[:-1], own[1:], 1)]
        if self.hierarchy.periodic[axis]:
            sides.append((own[-1:], own[:1], n))
        else:
            sides = [(outside, own[:1], 0), *sides, (own[-1:], outside, n)]
        if of is not None:
            of = np.append(of, False)  # -1: outside the domain
        parts = []
        for below, above, first in sides:
            place = np.flatnonzero(below != above)
            low, high = below.reshape(-1)[place], above.reshape(-1)[place]
            if of is not None:
                wanted = of[low] | of[high]
                low, high, place = low[wanted], high[wanted], place[wanted]
            parts.append((low, high, place + first * m))
        low, high, place = (np.concatenate(part) for part in zip(*parts, strict=True))
        # a run: one pair of cells on successive lattice faces of one plane
        new = np.ones(low.size, dtype=bool)
        new[1:] = (
            (low[1:] != low[:-1])
            | (high[1:] != high[:-1])
            | (place[1:] != place[:-1] + 1)
            | (place[1:] % m == 0)
        )
        rows = 1  # 3D: the lattice faces along the last tangential axis
        if self.hierarchy.ndim == 3:
            rows = self.owner.shape[1 if axis == 2 else 2]
            new[1:] |= place[1:] % rows == 0  # a run ends with its row
        first = np.flatnonzero(new)
        count = np.diff(np.append(first, low.size))
        # the cell numbers as 64-bit integers again, as the faces give them
        low, high = low[first].astype(np.int64), high[first].astype(np.int64)
        plane, tick = np.divmod(place[first], m)
        if self.hierarchy.ndim < 3:
            return low, high, plane, tick, count
        # 3D: the runs along the last tangential axis of one pair of cells on one
        # plane stack into a rectangle (two boxes share one): its lower corner and
        # extent along both tangential axes
        first_t, second_t = tick // rows, tick % rows
        order = np.lexsort((first_t, high, low, plane))
        low, high, plane = low[order], high[order], plane[order]
        first_t, second_t, count = first_t[order], second_t[order], count[order]
        new = np.ones(low.size, dtype=bool)
        new[1:] = (
            (plane[1:] != plane[:-1]) | (low[1:] != low[:-1]) | (high[1:] != high[:-1])
        )
        head = np.nonzero(new)[0]
        rows_per = np.diff(np.append(head, low.size))
        start = np.stack([first_t[head], second_t[head]], axis=1)
        extent = np.stack([rows_per, count[head]], axis=1)
        return low[head], high[head], plane[head], start, extent

    def _segments(self, axis: int, of: np.ndarray | None = None):
        """Runs of lattice faces with one pair of cells: low, high, plane, start, count.

        Found once per axis and kept: the leaf cells of a `CompositeCells` do not
        change. Those of the cells ``of`` only (a mask) are not kept.
        """
        if of is not None:
            return self._find_segments(axis, of)
        if axis not in self._segment_cache:
            self._segment_cache[axis] = self._find_segments(axis)
        return self._segment_cache[axis]

    # Faces ---------------------------------------------------------------------#
    def faces(self, axis: int, of: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """The faces normal to ``axis`` between two leaf cells.

        Arrays over the faces: ``low`` and ``high``, the cells below and above
        it; ``plane``, its finest-lattice coordinate along ``axis`` (the
        lattice size for the wrap of a periodic axis); ``start`` and ``count``,
        its extent along the other axis in lattice cells (0 and 1 in 1D, where a
        face is a point). In 3D a face is a rectangle: ``start`` and ``count``
        are ``(m, 2)``, along the two other axes in increasing order. ``of`` (a
        mask over the leaf cells) takes the faces of these cells only.
        """
        low, high, plane, start, count = self._segments(axis, of)
        inside = (low >= 0) & (high >= 0)
        return {
            "low": low[inside],
            "high": high[inside],
            "plane": plane[inside],
            "start": start[inside],
            "count": count[inside],
        }

    def boundary(
        self, axis: int, of: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        """The faces normal to ``axis`` on the boundary of the domain.

        Arrays over the faces: ``cell``, the leaf cell inside; ``side``, 0 if
        the boundary is below the cell and 1 above; ``plane``, ``start``,
        ``count`` as in `faces`; ``rectangle``, whether the face is on a
        face of the domain's rectangle (else on an edge inside it). ``of`` as in
        `faces`.
        """
        low, high, plane, start, count = self._segments(axis, of)
        outside = (low < 0) != (high < 0)
        size = self.owner.shape[axis]
        # 0: the boundary is below the cell (the cell is on the high side)
        side = (high < 0).astype(np.int64)[outside]
        plane = plane[outside]
        return {
            "cell": np.where(low < 0, high, low)[outside],
            "side": side,
            "plane": plane,
            "start": start[outside],
            "count": count[outside],
            "rectangle": (plane == 0) | (plane == size),
        }

    def face_metric(
        self, axis: int, plane: np.ndarray, start: np.ndarray, count: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Area, normal coordinate and middle of faces along the other axis.

        The area is the face length in the Cartesian plane; in r–z, ``2 pi r dz``
        for a radial face at ``r`` and ``pi (r1^2 - r0^2)`` for an axial one.
        In 1D a face is a point of area 1 (per unit area) and the middle is 0.
        In 3D the area is that of the rectangle and the middle ``(m, 2)``, along
        the two other axes.
        """
        hierarchy = self.hierarchy
        position = self._positions[axis][plane]
        if hierarchy.ndim == 1:
            return np.ones(position.shape), position, np.zeros(position.shape)
        if hierarchy.mapped:
            from patchwork.maps.mapping import face_measures

            start = np.asarray(start)
            count = np.asarray(count)
            if start.ndim == 1:  # 2D: one transverse axis, one column
                start = start[:, None]
                count = count[:, None]
            others = [other for other in range(hierarchy.ndim) if other != axis]
            zeros = np.zeros(position.shape)
            where = [zeros] * hierarchy.ndim
            where[axis] = position
            span = [zeros] * hierarchy.ndim
            middles = []
            for column, other in enumerate(others):
                t0 = self._positions[other][start[:, column]]
                extent = count[:, column]
                t1 = t0 + extent * self._spacing[other]
                where[other] = t0
                span[other] = extent * self._spacing[other]
                middles.append(0.5 * (t0 + t1))
            span[axis] = zeros
            mapping = hierarchy.map
            assert mapping is not None
            area = face_measures(mapping, axis, tuple(where), tuple(span))
            middle = middles[0] if hierarchy.ndim == 2 else np.stack(middles, axis=1)
            return area, position, middle
        if hierarchy.ndim == 3:
            area = np.ones(position.shape)
            middles = []
            for column, other in enumerate(a for a in range(3) if a != axis):
                first, extent = start[:, column], count[:, column]
                t0 = self._positions[other][first]
                if hierarchy.axis_nodes[other] is None:
                    t1 = t0 + extent * self._spacing[other]
                else:
                    t1 = self._positions[other][first + extent]
                area = area * (t1 - t0)
                middles.append(0.5 * (t0 + t1))
            return area, position, np.stack(middles, axis=1)
        other = 1 - axis
        t0 = self._positions[other][start]
        if hierarchy.axis_nodes[other] is None:
            t1 = t0 + count * self._spacing[other]
        else:
            t1 = self._positions[other][start + count]
        if not hierarchy.cylindrical:
            area = t1 - t0
        elif axis == 0:
            area = 2.0 * np.pi * position * (t1 - t0)
        else:
            area = np.pi * (t1**2 - t0**2)
        return area, position, 0.5 * (t0 + t1)

    # Fields on the patches -----------------------------------------------------#
    def from_patches(self, name: str) -> np.ndarray:
        """The values of the cell-centered field ``name`` on the leaf cells (collective).

        ``(n,)``, or ``(n, components)`` for a field with ``num_components``.
        """
        hierarchy = self.hierarchy
        patches = hierarchy.patches
        result = None
        for number, patch in enumerate(patches):
            values = np.asarray(hierarchy.gather(patch, name))
            mine = self.patch == number
            origin = np.array([lo for lo, _ in patch.box])
            if result is None:
                components = values.shape[hierarchy.ndim :]
                result = np.zeros((self.num_cells, *components), dtype=values.dtype)
            result[mine] = values[tuple((self.index[mine] - origin).T)]
        assert result is not None
        return result

    def to_patches(self, values: np.ndarray, name: str) -> None:
        """Write leaf-cell values to the cell-centered field ``name`` (collective).

        The cells under finer patches get the (volume-weighted) mean of their
        fine cells (`AMRHierarchy.restrict`).
        """
        hierarchy = self.hierarchy
        for number, patch in enumerate(hierarchy.patches):
            if not patch.is_local:
                continue
            array = patch.field(name)
            mine = self.patch == number
            bounds = array.layout.index_bounds[: hierarchy.ndim]  # not the components
            index = (self.index[mine] - np.array([lo for lo, _ in patch.box])).T
            block = np.ones(index.shape[1], dtype=bool)
            for values_, (b0, b1) in zip(index, bounds, strict=True):
                block &= (values_ >= b0) & (values_ < b1)
            local = array.local
            module = xp.get_array_module(local)
            local[
                tuple(
                    module.asarray(values_[block] - b0)
                    for values_, (b0, _) in zip(index, bounds, strict=True)
                )
            ] = module.asarray(values[mine][block])
            array.local[...] = local
        hierarchy.restrict(name)


@method(
    equations={
        "fraction": r"\theta = \frac{h_\mathrm{out}}{h_\mathrm{out} + h_\mathrm{in}} \quad \text{(the surface on the shared face)}",
    },
    assumptions=("a body given by a mask of leaf cells, fixed or floating",),
)
def cell_body(
    cells: CompositeCells,
    mask: np.ndarray,
    value: complex = 0.0,
    *,
    floating: bool = False,
) -> EmbeddedDirichlet | EmbeddedFloating:
    """A body made of the leaf cells ``mask`` selects, with its surface on their faces.

    For a region given by cells rather than by a shape (the cells outside a
    plasma, say): a free cell next to it couples to the body's value on the
    face they share. ``value`` is the body's value, or with ``floating`` the
    ``source`` of an `EmbeddedFloating` body.
    """
    selected = np.asarray(mask, dtype=bool)
    if selected.shape != (cells.num_cells,):
        raise ValueError(f"expected a mask over the {cells.num_cells} leaf cells")

    def inside(points: np.ndarray) -> np.ndarray:
        found = cells.locate(points)
        return (found >= 0) & selected[np.maximum(found, 0)]

    def fraction(start: np.ndarray, end: np.ndarray) -> np.ndarray:
        outer, inner = cells.locate(start), cells.locate(end)
        axis = np.argmax(np.abs(np.asarray(end) - np.asarray(start)), axis=0)
        h_out = cells.sizes[outer, axis]
        h_in = cells.sizes[inner, axis]
        return h_out / (h_out + h_in)

    if floating:
        return EmbeddedFloating(inside, value, fraction)
    return EmbeddedDirichlet(inside, value, fraction)  # type: ignore[arg-type]
