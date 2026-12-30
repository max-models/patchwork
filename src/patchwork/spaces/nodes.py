r"""The node space of a patch hierarchy: the lowest-order H¹ (Q1) space.

The unknowns sit on the cell corners of the composite mesh: the cells of every
patch that no finer patch covers (the *leaf cells*). Nodes that patches share
are one unknown. A node of a fine cell in the middle of a coarser cell's edge is
*hanging*: its value is the linear interpolant of that edge's ends, so a nodal
field is continuous across coarse-fine interfaces. In 1D a coarse–fine
interface is a node of both levels and no node hangs.

`CompositeNodes` numbers the nodes, finds the hanging ones and their
interpolation, the control volumes, the deposit of point charges (the transposed
interpolation) and the maps to and from the patches. The Poisson operator on
these nodes is `patchwork.solvers.nodal_poisson.NodalPoisson`.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np
import scipy.sparse as sparse
import scope_profiler as sp
from methodcard import Rule, method

from patchwork._profiling import PROFILE_TAGS
from patchwork.kernels import splice_cells
from patchwork.kernels.splice_cells import splice_cells_numpy
from patchwork.mesh.hierarchy import _refine_box
from patchwork.spaces.boundaries import INNER, faces_of
from patchwork.spaces.leaves import boxes_cells, leaf_cells, span_along
from patchwork.spaces.mapped import (
    cell_volumes as mapped_cell_volumes,
)
from patchwork.spaces.mapped import (
    logical_cells,
)
from patchwork.spaces.mass import (
    index_type,
    metric_radius,
    node_mass_blocks,
    scatter_blocks,
)
from patchwork.spaces.moves import any_corner

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import AMRHierarchy, Patch
    from patchwork.mesh.schedules import FieldLike
    from patchwork.spaces.moves import Closure, NodeChange
    from patchwork.spaces.owned import Fetch, OwnedDeposit, RankSum

#: `CompositeNodes` numbers its nodes with a table over the finest
#: lattice when the lattice has at most this many points per cell corner, and
#: by sorting the corners otherwise (a deep hierarchy with small fine patches).
#: The table is dropped once the space is built.
_DENSE_TABLE_FACTOR = 16


def _corner_offsets(ndim: int) -> np.ndarray:
    """The corners of a cell, ``(2**ndim, ndim)``, the first axis varying fastest."""
    return np.array(
        [[(k >> axis) & 1 for axis in range(ndim)] for k in range(2**ndim)],
        dtype=np.int64,
    )


def _has_c_strides(array: np.ndarray) -> bool:
    """Whether ``array`` has the strides of a C-ordered array of its shape.

    A ``(2, 1)`` slice is flagged C-contiguous but can keep F strides, which the
    compiled kernels refuse.
    """
    strides, step = [], array.itemsize
    for size in reversed(array.shape):
        strides.append(step)
        step *= size
    return array.flags.c_contiguous and array.strides == tuple(reversed(strides))


def _c_order(array: np.ndarray) -> np.ndarray:
    """``array`` with C strides, copied only when it has other strides.

    A copy of a large array costs as much as the deposit. A CuPy array stays on the
    device.
    """
    if _has_c_strides(array):
        return array
    return xp.get_array_module(array).array(array, order="C")


def _real(array: Any) -> Any:
    """``array`` as it is if it is float32 or float64, else a float64 copy."""
    return array if array.dtype in (np.float32, np.float64) else array.astype(float)


def _metal_takes(points: int, nodes: int) -> bool:
    """Whether the Metal deposit takes ``points`` on ``nodes``.

    From ``MIN_POINTS`` points on (a launch costs more than the CPU deposit of fewer), on
    at most ``SHARED_NODES`` nodes (more take atomics on the device, slow for crowded
    points).
    """
    from patchwork.kernels.deposit_nodes import deposit_nodes_metal

    return (
        points >= deposit_nodes_metal.MIN_POINTS
        and nodes <= deposit_nodes_metal.SHARED_NODES
    )


def _deposit_kernel(ndim: int) -> Any:
    """The compiled deposit kernel of a mesh of ``ndim`` axes."""
    if ndim == 1:
        from patchwork.kernels.deposit_nodes_1d import kernel
    elif ndim == 2:
        from patchwork.kernels.deposit_nodes import kernel
    else:
        from patchwork.kernels.deposit_nodes_3d import kernel
    return kernel


def paint_cells(
    leaf: np.ndarray, lower: np.ndarray, span: np.ndarray, numbers: np.ndarray
) -> None:
    """Write the ``numbers`` of leaf cells on the finest-lattice cells of ``leaf`` they cover."""
    ndim = lower.shape[1]
    for size in np.unique(span, axis=0):
        same = span == size
        cells = np.nonzero(same if span.ndim == 1 else same.all(axis=1))[0]
        index = []
        for axis, extent in enumerate(np.broadcast_to(size, ndim).tolist()):
            # the cells along the first axis, the span along each axis after
            shape = [1] * (ndim + 1)
            shape[axis + 1] = extent
            index.append(
                lower[cells, axis].reshape(-1, *[1] * ndim)
                + np.arange(extent).reshape(shape)
            )
        leaf[tuple(index)] = numbers[cells].reshape(-1, *[1] * ndim)


def logical_points(hierarchy: AMRHierarchy, points: Any) -> Any:
    """Logical coordinates ``(ndim, k)`` of physical points (the same on uniform axes)."""
    if not (hierarchy.graded or hierarchy.mapped):
        return points
    module = xp.get_array_module(points)
    return module.stack(
        [
            module.asarray(row, dtype=float)
            for row in hierarchy.logical_points(tuple(points))
        ]
    ).reshape(points.shape)


def deposit_points(
    hierarchy: AMRHierarchy,
    points: Any,
    charges: Any,
    maps: Callable[[bool], tuple[Any, ...]],
    count_nodes: int,
    *,
    patches: Any = None,
    logical: bool = False,
) -> Any:
    """The charges of ``points`` on ``count_nodes`` nodes by the compiled deposit kernels.

    See `CompositeNodes.deposit` for the arguments. ``maps`` gives the arrays that describe
    the leaf cells to the kernels, on the device if its argument is True.
    """
    module = xp.get_array_module(points, charges)
    on_gpu = any(map(xp.is_gpu, (points, charges)))
    if on_gpu:
        # the CUDA kernel reads float32 as well: no float64 copy of the markers
        points, charges = (_real(module.asarray(a)) for a in (points, charges))
    else:
        # the host kernels are double; `as_points` keeps float32 for the inverse map only
        points = (
            module.asarray(points, dtype=float)
            if logical
            else hierarchy.as_points(module.asarray(points))
        )
        charges = module.asarray(charges, dtype=float)
    charges = charges.reshape(-1)
    count = charges.shape[0]
    if count > points.shape[1]:
        raise ValueError(f"{points.shape[1]} points but {count} charges")
    charge = module.zeros(count_nodes)
    if patches is None:
        patches = module.empty(count, dtype=np.int64)
    elif patches.shape != (count,) or patches.dtype != np.int64:
        raise ValueError(
            f"patches must be an int64 array of {count}, got "
            f"{patches.dtype} {patches.shape}"
        )
    if count:
        if count < points.shape[1] and (hierarchy.graded or not _has_c_strides(points)):
            points = points[:, :count]  # copied anyway: only the points needed
        # one pass of the compiled kernel, the same cells and weights
        deposit_nodes = _deposit_kernel(hierarchy.ndim)
        deposit_nodes(
            _c_order(points if logical else logical_points(hierarchy, points)),
            _c_order(charges),
            *maps(on_gpu),
            patches,
            charge,
        )
    return charge


def _deposit_rules() -> dict:
    """The SymPy rule of `CompositeNodes.deposit` (for the tests)."""
    import sympy

    from patchwork.mesh.hierarchy import AMRHierarchy

    x, y, q = sympy.symbols("x y q", real=True)
    nodes = CompositeNodes(AMRHierarchy(base_shape=(4, 4)))
    # the lower-left corner of the cell [1/4, 1/2]^2
    corner = int(np.argmin(np.abs(nodes.lattice - (1, 1)).sum(axis=1)))

    def charge(x: float, y: float, q: float) -> float:
        return float(nodes.deposit(np.array([[x], [y]]), np.array([q]))[corner])

    return {
        "bilinear": Rule(
            q * (2 - 4 * x) * (2 - 4 * y),
            implementation=charge,
            ranges={"x": (0.26, 0.49), "y": (0.26, 0.49), "q": (0.5, 2.0)},
        )
    }


@method(
    equations={
        "lattice": r"\mathbf{k} = \mathbf{i}_L\, r^{L_\mathrm{max} - L}",
        "hanging": r"\phi_\mathrm{hanging} = \Big(1 - \frac{k}{s}\Big)\phi_a + \frac{k}{s}\,\phi_b \quad \text{(from the ends } a, b \text{ of the coarsest edge it lies in, span } s\text{)}",
        "composition": r"T \leftarrow T\,T \quad \text{until no master hangs (at most } L_\mathrm{max} + 1 \text{ times)}",
        "control_volume": r"V_p = \sum_{K \ni p} \frac{|K|}{2^d}",
    },
    assumptions=(
        "nodes shared by patches are one unknown; a periodic axis wraps the lattice",
        "in 1D no node hangs: a coarse-fine interface is a node of both levels",
        "a node is owned by the lowest rank of its leaf cells",
    ),
)
class CompositeNodes:
    """The nodes and leaf cells of a hierarchy, and the maps to its patches.

    Nodes are addressed on the *finest lattice*: the nodes of the finest level
    extended over the whole domain, ``lattice = level index * ratio**(finest -
    level)``. On a periodic axis the lattice wraps around, so the last node of
    the axis is the first.

    The arrays below have one column per axis (``ndim``, 1 or 2) and a cell has
    ``2**ndim`` corners.

    Attributes:
        hierarchy: The patch hierarchy.
        lattice: Finest-lattice coordinates of the nodes, ``(n, ndim)`` integers.
        coordinates: Physical coordinates of the nodes, ``(n, ndim)``.
        cell_corners: Node numbers of the corners of every leaf cell,
            ``(m, 2**ndim)``: lower, upper in 1D; lower-left, lower-right,
            upper-left, upper-right in 2D.
        cell_span: Edge length of every leaf cell on the finest lattice, ``(m,)``; one
            per axis, ``(m, ndim)``, where a level is refined more along one axis than
            along another (`AMRHierarchy.isotropic`).
        cell_lower: Finest-lattice coordinates of the lower (lower-left) corners.
        cell_size: Physical edge lengths of every leaf cell, ``(m, ndim)``.
        cell_centers: Physical coordinates of the centre of every leaf cell,
            ``(m, ndim)``: where a coefficient per leaf cell is evaluated.
        cell_ranks: The rank of the hierarchy's communicator that holds every
            leaf cell: one of its patch's ranks, the rows of a patch on several
            ranks split over them as its arrays are.
        node_ranks: The rank that owns every node in a distributed solve: the
            lowest of the ranks of the leaf cells around it.
        volumes: Control volume of every node: a share of each cell around it
            (a half in 1D, a quarter in 2D).
        hanging: Whether a node is hanging (interpolated from other nodes).
        hanging_rows: The rows of ``T`` of the hanging nodes, in their order.
        reduction: The interpolation ``T``: ``T @ u`` fills the hanging nodes of
            ``u`` from the others (which it leaves unchanged).
    """

    # Construction -------------------------------------------------------------#
    def _key(self, *index: np.ndarray) -> np.ndarray:
        """One integer per finest-lattice point, the same for periodic images.

        ``index`` holds one array of lattice coordinates per axis.
        """
        key = np.zeros(np.shape(index[0]), dtype=np.int64)
        for axis, values in enumerate(index):
            values = np.asarray(values, dtype=np.int64)
            if self._periodic[axis]:
                values = values % self._cells[axis]
            key = key * (int(self._cells[axis]) + 1) + values
        return key

    def _lookup(self, *index: np.ndarray) -> np.ndarray:
        """Node numbers of finest-lattice points, -1 where there is no node."""
        keys = self._key(*index)
        if self._table is not None:
            inside = (keys >= 0) & (keys < self._table.size)
            return np.where(inside, self._table[np.where(inside, keys, 0)], -1)
        if self._keys is None:
            self._keys = self._key(*np.asarray(self.lattice).T)
        position = np.searchsorted(self._keys, keys)
        position = np.minimum(position, self.num_nodes - 1)
        return np.where(self._keys[position] == keys, position, -1)

    def _keys_of_corner(
        self, corner: np.ndarray, first: np.ndarray | None = None
    ) -> np.ndarray:
        """The lattice keys (`_key`) of one ``corner`` ``(ndim,)`` of all leaf cells.

        ``first`` holds the keys of the lower corner, for all the others.
        """
        if first is None:
            return self._key(*self.cell_lower.T)
        if not corner.any():
            return first
        # how far apart two neighbours along each axis are in the keys
        steps, stride = np.zeros(self.ndim, dtype=np.int64), 1
        for axis in reversed(range(self.ndim)):
            steps[axis] = int(corner[axis]) * stride
            stride *= int(self._cells[axis]) + 1
        if self.cell_span.ndim == 1:
            keys = self.cell_span * steps.sum()
        else:
            keys = self.cell_span @ steps
        keys += first
        stride = 1
        for axis in reversed(range(self.ndim)):
            if corner[axis] and self._periodic[axis]:
                # the last cells of a periodic axis end at its first nodes
                end = (
                    self.cell_lower[:, axis] + span_along(self.cell_span, axis)
                    == self._cells[axis]
                )
                keys[end] -= int(self._cells[axis]) * stride
            stride *= int(self._cells[axis]) + 1
        return keys

    def _corner_keys(self, cells: np.ndarray | slice) -> np.ndarray:
        """The lattice keys (`_key`) of the corners of ``cells``, ``(m, 2**ndim)``."""
        offsets = _corner_offsets(self.ndim)
        lower, span = self.cell_lower[cells], self.cell_span[cells]
        keys = np.zeros((lower.shape[0], offsets.shape[0]), dtype=np.int64)
        for axis in range(self.ndim):
            values = (
                lower[:, None, axis]
                + span_along(span, axis)[:, None] * (offsets[None, :, axis])
            )
            if self._periodic[axis]:
                values %= self._cells[axis]
            keys *= int(self._cells[axis]) + 1
            keys += values
            del values
        return keys

    def _number(self) -> None:
        """Number the distinct lattice keys of the cell corners in increasing order.

        Sets `num_nodes`, `cell_corners` and the sorted keys. Where
        the finest lattice is not much larger than the corners, a table over the
        lattice replaces the sort and makes `_lookup` a gather while the space is
        built; `__init__` drops it once the numbering is done.
        """
        size = int(np.prod(self._cells + 1))
        self._table: np.ndarray | None = None
        #: Whether the nodes were numbered with the lattice table (else by sorting).
        corners = _corner_offsets(self.ndim)
        count = self.cell_patch.size
        self._by_table = size <= _DENSE_TABLE_FACTOR * count * corners.shape[0]
        if self._by_table:
            # one corner of the cells at a time: their keys together are the largest arrays
            # of the numbering
            present = np.zeros(size, dtype=bool)
            first = self._keys_of_corner(corners[0])
            for corner in corners:
                present[self._keys_of_corner(corner, first)] = True
            self._keys = np.flatnonzero(present)
            # 32-bit node numbers where they fit: the table covers the lattice
            table = np.full(size, -1, dtype=index_type(self._keys.size))
            table[self._keys] = np.arange(self._keys.size)
            self._table = table
            self.cell_corners = np.empty((count, corners.shape[0]), dtype=table.dtype)
            for k, corner in enumerate(corners):
                self.cell_corners[:, k] = table[self._keys_of_corner(corner, first)]
        else:
            keys = self._corner_keys(slice(None))
            self._keys, inverse = np.unique(keys, return_inverse=True)
            self.cell_corners = inverse.reshape(keys.shape).astype(
                index_type(self._keys.size)
            )
        self.num_nodes = int(self._keys.size)

    def _next_to_finer(
        self, cells: np.ndarray, span: np.ndarray, level: int
    ) -> np.ndarray:
        """Which of the leaf ``cells`` of ``level`` touch a finer patch (at a corner too)."""
        ndim = self.ndim
        # cells of this level under a finer patch
        shape = tuple(int(n) for n in self.hierarchy.level_shape(level))
        covered = np.zeros(shape, dtype=bool)
        for patch in self.hierarchy.patches:
            if patch.level <= level:
                continue
            scales = self.hierarchy.level_scale(patch.level, level)
            index = tuple(
                slice(
                    max(int(np.floor(lo / scale)), 0),
                    min(int(np.ceil(hi / scale)), n),
                )
                for (lo, hi), n, scale in zip(patch.box, shape, scales, strict=True)
            )
            covered[index] = True
        if not covered.any():
            return np.zeros(cells.size, dtype=bool)
        # the coarse cells that touch a covered cell (also at an edge or corner)
        padded = covered
        for axis in range(ndim):
            width = [(0, 0)] * ndim
            width[axis] = (1, 1)
            padded = np.pad(
                padded,
                width,
                mode="wrap" if self._periodic[axis] else "constant",
            )
        near = np.zeros(shape, dtype=bool)
        for shift in itertools.product((-1, 0, 1), repeat=ndim):
            if not any(shift):
                continue
            near |= padded[
                tuple(
                    slice(1 + d, 1 + d + n) for d, n in zip(shift, shape, strict=True)
                )
            ]
        local = np.asarray(self.cell_lower[cells], dtype=np.int64) // span
        return near[tuple(local.T)]

    def _find_constraints(
        self, change: NodeChange | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Find the nodes on coarser cells' edges and faces, and what each hangs from.

        A node on the boundary of a coarser leaf cell (not one of its corners)
        hangs: it takes the multilinear interpolant of that cell's corners, from
        the coarsest such cell. In 2D that is the linear interpolant along the
        coarse edge; in 3D also the bilinear one on a coarse face. In 1D a
        cell's faces are nodes, and no node hangs.

        Only the coarse cells next to a finer patch can carry a hanging node:
        the boundary points of the other coarse cells are corners of no leaf
        cell. Their edge and face points are looked up in the node numbering.
        After a move (``change``) only the cells at its region are looked at.

        Returns the hanging nodes (increasing), and for each the corners of its
        cell and their weights, which may hang themselves; ``None`` if none hangs.
        """
        if self.ndim == 1:
            return None
        ndim = self.ndim
        corners = _corner_offsets(ndim)  # (2**ndim, ndim)
        slaves, masters, weights, levels = [], [], [], []
        candidates = np.flatnonzero(
            self.cell_span > 1
            if self.cell_span.ndim == 1
            else (self.cell_span > 1).any(axis=1)
        )
        if change is not None:
            move = change.move
            at_region = move.cells_in(
                move.near(move.region), self.cell_lower[candidates]
            )
            candidates = candidates[at_region]
        for level in range(self._finest):  # the coarsest first
            span = np.array(self.hierarchy.level_scale(self._finest, level))
            found = self.cell_span[candidates] == (
                span[0] if self.cell_span.ndim == 1 else span
            )
            cells = candidates[found if found.ndim == 1 else found.all(axis=1)]
            if not cells.size:
                continue
            if change is None:
                cells = cells[self._next_to_finer(cells, span, level)]
            if not cells.size:
                continue
            # the lattice points on the cell's boundary that are not its corners
            grid = np.stack(
                np.meshgrid(*(np.arange(s + 1) for s in span), indexing="ij"), axis=-1
            ).reshape(-1, ndim)
            ends = (grid == 0) | (grid == span)
            offsets = grid[ends.any(axis=1) & ~ends.all(axis=1)]
            # the multilinear weight of every corner at every such point
            fraction = offsets / span  # (p, ndim)
            weight = np.prod(
                np.where(
                    corners[None, :, :] == 1,
                    fraction[:, None, :],
                    1.0 - fraction[:, None, :],
                ),
                axis=2,
            )  # (p, 2**ndim)
            lower = self.cell_lower[cells][None, :, :] + offsets[:, None, :]
            node = self._lookup(*(lower[:, :, axis] for axis in range(ndim)))
            found = node >= 0
            if not found.any():
                continue
            slaves.append(node[found])
            masters.append(
                np.broadcast_to(
                    self.cell_corners[cells][None, :, :],
                    node.shape + (corners.shape[0],),
                )[found]
            )
            weights.append(
                np.broadcast_to(
                    weight[:, None, :],
                    (len(offsets), cells.size, weight.shape[1]),
                )[found]
            )
            levels.append(np.full(int(found.sum()), level))
        if not slaves:
            return None
        slave = np.concatenate(slaves)
        master = np.concatenate(masters)  # (k, 2**ndim)
        weight = np.concatenate(weights)  # (k, 2**ndim)
        # one constraint per node, from the coarsest cell on whose boundary it lies
        order = np.lexsort((np.concatenate(levels), slave))
        slave, master, weight = slave[order], master[order], weight[order]
        first = np.concatenate(([True], slave[1:] != slave[:-1]))
        return slave[first], master[first], weight[first]

    def _merged_constraints(
        self,
        change: NodeChange,
        found: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
        near: Closure,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """The constraints ``found`` in the closed region ``near`` of a move, the old elsewhere."""
        parts = []
        if found is not None:
            mine = near.holds(self.lattice[found[0]])
            parts.append(tuple(part[mine] for part in found))
        old = change.old._constraints
        if old is not None:
            slave = change.to_new[old[0]]
            keep = slave >= 0
            keep[keep] = ~near.holds(self.lattice[slave[keep]])
            parts.append((slave[keep], change.to_new[old[1][keep]], old[2][keep]))
        if not sum(part[0].size for part in parts):
            return None
        slave, master, weight = (
            np.concatenate(part) for part in zip(*parts, strict=True)
        )
        order = np.argsort(slave, kind="stable")
        return slave[order], master[order], weight[order]

    def _mark_moved_rows(self, change: NodeChange, near: Closure) -> None:
        """Mark in ``change`` the nodes whose row of `reduction` may differ from the old one.

        The nodes at the region that hang now or did before, and those that hang
        from one of them.
        """
        before = change.to_new[np.flatnonzero(change.old.hanging)]
        hang = np.concatenate((np.flatnonzero(self.hanging), before[before >= 0]))
        moved = np.zeros(self.num_nodes, dtype=bool)
        moved[hang[near.holds(self.lattice[hang])]] = True
        if self._constraints is not None:
            slave, master, _ = self._constraints
            for _ in range(self._finest + 1):
                more = moved[master].any(axis=1) & ~moved[slave]
                if not more.any():
                    break
                moved[slave[more]] = True
        change.moved_rows = moved

    def _find_hanging_nodes(self, change: NodeChange | None) -> None:
        """Set `hanging` and the interpolation `reduction`, keeping the rows a move leaves."""
        n = self.num_nodes
        found = self._find_constraints(change)
        self.hanging = np.zeros(n, dtype=bool)
        near = None
        if change is not None:
            near = change.move.closure(change.move.region)
            found = self._merged_constraints(change, found, near)
        #: The hanging nodes, the corners of the cell each hangs from and their
        #: weights, before the corners that hang themselves are replaced.
        self._constraints = found
        if found is None:
            self.hanging_rows = sparse.csr_matrix((0, n))
            if change is not None:
                assert near is not None
                change.moved_rows = np.zeros(n, dtype=bool)
                self._mark_moved_rows(change, near)
            return
        slave, master, weight = found
        self.hanging[slave] = True
        nonzero = weight != 0.0
        index = index_type(n)
        # the rows of the hanging nodes alone: the others are the identity
        rows = sparse.csr_matrix(
            (
                weight[nonzero],
                (
                    np.repeat(np.arange(slave.size, dtype=index), nonzero.sum(axis=1)),
                    master[nonzero].astype(index),
                ),
            ),
            shape=(slave.size, n),
        )
        place = np.zeros(n, dtype=index)
        place[slave] = np.arange(slave.size, dtype=index)
        # an end of the edge may itself hang on a still coarser cell
        for _ in range(self._finest + 1):
            hangs = self.hanging[rows.indices]
            if not hangs.any():
                break
            # `free` shares the index arrays of `rows`: nothing may change them in place
            free = sparse.csr_matrix(
                (np.where(hangs, 0.0, rows.data), rows.indices, rows.indptr),
                shape=rows.shape,
            )
            counts = np.concatenate(([0], np.cumsum(hangs)))[rows.indptr]
            chain = sparse.csr_matrix(
                (rows.data[hangs], place[rows.indices[hangs]], counts),
                shape=(slave.size, slave.size),
            )
            rows = sparse.csr_matrix(free + chain @ rows)
            rows.eliminate_zeros()
        else:
            raise RuntimeError("the hanging-node constraints do not close")
        rows.sort_indices()
        self.hanging_rows = rows
        if change is not None:
            assert near is not None
            self._mark_moved_rows(change, near)

    def _splice_cells(self, change: NodeChange) -> None:
        """The leaf cells and nodes after a move: the old ones outside its region, new in it."""
        move, old = change.move, change.old
        lower, span, patch = leaf_cells(self.hierarchy, move)
        # the new cells' corners: the distinct ones in the order of the numbering
        self.cell_lower, self.cell_span = lower, span
        keys, inverse = np.unique(self._corner_keys(slice(None)), return_inverse=True)
        cells, corners = old.cell_corners.shape[0] + span.shape[0], 2**self.ndim
        nodes = old.num_nodes + keys.size
        shape = tuple(int(n) + 1 for n in self._cells)
        points = np.empty((keys.size, self.ndim), dtype=old.lattice.dtype)
        for axis, values in enumerate(np.unravel_index(keys, shape)):
            points[:, axis] = values
        integer = np.dtype(index_type(nodes))
        span_width = 1 if old.cell_span.ndim == 1 else old.cell_span.shape[1]
        self.cell_lower = np.empty((cells, self.ndim), dtype=np.int32)
        self.cell_span = np.empty((cells, *old.cell_span.shape[1:]), dtype=np.int32)
        self.cell_patch = np.empty(cells, dtype=np.int32)
        self.cell_corners = np.empty((cells, corners), dtype=integer)
        self.lattice = np.empty((nodes, self.ndim), dtype=old.lattice.dtype)
        change.to_new = np.empty(old.num_nodes, dtype=np.int64)
        change.cells_old = np.empty(old.cell_span.shape[0], dtype=np.int64)
        change.cells_new = np.empty(old.cell_span.shape[0], dtype=np.int64)
        came = np.empty(span.shape[0], dtype=np.int64)
        counts = np.empty(3, dtype=np.int64)
        run: Any = splice_cells.kernel
        kinds = {old.cell_corners.dtype, integer, old.lattice.dtype}
        if kinds != {np.dtype(np.int32)}:  # more nodes than the compiled kernel counts
            run = splice_cells_numpy.splice_cells
        run(
            old.cell_lower,
            old.cell_span.reshape(-1),
            old.cell_patch,
            old.cell_corners,
            old.lattice,
            move.region.astype(np.int64).reshape(-1),
            np.array(move.region.shape, dtype=np.int64),
            np.array(move.level_scale(move.finest), dtype=np.int64),
            span_width,
            move.new_numbers(),
            lower,
            span.reshape(-1),
            patch,
            points,
            inverse.reshape(-1, corners).astype(np.int64),
            self.cell_lower,
            self.cell_span.reshape(-1),
            self.cell_patch,
            self.cell_corners,
            self.lattice,
            change.to_new,
            change.cells_old,
            change.cells_new,
            came,
            counts,
        )
        cells, stay, self.num_nodes = (int(count) for count in counts)
        # the arrays were made for the old and the new cells together
        self.cell_lower = self.cell_lower[:cells]
        self.cell_span = self.cell_span[:cells]
        self.cell_patch = self.cell_patch[:cells]
        self.cell_corners = self.cell_corners[:cells]
        self.lattice = self.lattice[: self.num_nodes]
        change.cells_old = change.cells_old[:stay]
        change.cells_new = change.cells_new[:stay]
        change.came = np.zeros(cells, dtype=bool)
        change.came[came] = True
        self._table = self._keys = None
        self._by_table = False

    def _mapped_geometry(self) -> tuple[np.ndarray, np.ndarray]:
        r"""The physical edge lengths and centres of the mapped leaf cells.

        The lengths are those of the logical edges at the cell's centre,
        ``|\partial F/\partial\xi_a| h_a``; the centre is ``F`` of the logical
        centre. A mapped cell is curved, so these are the lengths of its axes
        through the centre, not a box's.
        """
        centers = self.logical_lower + 0.5 * self.logical_span
        coordinates = tuple(centers[:, axis] for axis in range(self.ndim))
        physical = np.column_stack(self.hierarchy.physical_points(coordinates))
        jacobian = self.hierarchy.map.jacobian(coordinates)  # type: ignore[union-attr]
        lengths = self.logical_span * np.sqrt(np.sum(jacobian**2, axis=0)).T
        return lengths, physical

    def _physical(self, logical: np.ndarray) -> np.ndarray:
        """Physical coordinates ``(k, ndim)`` of logical ones (the same on uniform axes)."""
        if not (self.hierarchy.graded or self.hierarchy.mapped):
            return logical
        return np.column_stack(
            self.hierarchy.physical_points(tuple(logical.T))
        ).reshape(logical.shape)

    # The boundary ----------------------------------------------------------------#
    def _outer_cells(
        self, domain: np.ndarray, base_span: tuple[int, ...], axis: int, side: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """The leaf cells with no cell beyond their ``side`` along ``axis``.

        Those on the bounding box, and those at a gap of ``domain`` (the base cells in
        the domain, of ``base_span`` finest cells per axis).
        """
        lower, span = self.cell_lower, self.cell_span
        size = int(self._cells[axis])
        beyond = lower[:, axis] + span_along(span, axis) if side else lower[:, axis] - 1
        none = np.zeros(0, dtype=np.int64)
        on_face = none
        if not self._periodic[axis]:
            on_face = np.flatnonzero(beyond >= size if side else beyond < 0)
        if domain.all():
            return on_face, none
        where = [lower[:, a] for a in range(self.ndim)]
        where[axis] = (
            beyond % size if self._periodic[axis] else np.clip(beyond, 0, size - 1)
        )
        gap = ~domain[tuple(w // s for w, s in zip(where, base_span, strict=True))]
        gap[on_face] = False
        return on_face, np.flatnonzero(gap)

    def _find_boundary_nodes(self) -> None:
        """The node numbers on every part of the boundary, without its pieces."""
        hierarchy = self.hierarchy
        base_span = hierarchy.level_scale(self._finest)
        domain = np.zeros(hierarchy.level_shape(0), dtype=bool)
        for patch in hierarchy.patches_at_level(0):
            domain[tuple(slice(i0, i1) for i0, i1 in patch.box)] = True
        offsets = _corner_offsets(self.ndim)
        empty = np.zeros(0, dtype=self.cell_corners.dtype)
        nodes: dict[str, np.ndarray] = {}
        inner: list[np.ndarray] = []
        for face, (axis, side) in faces_of(self.ndim).items():
            on_face, inside = self._outer_cells(domain, base_span, axis, side)
            on_side = np.flatnonzero(offsets[:, axis] == side)
            cells = on_face
            nodes[face] = (
                np.unique(self.cell_corners[cells][:, on_side].reshape(-1))
                if cells.size
                else empty
            )
            cells = inside
            if cells.size:
                inner.append(
                    np.unique(self.cell_corners[cells][:, on_side].reshape(-1))
                )
        nodes[INNER] = np.unique(np.concatenate(inner)) if inner else empty
        self._face_nodes = nodes

    def _cell_lengths(self, cells: np.ndarray | slice, axis: int) -> np.ndarray:
        """Physical lengths along ``axis`` of the leaf cells ``cells``."""
        span = span_along(self.cell_span, axis)[cells]
        if self.hierarchy.axis_nodes[axis] is None:
            return span * self._spacing[axis]
        positions = self.hierarchy.node_positions(self._finest, axis)
        low = self.cell_lower[cells, axis]
        return positions[low + span] - positions[low]

    def _find_boundary(self) -> None:
        """Find the sides of leaf cells on the boundary of the domain and name their face.

        A side of a leaf cell (an edge in 2D, a face in 3D) is on the boundary if
        there is no cell beyond it: on a face of the bounding box (``"x_lower"``,
        ...), or inside the box where the domain does not fill it (``"inner"``).
        In 1D the side is the cell's end node, of measure 1 (per unit area).
        """
        # the base cells in the domain: the leaf cells tile them, so a lattice
        # cell is in a leaf cell where its base cell is in the domain
        hierarchy = self.hierarchy
        base_span = hierarchy.level_scale(self._finest)
        domain = np.zeros(hierarchy.level_shape(0), dtype=bool)
        for patch in hierarchy.patches_at_level(0):
            domain[tuple(slice(i0, i1) for i0, i1 in patch.box)] = True
        faces = faces_of(self.ndim)
        edges = {face: ([], [], []) for face in (*faces, INNER)}
        offsets = _corner_offsets(self.ndim)
        lower = self.cell_lower
        span = self.cell_span
        for face, (axis, side) in faces.items():
            on_face, inside = self._outer_cells(domain, base_span, axis, side)
            # the corners on that side of a cell, the lowest first: its two ends
            # in 2D (one node twice in 1D), the four corners of a face in 3D
            on_side = np.flatnonzero(offsets[:, axis] == side)
            if self.ndim == 1:
                on_side = np.repeat(on_side, 2)
            for name, cells in (
                (face, on_face),
                (INNER, inside),
            ):
                if not cells.size:
                    edges[name][0].append(
                        np.zeros((0, on_side.size), dtype=self.cell_corners.dtype)
                    )
                    edges[name][1].append(np.zeros(0))
                    edges[name][2].append(np.zeros((0, self.ndim)))
                    continue
                if self.mapped:
                    from patchwork.spaces.mapped import face_measures_at

                    mapping = hierarchy.map
                    assert mapping is not None
                    position = self.logical_lower[cells].copy()
                    if side:
                        position[:, axis] += self.logical_span[cells, axis]
                    face_span = self.logical_span[cells].copy()
                    face_span[:, axis] = 0.0
                    area = face_measures_at(
                        mapping,
                        axis,
                        tuple(position[:, a] for a in range(self.ndim)),
                        tuple(face_span[:, a] for a in range(self.ndim)),
                    )
                else:
                    area = np.ones(cells.size)
                    for other in range(self.ndim):
                        if other != axis:
                            area = area * self._cell_lengths(cells, other)
                edges[name][0].append(self.cell_corners[cells][:, on_side])
                edges[name][1].append(area)
                # the middle of each boundary piece, physical only on mapped or graded axes
                midpoint = np.empty((cells.size, self.ndim))
                for a in range(self.ndim):
                    if a == axis:
                        midpoint[:, a] = lower[cells, a] + (
                            span_along(span, a)[cells] if side else 0
                        )
                    else:
                        midpoint[:, a] = (
                            lower[cells, a] + 0.5 * span_along(span, a)[cells]
                        )
                edges[name][2].append(
                    self._physical(self._origin + midpoint * self._spacing)
                )
        width = max(2, 2 ** (self.ndim - 1))
        self._boundary = {
            face: (
                np.concatenate(corners).reshape(-1, width),
                np.concatenate(measure),
                np.concatenate(midpoint).reshape(-1, self.ndim),
            )
            for face, (corners, measure, midpoint) in edges.items()
        }

    def _keep_the_walls_inside(self) -> None:
        """Round the spacing up where a point on an upper wall would lie past the last cell.

        The kernels divide by it, or multiply by its inverse, in float64 and take a point
        inside up to ``position <= cells``; without this either can round to just above and
        a marker exactly on an upper bound of the domain loses its charge. A few units in
        the last place.
        """
        hierarchy = self.hierarchy
        for axis, (_, upper) in enumerate(hierarchy.bounds):
            if self._periodic[axis]:
                continue
            wall = upper
            if hierarchy.axis_nodes[axis] is not None:
                wall = float(hierarchy.to_logical(axis, np.array([upper]))[0])
            length = wall - self._origin[axis]
            cells = self._cells[axis]
            while (
                length / self._spacing[axis] > cells
                or length * (1.0 / self._spacing[axis]) > cells
            ):
                self._spacing[axis] = np.nextafter(self._spacing[axis], np.inf)

    def _share_volumes(self, sizes: np.ndarray, change: NodeChange | None) -> None:
        """Set `volumes`: a share of the ``sizes`` of the cells around every node.

        After a move only for the corners of the cells that came or went.
        """
        parts = 2**self.ndim
        around: slice | np.ndarray = slice(None)
        corners = np.zeros(self.num_nodes, dtype=bool)
        if change is not None:
            corners[self.cell_corners[change.came]] = True
            gone = change.to_new[change.old.cell_corners[change.cells_gone()]]
            corners[gone[gone >= 0]] = True
            around = any_corner(corners, self.cell_corners)
        shares = sizes[around] / parts
        if change is None:
            # one corner of the cells at a time takes less memory
            self.volumes = np.zeros(self.num_nodes)
            for corner in range(parts):
                self.volumes += np.bincount(
                    self.cell_corners[:, corner],
                    weights=shares,
                    minlength=self.num_nodes,
                )
        else:
            self.volumes = np.bincount(
                self.cell_corners[around].reshape(-1),
                weights=np.repeat(shares, parts),
                minlength=self.num_nodes,
            ).astype(float)  # integers where no cell changed (a move of ranks only)
            stays = np.flatnonzero(change.to_new >= 0)
            place = change.to_new[stays]
            same = ~corners[place]
            self.volumes[place[same]] = change.old.volumes[stays[same]]

    @sp.profile("patchwork.composite_nodes", tags=PROFILE_TAGS)
    def __init__(
        self,
        hierarchy: AMRHierarchy,
        *,
        coarse: bool = False,
        change: NodeChange | None = None,
    ) -> None:
        """Number the nodes of ``hierarchy`` and find its leaf cells and hanging nodes.

        ``coarse`` builds the pieces a multigrid coarse level needs: no control
        volumes and only the boundary node sets (not the pieces, measures and
        midpoints). ``change`` takes what a regrid left from the nodes of the
        hierarchy before it, and gets the maps between the two; the result is
        that of a fresh numbering.
        """
        self.hierarchy = hierarchy
        finest = hierarchy.max_level
        self.ndim = ndim = hierarchy.ndim
        self.cell_lower: np.ndarray
        self.cell_span: np.ndarray
        self.cell_patch: np.ndarray
        self.cell_corners: np.ndarray
        self.lattice: np.ndarray
        self.volumes: np.ndarray
        self._finest = finest
        self._cells = np.asarray(hierarchy.level_shape(finest), dtype=np.int64)
        self._periodic = tuple(hierarchy.periodic)
        self._spacing = np.array(hierarchy.spacing(finest), dtype=float)
        self._origin = np.asarray(hierarchy.lower_bound, dtype=float)
        self._keep_the_walls_inside()
        # the mesh arguments of the deposit kernels (`_deposit_maps`)
        self._maps: tuple[Any, ...] | None = None

        if change is None:
            self.cell_lower, self.cell_span, self.cell_patch = leaf_cells(
                self.hierarchy
            )
        else:
            self._splice_cells(change)
        self._cell_ranks: np.ndarray | None = None
        self._node_ranks: np.ndarray | None = None
        #: Whether a coordinate map takes the logical cells to the physical domain.
        self.mapped = bool(hierarchy.mapped)
        self._logical_lower: np.ndarray | None = None
        self._logical_span: np.ndarray | None = None
        self._cell_size: np.ndarray | None = None
        self._cell_centers: np.ndarray | None = None

        if change is None:
            # the lattice table of the numbering serves the lookups of the
            # hanging nodes too
            self._number()
            assert self._keys is not None
            # the lattice table has served the numbering: `_lookup` searches the
            # sorted keys from here on (a coarser level's nodes are found by
            # their lattice coordinates and the leaf map, not the table)
            self._table = None
            self.lattice = np.empty(
                (self.num_nodes, ndim), dtype=index_type(int(self._cells.max()) + 1)
            )
            rest = self._keys
            for axis in range(ndim - 1, 0, -1):
                # `//` by a number is much faster than `np.divmod`
                size = int(self._cells[axis]) + 1
                along = rest // size
                self.lattice[:, axis] = rest - along * size
                rest = along
            self.lattice[:, 0] = rest
        if hierarchy.mapped:
            self.coordinates = self._physical(
                self._origin + self.lattice * self._spacing
            )
        else:
            # on a graded axis the base nodes to the last bit, the ends on the bounds
            self.coordinates = np.empty((self.num_nodes, ndim))
            for axis in range(ndim):
                self.coordinates[:, axis] = hierarchy.node_positions(
                    self._finest, axis
                )[self.lattice[:, axis]]

        if self.mapped:
            mapping = hierarchy.map
            assert mapping is not None
            self._cell_size, self._cell_centers = self._mapped_geometry()
            volumes = mapped_cell_volumes(
                mapping, self.logical_lower, self.logical_span
            )
        else:
            # the physical cell lengths only where a cell is asked for them
            # (uniform axes: span times spacing exactly)
            if any(nodes is not None for nodes in hierarchy.axis_nodes):
                volumes = np.ones(self.cell_patch.size)
                for axis in range(ndim):
                    if hierarchy.axis_nodes[axis] is None:
                        volumes *= (
                            span_along(self.cell_span, axis) * self._spacing[axis]
                        )
                    else:
                        positions = hierarchy.node_positions(self._finest, axis)
                        low = self.cell_lower[:, axis]
                        volumes *= (
                            positions[low + span_along(self.cell_span, axis)]
                            - positions[low]
                        )
            else:
                spans = self.cell_span.astype(float)
                volumes = (
                    spans**ndim if spans.ndim == 1 else np.prod(spans, axis=1)
                ) * float(np.prod(self._spacing))
        self._leaf_map: np.ndarray | None = None
        self._reduction: sparse.csr_matrix | None = None
        self._find_hanging_nodes(change)
        self._num_patches = len(hierarchy.patches)
        self._patch_nodes: dict[tuple, np.ndarray] = {}
        self._reads: tuple[np.ndarray, np.ndarray] | None = None
        self._reads_by_patch: list | None = None
        # the flat indices of `from_patches`, by the halo and the side of the field
        self._flat_reads: dict[tuple[int, bool], Any] = {}
        self._outside: dict[int, np.ndarray | None] = {}
        self._face_nodes: dict[str, np.ndarray] | None = None
        if coarse:
            self.volumes = np.zeros(0)
            self._boundary = {}
            self._find_boundary_nodes()
        else:
            self._share_volumes(volumes, change)
            self._find_boundary()
        # the sorted keys are only needed by `_lookup`: rebuild them from the
        # lattice when a lookup is asked for after the build
        self._keys = None
        # the distributed transports (`owned`, `deposit_owned`), made when first used
        self._owned_deposit: OwnedDeposit | None = None

    def _all_rows(self) -> sparse.csr_matrix:
        """`hanging_rows` between the rows of the other nodes, which are the identity."""
        n, rows = self.num_nodes, self.hanging_rows
        slave = np.flatnonzero(self.hanging)
        if not slave.size:
            return sparse.csr_matrix(sparse.identity(n))
        counts = np.ones(n, dtype=np.intp)  # 32 bits in Pyodide: `repeat` takes no more
        counts[slave] = np.diff(rows.indptr)
        indptr = np.concatenate(([0], np.cumsum(counts)))
        filled = np.repeat(self.hanging, counts)
        integer = index_type(max(n, int(indptr[-1])))
        indices = np.empty(filled.size, dtype=integer)
        data = np.ones(filled.size)
        indices[filled] = rows.indices
        data[filled] = rows.data
        indices[~filled] = np.flatnonzero(~self.hanging)
        return sparse.csr_matrix((data, indices, indptr.astype(integer)), shape=(n, n))

    @property
    def reduction(self) -> sparse.csr_matrix:
        """The interpolation ``T`` of all nodes, built when it is first asked for."""
        if self._reduction is None:
            self._reduction = self._all_rows()
        return self._reduction

    # Lazy leaf-cell geometry and ranks -----------------------------------------#
    @property
    def cell_size(self) -> np.ndarray:
        """Physical edge lengths of every leaf cell, ``(m, ndim)``."""
        if self._cell_size is None:
            size = np.empty((self.cell_patch.size, self.ndim))
            for axis in range(self.ndim):
                if self.hierarchy.axis_nodes[axis] is None:
                    size[:, axis] = (
                        span_along(self.cell_span, axis) * self._spacing[axis]
                    )
                else:
                    positions = self.hierarchy.node_positions(self._finest, axis)
                    low = self.cell_lower[:, axis]
                    size[:, axis] = (
                        positions[low + span_along(self.cell_span, axis)]
                        - positions[low]
                    )
            self._cell_size = size
        return self._cell_size

    @property
    def cell_centers(self) -> np.ndarray:
        """Physical centres of every leaf cell, ``(m, ndim)``."""
        if self._cell_centers is None:
            lower = self._physical(self._origin + self.cell_lower * self._spacing)
            self._cell_centers = lower + self.cell_size / 2
        return self._cell_centers

    @property
    def logical_lower(self) -> np.ndarray:
        """Logical lower corners of the leaf cells, ``(m, ndim)``."""
        if self._logical_lower is None:
            self._logical_lower, self._logical_span = logical_cells(self)
        return self._logical_lower

    @property
    def logical_span(self) -> np.ndarray:
        """Logical edge lengths of the leaf cells, ``(m, ndim)``."""
        if self._logical_span is None:
            self._logical_lower, self._logical_span = logical_cells(self)
        return self._logical_span

    @property
    def cell_ranks(self) -> np.ndarray:
        """The rank of the hierarchy's communicator that holds every leaf cell."""
        if self._cell_ranks is None:
            ranks = np.empty(self.cell_patch.size, dtype=np.int32)
            patches = self.hierarchy.patches
            starts = np.searchsorted(
                self.cell_patch, np.arange(len(patches) + 1), side="left"
            )
            for number, patch in enumerate(patches):
                first, last = int(starts[number]), int(starts[number + 1])
                if first == last:
                    continue
                # a patch on several ranks: its rows of cells split over them as
                # its arrays are (near-even, along the first axis)
                span = self.hierarchy.level_scale(self._finest, patch.level)[0]
                rows = (
                    np.asarray(self.cell_lower[first:last, 0], dtype=np.int64) // span
                    - patch.box[0][0]
                )
                chunks = np.array_split(np.arange(patch.shape[0]), len(patch.ranks))
                row_rank = np.concatenate(
                    [
                        np.full(chunk.size, rank, dtype=np.int32)
                        for chunk, rank in zip(chunks, patch.ranks, strict=True)
                    ]
                )
                ranks[first:last] = row_rank[rows]
            self._cell_ranks = ranks
        return self._cell_ranks

    @property
    def node_ranks(self) -> np.ndarray:
        """The rank that owns every node in a distributed solve."""
        if self._node_ranks is None:
            ranks = np.full(self.num_nodes, np.iinfo(np.int32).max, dtype=np.int32)
            np.minimum.at(
                ranks,
                self.cell_corners.reshape(-1),
                np.repeat(self.cell_ranks, 2**self.ndim),
            )
            self._node_ranks = ranks
        return self._node_ranks

    def _leaf_cells(self) -> np.ndarray:
        """The leaf cell that covers every cell of the finest lattice."""
        if self._leaf_map is None:
            count = self.cell_patch.size
            kind = index_type(max(count, 1))
            leaf = np.full(tuple(self._cells), -1, dtype=kind)
            paint_cells(
                leaf, self.cell_lower, self.cell_span, np.arange(count, dtype=kind)
            )
            self._leaf_map = leaf
        return self._leaf_map

    def _logical(self, points: np.ndarray) -> np.ndarray:
        """Logical coordinates ``(ndim, k)`` of physical points (the same on uniform axes)."""
        return logical_points(self.hierarchy, points)

    def arm_lengths(self, nodes: np.ndarray, axis: int, step: np.ndarray) -> np.ndarray:
        """Physical distances from ``nodes`` to the lattice points ``step`` away along ``axis``.

        ``step`` (an array, or a number) is in finest-lattice units and may be
        negative. On a periodic axis the step wraps around; elsewhere the lattice
        point must be in the domain. On a uniform axis ``|step| h``; on a mapped
        hierarchy the chord between the two physical points.
        """
        if self.hierarchy.mapped:
            return self.point_lengths(self.lattice[nodes], axis, step)
        return self.lattice_lengths(self.lattice[nodes, axis], axis, step)

    def point_lengths(
        self, start: np.ndarray, axis: int, step: np.ndarray
    ) -> np.ndarray:
        """Physical chord lengths from full lattice points ``start`` ``(k, ndim)``.

        ``step`` is along ``axis`` in finest-lattice units. On a periodic axis the
        point beyond the seam is the map's periodic image, so no wrap is needed.
        """
        hierarchy = self.hierarchy
        start = np.asarray(start, dtype=np.int64)
        step = np.broadcast_to(np.asarray(step, dtype=np.int64), (start.shape[0],))
        target = start.copy()
        target[:, axis] += step
        if not self._periodic[axis] and (
            (target[:, axis] < 0).any() or (target[:, axis] > self._cells[axis]).any()
        ):
            raise ValueError("an arm leaves the domain along a non-periodic axis")
        logical = self._origin + start * self._spacing
        beyond = self._origin + target * self._spacing
        first = np.column_stack(hierarchy.physical_points(tuple(logical.T)))
        second = np.column_stack(hierarchy.physical_points(tuple(beyond.T)))
        return np.linalg.norm(second - first, axis=1)

    def lattice_lengths(
        self, start: np.ndarray, axis: int, step: np.ndarray
    ) -> np.ndarray:
        """Physical distances from finest-lattice coordinates ``start`` along ``axis`` by ``step``.

        As `arm_lengths`, from lattice coordinates instead of nodes.
        """
        hierarchy = self.hierarchy
        start = np.asarray(start, dtype=np.int64)
        step = np.broadcast_to(np.asarray(step, dtype=np.int64), start.shape)
        if hierarchy.axis_nodes[axis] is None:
            return np.abs(step) * self._spacing[axis]
        positions = hierarchy.node_positions(self._finest, axis)
        count = int(self._cells[axis])
        target = start + step
        shift = np.zeros_like(target)
        if self._periodic[axis]:
            shift = np.floor_divide(target, count)
            target = target - shift * count
        elif (target < 0).any() or (target > count).any():
            raise ValueError("an arm leaves the domain along a non-periodic axis")
        period = positions[-1] - positions[0]
        return np.abs(positions[target] + shift * period - positions[start])

    # Patches -------------------------------------------------------------------#
    def patch_nodes(self, patch: Patch) -> np.ndarray:
        """Node numbers of the nodes of ``patch``, in its node shape (read-only).

        Found at the first call for a patch and kept: a patch's nodes are the same
        as long as the hierarchy is.
        """
        return self.nodes_of_patches([patch])[0]

    def nodes_of_patches(self, patches: Sequence[Patch]) -> list[np.ndarray]:
        """`patch_nodes` of each of ``patches``, as `DistributedNodes` gives them in one exchange.

        The patches of one level and shape are looked up together.
        """
        keys = [(patch.level, patch.box) for patch in patches]
        groups: dict[tuple, list[tuple]] = {}
        for patch, key in zip(patches, keys, strict=True):
            if key not in self._patch_nodes:
                groups.setdefault((patch.level, patch.node_shape), []).append(key)
        for (level, shape), members in groups.items():
            spans = self.hierarchy.level_scale(self._finest, level)
            lower = np.array([[lo for lo, _ in box] for _, box in members])
            index = boxes_cells(lower, shape)
            nodes = self._lookup(
                *(along * span for along, span in zip(index, spans, strict=True))
            )
            if (nodes < 0).any():
                raise RuntimeError("a patch node is not a node of the composite mesh")
            nodes.flags.writeable = False
            self._patch_nodes.update(
                zip(members, nodes.reshape(-1, *shape), strict=True)
            )
        return [self._patch_nodes[key] for key in keys]

    def _node_reads(self) -> tuple[np.ndarray, np.ndarray]:
        """The patch every node's value is read from, and the node's index there.

        The patch as numbered in `AMRHierarchy.patches`, the index in its own nodes in
        C order. A node shared by several patches is read from the finest, the last of
        that level in the order of the patches; a node on a periodic seam that a patch
        holds twice, from the upper copy. Built at the first call.
        """
        if self._reads is None:
            nodes = self.nodes_of_patches(self.hierarchy.patches)
            every = np.concatenate([part.reshape(-1) for part in nodes])
            # the last copy of every node: the finest patch's, the upper on a seam
            last = np.full(self.num_nodes, -1, dtype=np.int64)
            np.maximum.at(last, every, np.arange(every.size))
            if (last < 0).any():
                raise RuntimeError("a node of the composite mesh is in no patch")
            starts = np.cumsum([0] + [part.size for part in nodes])
            holder = np.searchsorted(starts, last, side="right") - 1
            self._reads = holder, last - starts[holder]
        return self._reads

    def _patch_reads(self) -> list[tuple[np.ndarray, tuple[np.ndarray, ...]]]:
        """`_node_reads` by patch: the nodes read from it, and their indices per axis."""
        if self._reads_by_patch is None:
            holder, place = self._node_reads()
            patches = self.hierarchy.patches
            order = np.argsort(holder, kind="stable")
            bounds = np.searchsorted(holder[order], np.arange(len(patches) + 1))
            parts = np.split(order, bounds[1:-1])
            self._reads_by_patch = [
                (part, np.unravel_index(place[part], patch.node_shape))
                for part, patch in zip(parts, patches, strict=True)
            ]
        return self._reads_by_patch

    def to_patches(self, values: np.ndarray, name: str) -> None:
        """Write node values into the node-centered field ``name``.

        ``(n,)``, or ``(n, components)`` for a field with ``num_components``.
        """
        patches = self.hierarchy.local_patches
        for patch, nodes in zip(patches, self.nodes_of_patches(patches), strict=True):
            array = patch.field(name)
            block = tuple(slice(b0, b1) for b0, b1 in array.layout.index_bounds)
            array.local[...] = values[nodes][block]

    def from_patches(self, name: FieldLike) -> np.ndarray:
        """Node values ``(n,)`` of the node-centered field ``name`` (or its storage).

        A field with ``num_components`` gives ``(n, components)``.

        Where patches share a node the finest one's value is taken. Collective:
        every patch array is gathered (on one rank, read in place, in one gather from
        the field's flat array). Which nodes come from which patch is found at the first
        call. Fields on the device give a device array.
        """
        hierarchy = self.hierarchy
        if len(hierarchy.patches) != self._num_patches:
            raise ValueError(
                "the hierarchy has other patches than when it was numbered"
            )
        module, on_gpu = np, False
        first = next((patch for patch in hierarchy.patches if patch.is_local), None)
        if first is not None:
            local = hierarchy._array(first, name).local
            module, on_gpu = xp.get_array_module(local), xp.is_gpu(local)
        count = hierarchy.num_components(name)
        values = module.empty(
            self.num_nodes if count is None else (self.num_nodes, count)
        )
        serial = hierarchy.comm.Get_size() == 1
        # a field without halos may not be in a flat array yet: moving it there would
        # detach the views that the caller has of its patches
        flat = None
        if serial:
            flat = (
                hierarchy._flats.get(name)
                if isinstance(name, str)
                else hierarchy.storage(name)
            )
        if flat is not None:
            from patchwork.mesh.schedules import placement  # noqa: PLC0415

            where = placement(hierarchy, name)
            key = (where.halo, bool(on_gpu))
            if key not in self._flat_reads:
                holder, place = self._node_reads()
                index = flat.offsets[holder] + where.stored(holder, place)
                self._flat_reads[key] = module.asarray(index)
            read = flat.values[self._flat_reads[key]]  # with an axis of components
            values[...] = read.reshape(values.shape)
            return values
        for patch, (nodes, index) in zip(
            hierarchy.patches, self._patch_reads(), strict=True
        ):
            if serial:
                data = hierarchy._array(
                    patch, name
                ).local  # the whole patch, without halos
            else:
                data = hierarchy.gather(patch, name)
            if on_gpu:
                nodes = module.asarray(nodes)
                index = tuple(module.asarray(part) for part in index)
            values[nodes] = module.asarray(data)[index]
        return values

    def face_pieces(self, face: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The sides of leaf cells on a part of the boundary.

        ``face`` is a face of the bounding box (``"x_lower"``, ...) or
        ``"inner"``. Returns the corner nodes of every piece, ``(k, 2**(ndim-1))``
        (in 1D the node twice), its measure (length in 2D, area in 3D, 1 in 1D)
        and its midpoint ``(k, ndim)``.
        """
        return self._boundary[face]

    def face_edges(
        self, face: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The cell edges on a part of the boundary of a 1D or 2D mesh.

        Returns the two end nodes of every edge, its length and its midpoint
        ``(k, ndim)``. In 1D an edge is a node: both ends are that node and its
        length is 1. In 3D the boundary is made of faces: see `face_pieces`.
        """
        if self.ndim == 3:
            raise ValueError("a 3D boundary is made of faces: use face_pieces")
        corners, measure, midpoint = self._boundary[face]
        return corners[:, 0], corners[:, -1], measure, midpoint

    def face_nodes(self, face: str) -> np.ndarray:
        """Node numbers of the nodes on a part of the boundary (see `face_pieces`)."""
        if self._face_nodes is not None:
            return self._face_nodes[face]
        return np.unique(self._boundary[face][0])

    def face_measure(self, face: str) -> np.ndarray:
        """Measure of a part of the boundary that belongs to every node: zero away from it.

        Each piece's measure is shared equally by its corners.
        """
        corners, measure, _ = self._boundary[face]
        share = np.zeros(self.num_nodes)
        np.add.at(
            share,
            corners.reshape(-1),
            np.repeat(measure / corners.shape[1], corners.shape[1]),
        )
        return share

    # Mass ------------------------------------------------------------------------#
    @method(
        equations={
            "mass": r"u^\top M_0 u = \int u_h^2\, dV, \qquad M_0 = \sum_K P_K^\top M_{0,K} P_K",
            "lumped": r"M_0 = \mathrm{diag}(V_p)",
        },
        assumptions=(
            "on all nodes, hanging ones included: for the free nodes use $T^\\top M_0 T$",
            "Cartesian measure, also on an $(r, z)$ hierarchy",
        ),
        components=("patchwork.spaces.mass.node_mass_blocks",),
    )
    def mass(
        self,
        lumped: bool = True,
        weight: np.ndarray | float | None = None,
        metric: str = "cartesian",
    ) -> sparse.csr_matrix:
        """The node mass matrix ``M0``: ``u^T M0 u`` is the integral of ``u_h**2``.

        ``u_h`` is the (bi)linear interpolant of the node values in every leaf
        cell. ``lumped`` takes the vertex quadrature: ``diag(volumes)``, the
        control volumes of the finite-difference scheme; otherwise the exact
        (consistent) Q1 mass. For values on the free nodes, use ``T^T M0 T``.
        ``weight`` is a coefficient per leaf cell (a number or an array).
        ``metric="cylindrical"`` integrates over the rings of an r–z hierarchy
        (``2 pi r dr dz``, the radius the first axis); lumped, the vertex
        quadrature of that integral.
        """
        radius = metric_radius(self, metric)
        if self.mapped:
            from patchwork.spaces.mapped import node_mass_blocks as mapped_node_mass
            from patchwork.spaces.mass import cylindrical

            cylindrical(self.hierarchy, metric)
            if lumped and weight is None:
                return sparse.csr_matrix(sparse.diags(self.volumes))
            mapping = self.hierarchy.map
            assert mapping is not None
            blocks = mapped_node_mass(
                mapping, self.logical_lower, self.logical_span, lumped
            )
            if weight is not None:
                weight = np.broadcast_to(np.asarray(weight), blocks.shape[:1])
                blocks = blocks * weight[:, None, None]
            return scatter_blocks(
                blocks,
                self.cell_corners,
                self.cell_corners,
                (self.num_nodes, self.num_nodes),
            )
        if lumped and weight is None and radius is None:
            return sparse.csr_matrix(sparse.diags(self.volumes))
        blocks = node_mass_blocks(self.cell_size, lumped=lumped, radius=radius)
        if weight is not None:
            weight = np.broadcast_to(np.asarray(weight), blocks.shape[:1])
            blocks = blocks * weight[:, None, None]
        return scatter_blocks(
            blocks,
            self.cell_corners,
            self.cell_corners,
            (self.num_nodes, self.num_nodes),
        )

    # Interpolation ---------------------------------------------------------------#
    def level_shape(self, level: int) -> tuple[int, ...]:
        """Number of nodes of a level's lattice over the whole domain, per axis.

        A periodic axis has as many nodes as cells: the last node is the first.
        """
        cells = self.hierarchy.level_shape(level)
        return tuple(
            n if periodic else n + 1
            for n, periodic in zip(cells, self._periodic, strict=True)
        )

    def _bilinear(
        self, lower: Sequence[np.ndarray], fraction: Sequence[np.ndarray], level: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Columns and weights ``(n, 2**ndim)`` of (bi)linear interpolation on a level lattice."""
        shape = self.level_shape(level)
        index, weight = [], []
        for axis in range(self.ndim):
            upper = lower[axis] + 1
            if self._periodic[axis]:
                upper = upper % shape[axis]
            else:
                upper = np.minimum(upper, shape[axis] - 1)
            index.append((lower[axis], upper))
            weight.append((1.0 - fraction[axis], fraction[axis]))
        corners = list(itertools.product((0, 1), repeat=self.ndim))
        columns = np.column_stack(
            [
                np.ravel_multi_index(
                    tuple(index[axis][c] for axis, c in enumerate(corner)), shape
                )
                for corner in corners
            ]
        )
        weights = np.column_stack(
            [
                np.prod([weight[axis][c] for axis, c in enumerate(corner)], axis=0)
                for corner in corners
            ]
        )
        return columns, weights

    def from_level(self, level: int) -> sparse.csr_matrix:
        """(Bi)linear interpolation from a level's lattice to the composite nodes.

        The matrix has shape ``(n, nodes of the level lattice)``, the lattice in
        C order with `level_shape`. It prolongs a field known on the
        uniform grid of ``level`` (e.g. the base grid) to every node.
        """
        spans = self.hierarchy.level_scale(self._finest, level)
        cells = self.hierarchy.level_shape(level)
        lower, fraction = [], []
        for axis, span in enumerate(spans):
            position = self.lattice[:, axis]
            index = np.minimum(position // span, cells[axis] - 1)
            lower.append(index)
            fraction.append((position - index * span) / span)
        columns, weights = self._bilinear(lower, fraction, level)
        rows = np.repeat(np.arange(self.num_nodes), 2**self.ndim)
        shape = self.level_shape(level)
        matrix = sparse.csr_matrix(
            sparse.coo_matrix(
                (weights.reshape(-1), (rows, columns.reshape(-1))),
                shape=(self.num_nodes, int(np.prod(shape))),
            )
        )
        matrix.eliminate_zeros()
        return matrix

    def evaluation(self, points: np.ndarray) -> sparse.csr_matrix:
        """The composite interpolant at ``points`` ``(ndim, k)``: a ``(k, n)`` matrix.

        Each point takes the linear (1D) or bilinear (2D) interpolant of the
        leaf cell it is in.
        Apply it to node values that have their hanging nodes filled (as
        `NodalPoisson.solve` returns them). A point outside the domain
        gets an empty row: the value zero.
        """
        points = self.hierarchy.as_points(np.asarray(points))
        corners, weights = self.cell_weights(points)
        # only the corners with a weight: a point on a lattice line or node of its
        # cell has fewer (one of 2**ndim on a node)
        keep = weights != 0.0
        indptr = np.zeros(points.shape[1] + 1, dtype=np.int64)
        np.cumsum(keep.sum(axis=1), out=indptr[1:])
        integer = index_type(max(self.num_nodes, int(indptr[-1])))
        matrix = sparse.csr_matrix(
            (weights[keep], corners[keep].astype(integer), indptr.astype(integer)),
            shape=(points.shape[1], self.num_nodes),
        )
        matrix.sum_duplicates()  # a periodic axis one cell wide: a node twice
        return matrix

    def _deposit_maps(self, *, on_device: bool) -> tuple[Any, ...]:
        """The arguments of the deposit kernels that describe the mesh, on the host or device."""
        if self.cell_span.ndim > 1:
            raise NotImplementedError(
                "the deposit and gather kernels need levels refined alike along all axes, "
                f"the refinement ratio is {self.hierarchy.refinement_ratio}"
            )
        if self._maps is None:

            def as64(array: np.ndarray) -> np.ndarray:
                return np.ascontiguousarray(array, dtype=np.int64)

            self._maps = (
                self._origin,
                self._spacing,
                as64(self._cells),
                np.asarray(self._periodic, dtype=np.int64),
                as64(self._leaf_cells()),
                as64(self.cell_corners),
                as64(self.cell_lower),
                as64(self.cell_span),
                as64(self.cell_patch),
            )
        if on_device:
            return self.hierarchy._device_copies.get(("deposit", id(self)), self._maps)
        return self._maps

    def _deposit_metal(
        self, points: np.ndarray, charges: np.ndarray, patches: np.ndarray | None
    ) -> np.ndarray:
        """`deposit` of float32 ``points`` on a 2D mesh by the Metal ``deposit_nodes``."""
        from patchwork.kernels.deposit_nodes.deposit_nodes_metal import deposit_nodes

        charges = charges.reshape(-1)
        count = charges.shape[0]
        if count > points.shape[1]:
            raise ValueError(f"{points.shape[1]} points but {count} charges")
        if patches is None:
            patches = np.empty(count, dtype=np.int64)
        elif patches.shape != (count,) or patches.dtype != np.int64:
            raise ValueError(
                f"patches must be an int64 array of {count}, got "
                f"{patches.dtype} {patches.shape}"
            )
        charge = np.zeros(self.num_nodes)
        # the maps are a tuple of the kernel's mesh arguments, as for the C kernels
        kernel: Any = deposit_nodes
        kernel(
            _c_order(points),
            charges,
            *self._deposit_maps(on_device=False),
            patches,
            charge,
        )
        return charge

    def _corner_weights(
        self, leaf: np.ndarray, fraction: list[np.ndarray], inside: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """`cell_weights` of points at a ``fraction`` of the cells ``leaf``."""
        ndim = self.ndim
        weights = np.empty((fraction[0].size, 1 << ndim))
        weights[:, 0] = 1.0
        stride = 1
        for axis in range(ndim):
            part = weights[:, :stride]
            values = fraction[axis]
            weights[:, stride : 2 * stride] = part * values[:, None]
            part *= (1.0 - values)[:, None]
            stride *= 2
        weights[~inside] = 0.0  # outside the domain: no value
        return self.cell_corners[leaf], weights

    def _deposit_by_cells(
        self, points: Any, charges: Any, patches: Any, logical: bool
    ) -> np.ndarray:
        """`deposit` where the cells have a span per axis, which the kernels do not take."""
        if any(map(xp.is_gpu, (points, charges))):
            raise NotImplementedError(
                "the deposit on the device needs levels refined alike along all axes, "
                f"the refinement ratio is {self.hierarchy.refinement_ratio}"
            )
        charges = np.asarray(charges, dtype=float).reshape(-1)
        count = charges.shape[0]
        points = np.asarray(points)
        if count > points.shape[1]:
            raise ValueError(f"{points.shape[1]} points but {count} charges")
        if patches is not None and (
            patches.shape != (count,) or patches.dtype != np.int64
        ):
            raise ValueError(
                f"patches must be an int64 array of {count}, got "
                f"{patches.dtype} {patches.shape}"
            )
        leaf, fraction, inside = self.point_cells(points[:, :count], logical=logical)
        corners, weights = self._corner_weights(leaf, fraction, inside)
        if patches is not None:
            patches[:] = np.where(inside, self.cell_patch[leaf], -1)
        return np.bincount(
            corners.reshape(-1),
            weights=(weights * charges[:, None]).reshape(-1),
            minlength=self.num_nodes,
        )

    @method(
        equations={
            "bilinear": r"Q_c = \sum_k q_k\, w_c(\mathbf{x}_k), \qquad w_{00} = (1-\xi)(1-\eta),\ w_{10} = \xi(1-\eta),\ w_{01} = (1-\xi)\eta,\ w_{11} = \xi\eta",
            "transpose": r"Q = E^\top q, \qquad E_{kc} = w_c(\mathbf{x}_k) \quad (\texttt{evaluation})",
            "hanging": r"Q_F = (T^\top Q)_F \quad \text{(in } \texttt{NodalPoisson.solve(charge=)}\text{): the total is kept}",
        },
        assumptions=(
            r"$(\xi, \eta)$ the fractions of the point in its leaf cell, from its lower-left corner; linear weights in 1D",
            "points outside the domain deposit nothing",
        ),
        symbolic=_deposit_rules,
    )
    def deposit(
        self,
        points: np.ndarray,
        charges: np.ndarray,
        *,
        patches: np.ndarray | None = None,
        logical: bool = False,
    ) -> np.ndarray:
        """The charges of point particles at ``points`` ``(ndim, k)`` on the nodes: ``(n,)``.

        The points are physical; with ``logical`` they are in the hierarchy's
        logical coordinate (the uniform one of a graded axis, the map's domain
        on a mapped hierarchy), which skips the inversion of the map. On a mapped
        hierarchy the weights are the logical (bi)linear ones: a point charge is
        an invariant of the map, so no Jacobian enters (a density would carry it
        into the markers' weights).

        Each charge is spread over the corners of its leaf cell with the
        (bi)linear weights of `evaluation`, whose transpose this is: the
        work a field interpolated with `evaluation` does on the particles
        is the work their deposited charge feels, and no particle pushes
        itself through the coupling. Hanging nodes receive charge like any
        other; `NodalPoisson.solve` with ``charge=`` hands it to the
        nodes they hang from with the transposed interpolation, so the total
        charge is kept. Points outside the domain deposit nothing. A compiled
        kernel (``deposit_nodes_1d``, ``deposit_nodes``, ``deposit_nodes_3d``) makes one
        pass over the points, split over the OpenMP threads.

        ``points`` may have more columns than there are ``charges``, ``k``: only
        the first ``k`` are deposited, so a marker store with room to spare
        (C-ordered) is passed without a copy.

        ``patches``, an int64 array of ``k``, gets the patch of every point in the
        same pass: what `AMRHierarchy.locate` returns for it (-1 outside the
        domain), without a second pass over the points. In 2D the compiled kernels
        round a position otherwise than `locate`, so a point within rounding of a
        lattice line can get the patch on the other side of the line.

        CuPy ``points`` and ``charges`` are deposited on the GPU by the kernel's CUDA
        version (atomic additions; float32 ones are read as they are, not copied to
        float64), and the charge and ``patches`` are CuPy arrays:
        the maps of the mesh are copied to the device once. After
        ``cunumpy.kernels.use_metal()``, float32 NumPy ``points`` of a 2D mesh with
        uniform axes go to the Metal version as they are (float32, atomic additions in
        threadgroup memory), from ``MIN_POINTS`` points on and on meshes of at most
        ``SHARED_NODES`` nodes (others cost less on the CPU).

        Where a level is refined more along one axis than along another
        (`AMRHierarchy.isotropic`) the deposit is NumPy's, on the host.
        """
        if self.cell_span.ndim > 1:
            return self._deposit_by_cells(points, charges, patches, logical)
        if (
            self.ndim == 2
            and type(points) is np.ndarray
            and points.dtype == np.float32
            and not self.hierarchy.graded
            and xp.kernels.metal_in_use()
            and _metal_takes(np.size(charges), self.num_nodes)
        ):
            return self._deposit_metal(points, np.asarray(charges), patches)
        return deposit_points(
            self.hierarchy,
            points,
            charges,
            lambda on_device: self._deposit_maps(on_device=on_device),
            self.num_nodes,
            patches=patches,
            logical=logical,
        )

    @property
    def owned(self) -> np.ndarray:
        """The nodes this rank owns in a distributed solve: not hanging, `node_ranks` the rank.

        In node order. The rows of `NodalPoisson.solve_owned`, and what
        `fetch` and `deposit_owned` move values to and from.
        """
        from patchwork.spaces.owned import owned

        return owned(self)

    @property
    def owned_index(self) -> np.ndarray:
        """Every node's place in its owner's `owned` (-1 for a hanging node)."""
        from patchwork.spaces.owned import owned_index

        return owned_index(self)

    def fetch(self, wanted: Any) -> Fetch:
        """The `Fetch` of the nodes ``wanted`` from their owners; collective.

        ``fetch(wanted)(values)`` gives the values at ``wanted`` from every
        rank's ``values`` on its `owned` nodes, hanging nodes interpolated.
        Build it once per mesh: the ranks exchange their requests here.
        """
        from patchwork.spaces.owned import Fetch

        return Fetch(self, wanted)

    def node_sum(self, support: Any) -> RankSum:
        """The `RankSum` of this rank's values on the nodes ``support``; collective.

        ``node_sum(support)(values)`` adds every rank's values of a node (any
        node, hanging ones included) and gives each rank the sums on its
        ``support``; ``.to_owned(values)`` the sums of ``T^T values`` on this
        rank's `owned` nodes. Build it once per mesh: the ranks exchange their
        requests here.
        """
        from patchwork.spaces.owned import RankSum

        return RankSum(self, support)

    def deposit_owned(
        self, points: Any, charges: Any, *, patches: Any = None
    ) -> np.ndarray:
        """The charge of every rank's points on this rank's `owned` nodes; collective.

        Each rank deposits its own points (`deposit`; ``patches`` as there),
        the charge on hanging nodes goes to the nodes they hang from, and every
        node's charge is added on its owner (`OwnedDeposit`, built on the
        first call): what `NodalPoisson.solve_owned` takes as ``charge``. No
        vector of all nodes is reduced over the ranks.
        """
        if self._owned_deposit is None:
            from patchwork.spaces.owned import OwnedDeposit

            self._owned_deposit = OwnedDeposit(self)
        return self._owned_deposit(points, charges, patches=patches)

    def point_cells(
        self, points: np.ndarray, *, logical: bool = False
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
        """The leaf cell of each point ``(ndim, k)``, where in it, and whether it is inside.

        Returns the leaf cell (0 for a point outside the domain), the fraction
        of the cell's span from its lower corner per axis (one array per axis),
        and whether the point is in the domain. A point on the wall of a gap in
        the domain, within the rounding of its position, is in the cell at that wall.
        With ``logical`` the points are in the hierarchy's logical coordinate.
        """
        from patchwork.kernels.deposit_nodes_1d.deposit_nodes_1d_numpy import (
            cells_across_walls,
        )

        points = (
            np.asarray(points, dtype=float)
            if logical
            else self.hierarchy.as_points(np.asarray(points))
        )
        ndim = self.ndim
        if points.shape[0] != ndim:
            raise ValueError(
                f"points of a {ndim}D mesh are ({ndim}, k), got {points.shape}"
            )
        places = points if logical else self._logical(points)
        position = (places - self._origin[:, None]) / self._spacing[:, None]
        cell, local = [], []
        for axis in range(ndim):
            if self._periodic[axis]:
                # wrap the local position, then limit the cell from below too
                # (a negative subnormal stays just below 0, as in the kernels)
                wrapped = position[axis] - self._cells[axis] * np.floor(
                    position[axis] / self._cells[axis]
                )
                index = np.clip(
                    np.floor(wrapped).astype(np.int64), 0, self._cells[axis] - 1
                )
            else:
                wrapped = position[axis]
                index = np.clip(
                    np.floor(wrapped).astype(np.int64), 0, self._cells[axis] - 1
                )
            cell.append(index)
            local.append(wrapped)
        leaf_map = self._leaf_cells()
        leaf = leaf_map[tuple(cell)]
        # a point on the wall of a gap in the domain may have its cell in the gap
        cells_across_walls(
            leaf,
            cell,
            local,
            leaf_map,
            self._origin,
            self._spacing,
            self._cells,
            self._periodic,
        )
        inside = leaf >= 0
        for axis in range(ndim):
            if not self._periodic[axis]:
                # beyond a non-periodic face: no value (the clipped cell would
                # extrapolate)
                inside &= (position[axis] >= 0.0) & (
                    position[axis] <= self._cells[axis]
                )
        leaf = np.where(inside, leaf, 0)
        span = self.cell_span[leaf]
        fraction = [
            (local[axis] - self.cell_lower[leaf, axis]) / span_along(span, axis)
            for axis in range(ndim)
        ]
        return leaf, fraction, inside

    def cell_weights(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Corner nodes and (bi)linear weights, ``(k, 2**ndim)``, of the leaf cell of each point.

        The corners are in the order of `cell_corners`; a point outside
        the domain has weights zero.
        """
        return self._corner_weights(*self.point_cells(points))

    def to_level(self, level: int) -> sparse.csr_matrix:
        """The composite interpolant on a level's lattice over the whole domain.

        Shape ``(nodes of the level lattice, n)``, the lattice in C order with
        `level_shape`: the solution sampled on a uniform grid.
        """
        shape = self.level_shape(level)
        spacing = np.asarray(self.hierarchy.spacing(level))
        index = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
        points = (
            self._origin[:, None]
            + np.vstack([values.ravel() for values in index]) * spacing[:, None]
        )
        return self.evaluation(self._physical(points.T).T)

    def _nodes_outside(self, level: int) -> np.ndarray | None:
        """The nodes of a level's lattice outside the domain; None if there are none."""
        if level not in self._outside:
            hierarchy = self.hierarchy
            scale = hierarchy.level_scale(level)
            cells = np.zeros(hierarchy.level_shape(level), dtype=bool)
            for patch in hierarchy.patches_at_level(0):
                box = _refine_box(patch.box, scale)
                cells[tuple(slice(lo, hi) for lo, hi in box)] = True
            if cells.all():
                self._outside[level] = None
            else:
                # a node is in the domain if one of the cells around it is
                around = cells
                for axis in range(self.ndim):
                    width = [(0, 0)] * self.ndim
                    width[axis] = (1, 1)
                    around = np.pad(
                        around,
                        width,
                        mode="wrap" if self._periodic[axis] else "constant",
                    )
                inside = np.zeros([n - 1 for n in around.shape], dtype=bool)
                for shift in itertools.product((0, 1), repeat=self.ndim):
                    inside |= around[
                        tuple(
                            slice(None, -1) if s == 0 else slice(1, None) for s in shift
                        )
                    ]
                shape = self.level_shape(level)
                self._outside[level] = ~inside[tuple(slice(0, n) for n in shape)]
        return self._outside[level]

    def _refine(self, array: np.ndarray, axis: int, ratio: int) -> np.ndarray:
        """Linear interpolation of a lattice to ``ratio`` times as many cells on one axis."""
        periodic = self._periodic[axis]
        count = array.shape[axis]
        shape = list(array.shape)
        shape[axis] = count * ratio if periodic else (count - 1) * ratio + 1
        fine = np.empty(shape, dtype=array.dtype)
        index: list[slice | int] = [slice(None)] * array.ndim

        def along(part: slice | int) -> tuple:
            index[axis] = part
            return tuple(index)

        fine[along(slice(None, None, ratio))] = array
        lower = array[along(slice(None, -1))]
        upper = array[along(slice(1, None))]
        for step in range(1, ratio):
            # written into the strided target, without temporaries
            target = fine[along(slice(step, (count - 1) * ratio, ratio))]
            if 2 * step == ratio:
                np.add(lower, upper, out=target)
                target *= 0.5
            else:
                weight = step / ratio
                np.multiply(lower, 1.0 - weight, out=target)
                target += weight * upper
            if periodic:
                # between the last node and the first
                weight = step / ratio
                fine[along((count - 1) * ratio + step)] = (1.0 - weight) * array[
                    along(count - 1)
                ] + weight * array[along(0)]
        return fine

    def _sample_scalar(self, arrays: Sequence[np.ndarray], level: int) -> np.ndarray:
        """`sample_patches` of one value per node."""
        patches = self.hierarchy.patches
        # zero where the domain does not fill its rectangle
        current = np.zeros(self.level_shape(0), dtype=arrays[0].dtype)
        for depth in range(level + 1):
            if depth:
                for axis, ratio in enumerate(self.hierarchy.level_ratio(depth)):
                    if ratio > 1:
                        current = self._refine(current, axis, ratio)
            for patch, array in zip(patches, arrays, strict=True):
                if patch.level != depth:
                    continue
                where, source = [], []
                for axis, (lo, hi) in enumerate(patch.box):
                    # on a periodic axis the lattice has no copy of its first node
                    stop = min(hi + 1, current.shape[axis])
                    where.append(slice(lo, stop))
                    source.append(slice(0, stop - lo))
                current[tuple(where)] = array[tuple(source)]
        for patch, array in zip(patches, arrays, strict=True):
            if patch.level <= level:
                continue
            # a finer patch: its nodes that are nodes of this lattice too
            strides = self.hierarchy.level_scale(patch.level, level)
            where, source = [], []
            for axis, ((lo, hi), stride) in enumerate(
                zip(patch.box, strides, strict=True)
            ):
                first = (-lo) % stride
                start = (lo + first) // stride
                stop = min(hi // stride + 1, current.shape[axis])
                where.append(slice(start, stop))
                source.append(slice(first, first + (stop - start) * stride, stride))
            current[tuple(where)] = array[tuple(source)]
        outside = self._nodes_outside(level)
        if outside is not None:
            current[outside] = 0
        return current

    def sample_patches(
        self,
        arrays: Sequence[np.ndarray],
        level: int | None = None,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Patch-wise node fields on a level's lattice over the whole domain.

        For fields that are computed patch by patch and are not one composite
        function, such as a gradient. ``arrays`` holds one array per patch, in
        the order of ``hierarchy.patches``, each of the patch's ``node_shape``
        (further axes, e.g. vector components, are carried along). Every node
        of the lattice of ``level`` (the finest by default) takes its value from
        the finest patch whose nodes surround it, a patch's own boundary nodes
        included: by bilinear interpolation between the nodes of a coarser
        patch, and directly from the coinciding node of a finer one. Nodes
        outside a domain that does not fill its rectangle are zero.

        Returns an array of `level_shape` plus the further axes, ``out``
        if given.
        """
        level = self._finest if level is None else level
        ndim = self.ndim
        patches = self.hierarchy.patches
        if len(arrays) != len(patches):
            raise ValueError(f"expected {len(patches)} patch arrays, got {len(arrays)}")
        arrays = [np.asarray(array) for array in arrays]
        for patch, array in zip(patches, arrays, strict=True):
            if array.shape[:ndim] != patch.node_shape:
                raise ValueError(
                    f"a level-{patch.level} patch needs an array of "
                    f"{patch.node_shape} nodes, got {array.shape[:ndim]}"
                )
        extra = arrays[0].shape[ndim:]
        if out is None:
            out = np.empty((*self.level_shape(level), *extra), dtype=arrays[0].dtype)
        if not extra:
            out[...] = self._sample_scalar(arrays, level)
            return out
        # one component at a time: loops over a short last axis are slow
        components = out.reshape(*out.shape[:ndim], -1)
        for number in range(components.shape[-1]):
            components[..., number] = self._sample_scalar(
                [
                    array.reshape(*array.shape[:ndim], -1)[..., number]
                    for array in arrays
                ],
                level,
            )
        return out
