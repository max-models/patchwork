r"""The lowest-order face space of a 2D or 3D hierarchy: Raviart–Thomas faces.

`CompositeFaces` holds the faces of the leaf cells of
`CompositeNodes` (the sides of a cell: edges in 2D, faces in 3D). A field
``f`` on them is the flux of a vector field through every face, and inside a
leaf cell the field is the lowest-order Raviart–Thomas interpolant: the
component normal to an axis varies linearly along that axis between the cell's
two faces normal to it, and is constant across each face. Then

- the divergence `CompositeFaces.divergence` is the incidence of faces and
  leaf cells (the net outward flux of every cell), exact for any field;
- the curl `CompositeFaces.curl` (3D) maps edge values (line integrals) to
  face values (fluxes): the circulation around every face, Stokes' theorem on
  the lattice, so ``C G = 0`` and ``D C = 0`` hold exactly;
- a coarse face on a patch face is ``r**(ndim-1)`` fine faces, which hang: the
  flux of a field of constant normal component through a piece is its share of
  the coarse flux (`CompositeFaces.reduction`), and the constraints commute with
  the curl (``C T1 = T2 C T1``);
- the face mass matrix (`CompositeFaces.mass`) is ``f^T M2 f``, the integral of
  ``|B|^2``, lumped or consistent from the blocks of `patchwork.spaces.mass`.

In 2D a face is a cell edge and its value a flux through it: the edge space
rotated by a quarter turn. The 2D curl of an edge field is a value per leaf
cell (`CompositeFaces.curl` needs 3D; see `cell_curl`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sparse
import scope_profiler as sp
from methodcard import method

from patchwork._profiling import PROFILE_TAGS
from patchwork.spaces.edges import _weighted
from patchwork.spaces.leaves import cells_by_level, span_along
from patchwork.spaces.mass import (
    corner_bits,
    edge_corners,
    face_mass_blocks,
    metric_radius,
    scatter_blocks,
)
from patchwork.spaces.transfer import StaggeredTransfer

if TYPE_CHECKING:
    from patchwork.spaces.edges import CompositeEdges
    from patchwork.spaces.owned import Fetch, RankSum


def _block_span(block: Any) -> np.ndarray:
    """The cell sizes of a patch block of the edges per axis, in finest-lattice units."""
    cells = np.array(block.edge_map.shape[:-1]) - 1
    return np.rint((block.upper - block.lower) / cells).astype(np.int64)


def _cyclic(axis: int) -> tuple[int, int]:
    """The two tangential axes of a face normal to ``axis``, in right-handed order."""
    return (axis + 1) % 3, (axis + 2) % 3


@method(
    equations={
        "divergence": r"(D f)_K = \sum_{a} \big(f_{K, a, \mathrm{upper}} - f_{K, a, \mathrm{lower}}\big)",
        "curl": r"(C e)_F = e_{b}(\text{at lower } c) + e_{c}(\text{at upper } b) - e_{b}(\text{at upper } c) - e_{c}(\text{at lower } b), \quad (a, b, c) \text{ cyclic}",
        "hanging_faces": r"(T_2 f)_g = \Big(\frac{s_g}{s_F}\Big)^{d-1} f_F \quad \text{for a fine face } g \text{ of span } s_g \text{ in a coarse face } F",
        "exact": r"C\,G = 0, \qquad D\,C = 0, \qquad C\,T_1 = T_2\,C\,T_1",
        "whitney": r"B_a = \frac{(1 - \xi_a)\, f_\mathrm{lower} + \xi_a\, f_\mathrm{upper}}{\prod_{i \ne a} h_i}",
    },
    assumptions=(
        "2D and 3D Cartesian; faces addressed on the finest lattice like the edges",
        "a coarse face and the fine faces that tile it are different faces; the fine ones hang",
        "cells are the leaf cells of `CompositeNodes`, in the order of its `cell_corners`",
    ),
    references=(
        "[Raviart and Thomas, Lecture Notes in Math. 606, 292 (1977)](https://doi.org/10.1007/BFb0064470)",
        "[Bossavit, IEE Proc. A 135, 493 (1988)](https://doi.org/10.1049/ip-a-1.1988.0077)",
    ),
    components=("patchwork.spaces.edges.CompositeEdges",),
)
class CompositeFaces:
    """The faces of the leaf cells of a 2D or 3D hierarchy, and the operators on them.

    A face is its normal axis, the lattice point of its lower corner and its
    span. A coarse face and the fine faces that tile it are different faces;
    the fine ones hang.

    Attributes:
        edges: The `CompositeEdges` of the hierarchy.
        nodes: Their `CompositeNodes`.
        num_faces: Number of faces.
        normal: The axis normal to every face, ``(n2,)``.
        lattice: Finest-lattice coordinates of the lower corner of every face,
            ``(n2, ndim)``.
        span: Side length of every face on the finest lattice, ``(n2,)``; per axis,
            ``(n2, ndim)`` and 0 along the normal, where a level is refined more
            along one axis than along another (`AMRHierarchy.isotropic`).
        area: Physical measure of every face (a length in 2D).
        cell_faces: The faces of every leaf cell, ``(m, 2 ndim)``: for each axis
            the lower face, then the upper one.
        hanging: Whether a face hangs (lies in a coarser face).
        reduction: The constraint ``T2``: ``T2 @ f`` fills the hanging faces of
            ``f`` from the others (which it leaves unchanged).
        divergence: The discrete divergence ``D``, ``(m, n2)``: the net outward
            flux of every leaf cell.
    """

    # Construction -------------------------------------------------------------#
    def _keys(self, normal, lower, span) -> np.ndarray:
        """One integer per face: normal, lower corner (as a node key) and span."""
        ndim = self.nodes.ndim
        node_key = self.nodes._key(*(lower[..., axis] for axis in range(ndim)))
        if self._sizes is not None:
            # the sides of the faces of a normal shrink together from level to level:
            # their product tells the sizes apart
            sides = np.where(np.arange(ndim) == np.asarray(normal)[..., None], 1, span)
            span = np.searchsorted(self._sizes, np.prod(sides, axis=-1))
        return (node_key * ndim + normal) * self._max_span + span

    def _find(self, normal, lower, span) -> np.ndarray:
        """Face numbers of faces, -1 where there is none."""
        keys = self._keys(normal, lower, span)
        position = np.minimum(np.searchsorted(self._sorted, keys), self.num_faces - 1)
        return np.where(self._sorted[position] == keys, position, -1)

    def _find_hanging_faces(self) -> None:
        """Find the faces inside coarser cells' faces and their constraints."""
        nodes = self.nodes
        ndim = nodes.ndim
        slaves, masters, weights, levels = [], [], [], []
        for level, coarse, cells in cells_by_level(nodes):
            for finer in range(level + 1, nodes._finest + 1):
                fine = nodes.hierarchy.level_scale(nodes._finest, finer)
                for axis in range(ndim):
                    shares = [fine[b] / coarse[b] for b in range(ndim) if b != axis]
                    if min(shares) == 1.0:
                        continue  # not refined within the face: it is the same face
                    share = (
                        shares[0] ** (ndim - 1)
                        if len(set(shares)) == 1
                        else math.prod(shares)
                    )
                    for side in (0, 1):
                        master = self.cell_faces[cells, 2 * axis + side]
                        grids = [
                            np.array([side * coarse[b]])
                            if b == axis
                            else np.arange(coarse[b] // fine[b]) * fine[b]
                            for b in range(ndim)
                        ]
                        offsets = np.stack(
                            np.meshgrid(*grids, indexing="ij"), axis=-1
                        ).reshape(-1, ndim)
                        lower = (
                            nodes.cell_lower[cells][None, :, :] + offsets[:, None, :]
                        )
                        face = self._find(
                            axis, lower, fine if self._sizes is not None else fine[0]
                        )
                        found = face >= 0
                        if not found.any():
                            continue
                        slaves.append(face[found])
                        masters.append(
                            np.broadcast_to(master[None, :], face.shape)[found]
                        )
                        weights.append(np.full(int(found.sum()), share))
                        levels.append(np.full(int(found.sum()), level))
        self.hanging = np.zeros(self.num_faces, dtype=bool)
        identity = sparse.csr_matrix(sparse.identity(self.num_faces))
        if not slaves or not sum(part.size for part in slaves):
            self.reduction = identity
            return
        slave = np.concatenate(slaves)
        master = np.concatenate(masters)
        weight = np.concatenate(weights)
        # one constraint per face, from the coarsest face it lies in
        order = np.lexsort((np.concatenate(levels), slave))
        slave, master, weight = slave[order], master[order], weight[order]
        first = np.concatenate(([True], slave[1:] != slave[:-1]))
        slave, master, weight = slave[first], master[first], weight[first]
        self.hanging[slave] = True
        free = np.nonzero(~self.hanging)[0]
        reduction = sparse.csr_matrix(
            sparse.coo_matrix(
                (
                    np.concatenate((np.ones(free.size), weight)),
                    (np.concatenate((free, slave)), np.concatenate((free, master))),
                ),
                shape=(self.num_faces, self.num_faces),
            )
        )
        # a coarse face may itself lie in a still coarser one
        for _ in range(nodes._finest + 1):
            if not reduction[:, slave].nnz:
                break
            reduction = sparse.csr_matrix(reduction @ reduction)
            reduction.eliminate_zeros()
        else:
            raise RuntimeError("the hanging-face constraints do not close")
        self.reduction = reduction

    @sp.profile("patchwork.composite_faces", tags=PROFILE_TAGS)
    def __init__(self, edges: CompositeEdges) -> None:
        """Number the faces of the leaf cells next to ``edges`` and find the hanging ones."""
        nodes = edges.nodes
        self.edges = edges
        self.nodes = nodes
        self._as_edges: np.ndarray | None = None
        self._maps: list[np.ndarray] | None = None
        ndim = nodes.ndim
        self._sizes: np.ndarray | None = None
        self._max_span = int(nodes.cell_span.max()) + 1
        if nodes.cell_span.ndim > 1:
            scales = [
                nodes.hierarchy.level_scale(nodes._finest, level)
                for level in range(nodes._finest + 1)
            ]
            self._sizes = np.unique(
                [math.prod(s) // side for s in scales for side in s]
            )
            self._max_span = self._sizes.size
        normals, lowers, spans = [], [], []
        for axis in range(ndim):
            for side in (0, 1):
                normals.append(np.full(nodes.cell_patch.size, axis))
                lower = nodes.cell_lower.copy()
                lower[:, axis] += side * span_along(nodes.cell_span, axis)
                lowers.append(lower)
                span = nodes.cell_span
                if span.ndim > 1:
                    span = np.where(np.arange(ndim) == axis, 0, span)
                spans.append(span)
        normal = np.stack(normals, axis=1)  # (m, 2 ndim)
        lower = np.stack(lowers, axis=1)  # (m, 2 ndim, ndim)
        span = np.stack(spans, axis=1)
        keys = self._keys(normal, lower, span)
        self._sorted, first, inverse = np.unique(
            keys.reshape(-1), return_index=True, return_inverse=True
        )
        self.num_faces = int(self._sorted.size)
        self.cell_faces = inverse.reshape(keys.shape)
        self.normal = normal.reshape(-1)[first]
        self.lattice = lower.reshape(-1, ndim)[first]
        for axis in range(ndim):
            if nodes._periodic[axis]:  # the seam's faces at the lower end
                self.lattice[:, axis] %= nodes._cells[axis]
        self.span = span.reshape(-1, *nodes.cell_span.shape[1:])[first]
        # physical areas: the mapped face integral, or the product of its sides
        if nodes.mapped:
            from patchwork.spaces.mapped import face_areas

            self.area = face_areas(nodes, self.lattice, self.normal, self.span)
        else:
            sides = np.column_stack(
                [
                    nodes.lattice_lengths(
                        self.lattice[:, axis],
                        axis,
                        np.where(self.normal == axis, 0, span_along(self.span, axis)),
                    )
                    for axis in range(ndim)
                ]
            )
            self.area = np.prod(
                np.where(np.arange(ndim)[None, :] == self.normal[:, None], 1.0, sides),
                axis=1,
            )
        cells = nodes.cell_patch.size
        rows = np.repeat(np.arange(cells), 2 * ndim)
        signs = np.tile([-1.0, 1.0] * ndim, cells)
        self.divergence = sparse.csr_matrix(
            sparse.coo_matrix(
                (signs, (rows, self.cell_faces.reshape(-1))),
                shape=(cells, self.num_faces),
            )
        )
        # a periodic axis one cell wide: the cell's two faces are one face
        self.divergence.eliminate_zeros()
        self._find_hanging_faces()

    # Operators -------------------------------------------------------------------#
    @property
    def curl(self) -> sparse.csr_matrix:
        """The discrete curl ``C``, ``(n2, n1)``: the circulation of an edge field around every face (3D).

        Each face takes its leaf cell's four edges around it, counterclockwise
        seen from the side its normal points to. ``C @ G = 0`` for the gradient
        ``G`` of the edges.
        """
        nodes = self.nodes
        if nodes.ndim != 3:
            raise ValueError(
                "the curl of a 2D edge field is a value per leaf cell: use cell_curl"
            )
        bits = corner_bits(3)
        cells = nodes.cell_patch.size
        rows, columns, entries = [], [], []
        for axis in range(3):
            b, c = _cyclic(axis)
            for side in (0, 1):
                face = self.cell_faces[:, 2 * axis + side]
                # (edge axis, its position bit on the other tangential axis, sign)
                for along, across, at, sign in (
                    (b, c, 0, 1.0),
                    (c, b, 1, 1.0),
                    (b, c, 1, -1.0),
                    (c, b, 0, -1.0),
                ):
                    starts = [start for start, _ in edge_corners(3, along)]
                    j = next(
                        k
                        for k, start in enumerate(starts)
                        if bits[start, axis] == side and bits[start, across] == at
                    )
                    column = self.edges.cell_edges[:, 4 * along + j]
                    rows.append(face)
                    columns.append(column)
                    entries.append(np.full(cells, sign))
        matrix = sparse.coo_matrix(
            (
                np.concatenate(entries),
                (np.concatenate(rows), np.concatenate(columns)),
            ),
            shape=(self.num_faces, self.edges.num_edges),
        )
        # every face appears in the cells on both sides of it: keep one copy
        matrix = sparse.csr_matrix(matrix)
        matrix.data = np.sign(matrix.data)
        matrix.eliminate_zeros()
        return matrix

    def cell_curl(self) -> sparse.csr_matrix:
        """The 2D curl ``(m, n1)``: the circulation of an edge field around every leaf cell.

        Counterclockwise: the lower x-edge, the right y-edge, minus the upper
        x-edge and the left y-edge. ``cell_curl() @ G = 0``.
        """
        nodes = self.nodes
        if nodes.ndim != 2:
            raise ValueError("cell_curl is the curl of a 2D edge field; in 3D use curl")
        cells = nodes.cell_patch.size
        cell_edges = self.edges.cell_edges  # lower x, upper x, left y, right y
        rows = np.repeat(np.arange(cells), 4)
        columns = cell_edges[:, [0, 3, 1, 2]].reshape(-1)
        signs = np.tile([1.0, 1.0, -1.0, -1.0], cells)
        matrix = sparse.csr_matrix(
            sparse.coo_matrix(
                (signs, (rows, columns)), shape=(cells, self.edges.num_edges)
            )
        )
        matrix.eliminate_zeros()
        return matrix

    @method(
        equations={
            "energy": r"f^\top M_2 f = \int |\mathbf{B}|^2\, dV",
            "lumped": r"M_{gg} = \sum_{K \ni g} \frac{h_\perp}{2\, |g|}",
        },
        assumptions=(
            "lumped: the vertex quadrature along the normal, diagonal",
            "consistent: the exact integral of the linear normal profiles",
            r"for a field on hanging faces use $T_2^\top M_2 T_2$",
        ),
        components=("patchwork.spaces.mass.face_mass_blocks",),
    )
    def mass(
        self,
        lumped: bool = True,
        weight: np.ndarray | float | None = None,
        metric: str = "cartesian",
    ) -> sparse.csr_matrix:
        """The face mass matrix ``M2``: ``f^T M2 f`` is the integral of ``|B|^2``.

        Summed over the leaf cells, each with the face interpolant of its own
        faces. For a field on hanging faces, use ``T2^T M2 T2``. ``weight`` is
        a coefficient per leaf cell (a number or an array), e.g. a reluctivity.
        ``metric="cylindrical"`` integrates over the rings of an r–z hierarchy
        (``2 pi r dr dz``, the radius the first axis).
        """
        radius = metric_radius(self.nodes, metric)
        size = self.nodes.cell_size
        shape = (self.num_faces, self.num_faces)
        if self.nodes.mapped:
            from patchwork.spaces.mapped import face_mass_blocks as mapped_blocks
            from patchwork.spaces.mass import cylindrical

            cylindrical(self.nodes.hierarchy, metric)
            mapping = self.nodes.hierarchy.map
            assert mapping is not None
            blocks = mapped_blocks(
                mapping,
                self.nodes.logical_lower,
                self.nodes.logical_span,
                lumped,
            )
            if weight is not None:
                weight = np.broadcast_to(np.asarray(weight), blocks.shape[:1])
                blocks = blocks * weight[:, None, None]
            columns = np.concatenate(
                [
                    self.cell_faces[:, [2 * axis, 2 * axis + 1]]
                    for axis in range(self.nodes.ndim)
                ],
                axis=1,
            )
            return scatter_blocks(blocks, columns, columns, shape)
        mass = sparse.csr_matrix(shape)
        for axis in range(self.nodes.ndim):
            faces = self.cell_faces[:, [2 * axis, 2 * axis + 1]]
            mass = mass + scatter_blocks(
                _weighted(face_mass_blocks(size, axis, lumped, radius), weight),
                faces,
                faces,
                shape,
            )
        return sparse.csr_matrix(mass)

    def evaluation(self, points: np.ndarray) -> tuple[sparse.csr_matrix, ...]:
        """The field of a face field at ``points`` ``(ndim, k)``: one ``(k, n2)`` matrix per axis.

        A mapped hierarchy refuses it until the gather carries the map's Jacobian.

        Each point takes the face interpolant of the leaf cell it is in. Apply
        them to face values with their hanging faces filled (``T2 @ f``). A
        point outside the domain gets empty rows.
        """
        from patchwork.spaces.mass import require_unmapped

        require_unmapped(self, "the face gather")
        nodes = self.nodes
        leaf, fraction, inside = nodes.point_cells(points)
        size = nodes.cell_size[leaf]
        count = leaf.size
        rows = np.repeat(np.arange(count), 2)
        matrices = []
        for axis in range(nodes.ndim):
            area = np.prod(np.delete(size, axis, axis=1), axis=1)
            across = fraction[axis]
            weight = np.column_stack((1.0 - across, across)) / area[:, None]
            weight[~inside] = 0.0
            columns = self.cell_faces[leaf][:, [2 * axis, 2 * axis + 1]]
            matrix = sparse.csr_matrix(
                sparse.coo_matrix(
                    (weight.reshape(-1), (rows, columns.reshape(-1))),
                    shape=(count, self.num_faces),
                )
            )
            matrix.eliminate_zeros()
            matrices.append(matrix)
        return tuple(matrices)

    # Markers -------------------------------------------------------------------#
    def deposit(self, points: np.ndarray, vectors: np.ndarray) -> np.ndarray:
        """Vectors ``(ndim, k)`` at ``points`` ``(ndim, k)`` on the faces: ``(n2,)``.

        A mapped hierarchy refuses it until the deposit carries the map's Jacobian.

        The transpose of `evaluation`: ``deposit(points, v) @ f`` is the sum of
        ``v . B(points)`` for the field ``B`` of ``f``; with the magnetic moments
        of markers, their energy ``-sum m . B`` up to the sign. Hanging faces
        receive their share like any other; ``T2^T`` hands it to the faces they
        lie in.
        """
        vectors = np.asarray(vectors, dtype=float)
        points = np.asarray(points, dtype=float)
        if vectors.shape != points.shape:
            raise ValueError(
                f"expected vectors of the shape of the points {points.shape}, "
                f"got {vectors.shape}"
            )
        from patchwork.spaces.mass import require_unmapped

        require_unmapped(self, "the face deposit")
        return sum(
            (
                matrix.T @ vectors[axis]
                for axis, matrix in enumerate(self.evaluation(points))
            ),
            np.zeros(self.num_faces),
        )

    def _rotated_edges(self) -> np.ndarray:
        """In 2D, the edge with the geometry of every face (a face normal to x is a y-edge)."""
        if self._as_edges is None:
            along = 1 - self.normal
            span = self.span
            if span.ndim > 1:
                span = span[np.arange(span.shape[0]), along]
            edge = self.edges._find(along, self.lattice, span)
            if (edge < 0).any():
                raise RuntimeError("a 2D face is not an edge of the composite mesh")
            self._as_edges = edge
        return self._as_edges

    def _face_maps(self) -> list[np.ndarray]:
        """In 3D, the composite face of every face of every patch block of the edges.

        One array per block, ``node_shape + (3,)``: the face normal to an axis
        whose lower corner is the node; -1 where there is none.
        """
        if self._maps is None:
            edges, nodes = self.edges, self.nodes
            blocks, cell_block = edges._patch_blocks()
            maps = []
            for number, block in enumerate(blocks):
                face_map = np.full(block.edge_map.shape, -1, dtype=np.int64)
                cells = np.flatnonzero(cell_block == number)
                span = _block_span(block)
                local = (nodes.cell_lower[cells] - block.lower.astype(np.int64)) // span
                for axis in range(3):
                    for side in (0, 1):
                        index = local.copy()
                        index[:, axis] += side
                        face_map[(*index.T, axis)] = self.cell_faces[
                            cells, 2 * axis + side
                        ]
                maps.append(face_map)
            self._maps = maps
        return self._maps

    @method(
        equations={
            "gather": r"B_a(\mathbf{x}) = \frac{\sum_{\mathbf{k}} w_{a,\mathbf{k}}(\mathbf{x})\, f_{a,\mathbf{k}}}{\prod_{b \ne a} h_b}, \qquad w_{a,\mathbf{k}} = B_1(r_a - k_a) \prod_{b \ne a} B_0\big(r_b - k_b - \tfrac12\big)",
            "rotation": r"\text{2D: } (B_x, B_y) = (E_y, E_x) \text{ of the edge field with the face values on the edges of the same geometry}",
        },
        assumptions=(
            "the lowest-order Raviart–Thomas interpolant of each point's leaf cell, as `evaluation`",
            "3D: patchwork's linear face weighting on the block of each point's patch; 2D: the compiled edge gather (`CompositeEdges.gather`) on the rotated field",
            "apply to face values with their hanging faces filled (``T2 f``); a point outside the domain gets zero",
        ),
    )
    def gather(self, points: np.ndarray, values: np.ndarray) -> np.ndarray:
        """The field of the face values ``values`` at ``points`` ``(ndim, k)``: ``(ndim, k)``.

        `evaluation` applied to ``values``, compiled: in 2D the edge gather of
        the field rotated by a quarter turn (a face is an edge, its flux the
        line integral of the rotated field), in 3D patchwork's face weighting
        on the block of each point's patch. Apply it to values with their
        hanging faces filled (``T2 @ f``). A mapped hierarchy refuses it until
        the gather carries the map's Jacobian.
        """
        from patchwork.spaces.mass import require_unmapped

        require_unmapped(self, "the face gather")
        points = np.asarray(points, dtype=float)
        values = np.asarray(values, dtype=float)
        if values.shape != (self.num_faces,):
            raise ValueError(
                f"expected the values of the {self.num_faces} faces, got {values.shape}"
            )
        edges, nodes = self.edges, self.nodes
        if nodes.ndim == 2:
            rotated = np.zeros(edges.num_edges)
            rotated[self._rotated_edges()] = values
            field = edges.gather(points, rotated)
            return field[::-1].copy()
        from patchwork.fields.splines import SPLINES

        faces = SPLINES[1].faces
        if faces is None:  # pragma: no cover - patchwork's degree 1 has faces
            raise RuntimeError("patchwork's linear splines have no face weighting")
        blocks, cell_block = edges._patch_blocks()
        maps = self._face_maps()
        leaf, lattice, sizes, inside = edges._places(points)
        field = np.zeros_like(points)
        owner = np.where(inside, cell_block[leaf], -1)
        for number in np.unique(owner[owner >= 0]):
            block, face_map = blocks[number], maps[number]
            mine = np.flatnonzero(owner == number)
            known = face_map >= 0
            block_values = np.zeros(face_map.shape)
            block_values[known] = values[face_map[known]]
            result = np.zeros((3, mine.size))
            faces.gather_block(
                np.ascontiguousarray(lattice[:, mine]), block_values, result, block.grid
            )
            span = _block_span(block)
            for axis in range(3):
                b, c = _cyclic(axis)
                area = span[b] * span[c] * sizes[b, mine] * sizes[c, mine]
                field[axis, mine] = result[axis] / area
        return field

    # Ranks -------------------------------------------------------------------------#
    @property
    def face_ranks(self) -> np.ndarray:
        """The rank that owns every face in a distributed solve.

        The lowest of the ranks (`CompositeNodes.cell_ranks`) of the leaf cells
        it belongs to, as `CompositeNodes.node_ranks` for the nodes.
        """
        ranks = self.__dict__.get("_ranks")
        if ranks is None:
            from patchwork.spaces.owned import entity_ranks

            ranks = entity_ranks(self.nodes, self.cell_faces, self.num_faces)
            self._ranks = ranks
        return ranks

    @property
    def owned(self) -> np.ndarray:
        """The faces this rank owns: not hanging, `face_ranks` the rank; in face order."""
        from patchwork.spaces.owned import owned

        return owned(self)

    @property
    def owned_index(self) -> np.ndarray:
        """Every face's place in its owner's `owned` (-1 for a hanging face)."""
        from patchwork.spaces.owned import owned_index

        return owned_index(self)

    def fetch(self, wanted: Any) -> Fetch:
        """The `Fetch` of the faces ``wanted`` from their owners; collective.

        ``fetch(wanted)(values)`` gives the values at ``wanted`` from every
        rank's ``values`` on its `owned` faces, hanging ones combined from
        those they hang from (``T``). Build it once per mesh: the ranks
        exchange their requests here.
        """
        from patchwork.spaces.owned import Fetch

        return Fetch(self, wanted)

    def face_sum(self, support: Any) -> RankSum:
        """The `RankSum` of this rank's values on the faces ``support``; collective.

        ``face_sum(support)(values)`` adds every rank's values of a face
        (hanging ones included) and gives each rank the sums on its ``support``;
        ``.to_owned(values)`` the sums of ``T^T values`` on this rank's `owned`
        faces: a current or flux deposited by every rank on its own cells,
        gathered on the rows of a distributed solve. Build it once per mesh.
        """
        from patchwork.spaces.owned import RankSum

        return RankSum(self, support)

    # Patch fields ----------------------------------------------------------------#
    def _transfer(self) -> StaggeredTransfer:
        """The `StaggeredTransfer` of this space, built at the first use."""
        transfer = self.__dict__.get("_staggered")
        if transfer is None:
            transfer = StaggeredTransfer(
                self.nodes.hierarchy,
                "face",
                self.num_faces,
                self._find,
                self.area,
                self.reduction,
            )
            self._staggered = transfer
        return transfer

    def to_patches(self, values: Any, names: Sequence[str]) -> None:
        """Write the face values ``values`` into the patch fields ``names``, one per axis.

        A patch field of centering ``x-face`` (``y-face``, ...) holds the mean
        normal component on every face of its level: the composite
        value divided by its area, or, where finer faces tile the patch's, the
        sum of theirs (hanging ones filled, ``T``) over their total area. Writes
        this rank's blocks of the patches.
        """
        self._transfer().to_patches(values, names)

    def from_patches(self, names: Sequence[str]) -> np.ndarray:
        """The face values from the patch fields ``names``, one per axis.

        Every face reads the mean of a patch of its level times its area,
        the last such patch in the order of the hierarchy's patches. Collective:
        every patch array is gathered (on one rank, read in place).
        """
        return self._transfer().from_patches(names)
