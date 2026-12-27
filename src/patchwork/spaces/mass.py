r"""The mass matrices of the spaces, cell by cell: lumped or consistent.

On a tensor-product cell every lowest-order basis function is a product of 1D
profiles: linear (the hats ``1 - xi`` and ``xi``) along the axes on which it
lives at both ends, constant along an edge's own axis. Its mass block is then a
product of 1D blocks, one per axis,

$$
m_\mathrm{consistent} = \begin{pmatrix} 1/3 & 1/6 \\ 1/6 & 1/3 \end{pmatrix},
\qquad
m_\mathrm{lumped} = \begin{pmatrix} 1/2 & 0 \\ 0 & 1/2 \end{pmatrix},
$$

the exact integral of the products of the two hats, or the vertex (trapezoidal)
quadrature of it. The lumped blocks are diagonal: on the nodes they give the
control volumes, on the edges the conductances of the five-point (seven-point in
3D) stencil, so ``G^T M1 G`` with lumped ``M1`` is the finite-difference
Laplacian and with consistent ``M1`` the Q1 finite-element stiffness. The
spaces and the solvers take their blocks from here, so a finite-difference and a
finite-element version of an operator differ only in ``lumped``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from methodcard import method

#: The 1D mass blocks of two linear hats on a unit interval.
_CONSISTENT = np.array([[1.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 3.0]])
_LUMPED = np.array([[0.5, 0.0], [0.0, 0.5]])


def _hats(lumped: bool, bits_a: np.ndarray, bits_b: np.ndarray) -> np.ndarray:
    """The 1D block's entries between the ends ``bits_a`` and ``bits_b`` (0 or 1)."""
    return (_LUMPED if lumped else _CONSISTENT)[bits_a, bits_b]


def _ring_hats(lumped: bool, radius: np.ndarray, size: np.ndarray) -> np.ndarray:
    """The 1D blocks of two hats on ``[r0, r0 + h]`` with the weight ``2 pi r``, ``(m, 2, 2)``.

    Per unit length, as `_hats` is: ``int_0^1 phi_i phi_j 2 pi (r0 + h xi) dxi``,
    or its vertex quadrature (lumped).
    """
    r0, h = np.asarray(radius, dtype=float), np.asarray(size, dtype=float)
    blocks = np.zeros((r0.size, 2, 2))
    if lumped:
        blocks[:, 0, 0] = r0 / 2
        blocks[:, 1, 1] = (r0 + h) / 2
    else:
        blocks[:, 0, 0] = r0 / 3 + h / 12
        blocks[:, 0, 1] = blocks[:, 1, 0] = r0 / 6 + h / 12
        blocks[:, 1, 1] = r0 / 3 + h / 4
    return 2 * np.pi * blocks


def _ring_hat(lumped: bool, radius: np.ndarray, size: np.ndarray) -> np.ndarray:
    """One hat against a constant with the weight ``2 pi r``, per unit length, ``(m, 2)``.

    ``int_0^1 phi_i 2 pi (r0 + h xi) dxi`` for the lower and the upper hat, or
    its vertex quadrature (lumped).
    """
    r0, h = np.asarray(radius, dtype=float), np.asarray(size, dtype=float)
    if lumped:
        moments = np.stack((r0 / 2, (r0 + h) / 2), axis=1)
    else:
        moments = np.stack((r0 / 2 + h / 6, r0 / 2 + h / 3), axis=1)
    return 2 * np.pi * moments


def _ring(radius: np.ndarray, size: np.ndarray) -> np.ndarray:
    """A constant against a constant with the weight ``2 pi r``, per unit length: ``2 pi r_mid``."""
    return 2 * np.pi * (np.asarray(radius, dtype=float) + np.asarray(size) / 2)


def _factor(
    lumped: bool,
    bits_a: np.ndarray,
    bits_b: np.ndarray,
    axis: int,
    radius: np.ndarray | None,
    size: np.ndarray,
) -> np.ndarray:
    """The 1D factor of two hats along ``axis``: per cell ``(m, ...)`` on the radius axis."""
    if radius is None or axis != 0:
        return _hats(lumped, bits_a, bits_b)[None]
    return _ring_hats(lumped, radius, size[:, 0])[:, bits_a, bits_b]


#: The metrics of the mass matrices: the plane, or the rings of an r–z hierarchy.
METRICS = ("cartesian", "cylindrical")


def cylindrical(hierarchy: Any, metric: str) -> bool:
    """Whether ``metric`` is the rings', checked against the hierarchy.

    The cylindrical metric needs an r–z hierarchy (``geometry="cylindrical"``,
    the radius the first axis).
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
    if metric == "cartesian":
        return False
    if not hierarchy.cylindrical:
        raise ValueError(
            "metric='cylindrical' needs an r-z hierarchy "
            "(AMRHierarchy(geometry='cylindrical'))"
        )
    return True


def metric_radius(nodes: Any, metric: str) -> np.ndarray | None:
    """The lowest radius of every leaf cell of ``nodes`` for the cylindrical metric, else ``None``."""
    if not cylindrical(nodes.hierarchy, metric):
        return None
    return nodes.cell_centers[:, 0] - nodes.cell_size[:, 0] / 2


def require_unmapped(space: Any, what: str) -> None:
    """Refuse a marker operation that does not carry the map's Jacobian yet.

    The degrees of freedom and the mass matrices of a mapped hierarchy are
    physical; the gather and the deposit of markers need the Jacobian at the
    point (and its gradient for a charge-conserving deposit), which is the
    mapped marker cycle and is not built yet. ``space`` is a `CompositeNodes`,
    `CompositeEdges`, `CompositeFaces` or `CompositeCells`.
    """
    nodes = space if hasattr(space, "hierarchy") else space.nodes
    if getattr(nodes, "mapped", False):
        raise NotImplementedError(
            f"{what} on a mapped hierarchy is not built yet: the map's Jacobian "
            "has to enter the marker weights"
        )


def corner_bits(ndim: int) -> np.ndarray:
    """The corners of a cell as bits, ``(2**ndim, ndim)``, the first axis fastest."""
    return np.array(
        [[(k >> axis) & 1 for axis in range(ndim)] for k in range(2**ndim)],
        dtype=np.int64,
    )


def edge_corners(ndim: int, axis: int) -> list[tuple[int, int]]:
    """The edges of a cell along ``axis``, as their (start, end) corners."""
    return [(k, k | (1 << axis)) for k in range(2**ndim) if not (k >> axis) & 1]


@method(
    equations={
        "nodes": r"M_{0,K} = |K| \bigotimes_{i=1}^{d} m",
        "lumped_nodes": r"M_{0,K} = \frac{|K|}{2^d}\,I",
    },
    assumptions=("a tensor-product (box) cell; Cartesian measure",),
)
def node_mass_blocks(
    size: np.ndarray, lumped: bool, radius: np.ndarray | None = None
) -> np.ndarray:
    """The node mass block of every cell, ``(m, 2**d, 2**d)``, in corner order.

    ``size`` holds the cells' edge lengths, ``(m, d)``. ``u^T M u`` over a cell
    is the integral of the square of the (bi-, tri-)linear interpolant of its
    corner values ``u``; lumped, ``|K| / 2**d`` on the diagonal. ``radius``
    (the cells' lowest r, ``(m,)``) weights the measure by ``2 pi r``, the
    first axis the radius: the rings of an r–z mesh.
    """
    size = np.asarray(size, dtype=float)
    bits = corner_bits(size.shape[1])
    factor = np.ones((1, bits.shape[0], bits.shape[0]))
    for axis in range(size.shape[1]):
        factor = factor * _factor(
            lumped, bits[:, None, axis], bits[None, :, axis], axis, radius, size
        )
    return np.prod(size, axis=1)[:, None, None] * factor


@method(
    equations={
        "edges": r"M_{1,K}^{(a)} = \frac{\prod_{i \ne a} h_i}{h_a} \bigotimes_{i \ne a} m",
        "lumped_edges": r"M_{1,K}^{(a)} = \frac{\prod_{i \ne a} h_i}{2^{d-1} h_a}\,I",
    },
    assumptions=(
        "an edge value is the line integral of the field along it (Whitney edges)",
        "a tensor-product (box) cell; Cartesian measure",
    ),
)
def edge_mass_blocks(
    size: np.ndarray, axis: int, lumped: bool, radius: np.ndarray | None = None
) -> np.ndarray:
    """The mass block of every cell's edges along ``axis``, ``(m, 2**(d-1), 2**(d-1))``.

    The edges are in the order of `edge_corners`. ``e^T M e`` over a cell is
    the integral of the square of the edge interpolant's component along
    ``axis``; lumped, ``prod(h_perp) / (2**(d-1) h_axis)`` on the diagonal, the
    conductance of the finite-difference stencil. ``radius`` weights the
    measure by ``2 pi r`` (see `node_mass_blocks`).
    """
    size = np.asarray(size, dtype=float)
    ndim = size.shape[1]
    starts = np.array([start for start, _ in edge_corners(ndim, axis)])
    bits = corner_bits(ndim)[starts]
    factor = np.ones((1, starts.size, starts.size))
    for other in range(ndim):
        if other != axis:
            factor = factor * _factor(
                lumped, bits[:, None, other], bits[None, :, other], other, radius, size
            )
    if radius is not None and axis == 0:  # constant along the radius
        factor = factor * _ring(radius, size[:, 0])[:, None, None]
    scale = np.prod(np.delete(size, axis, axis=1), axis=1) / size[:, axis]
    return scale[:, None, None] * factor


@method(
    equations={
        "cross": r"M_{1,K}^{(a,b)} = \frac{|K|}{h_a h_b}\,\frac14 \bigotimes_{i \ne a, b} m \quad (a \ne b)",
    },
    assumptions=(
        "an edge value is the line integral of the field along it (Whitney edges)",
        r"the same for the lumped and the consistent mass along $a$ and $b$: the vertex quadrature of a product of a hat and a constant is exact",
        "a tensor-product (box) cell; Cartesian measure",
    ),
)
def edge_cross_blocks(
    size: np.ndarray,
    axis_a: int,
    axis_b: int,
    lumped: bool,
    radius: np.ndarray | None = None,
) -> np.ndarray:
    """The coupling of every cell's edges along two different axes, ``(m, 2**(d-1), 2**(d-1))``.

    Rows are the edges along ``axis_a``, columns those along ``axis_b``, each
    in the order of `edge_corners`. ``e_a^T B e_b`` over a cell is the
    integral of the product of the edge interpolant's components along the two
    axes: what an off-diagonal coefficient ``K_ab`` multiplies in
    ``int E . K E``. The edge along ``a`` is a hat across ``b`` and constant
    along ``a``, the edge along ``b`` the reverse, so each of the two axes
    gives a factor ``1/2``; a third axis gives the 1D block ``m`` (lumped or
    consistent). ``radius`` weights the measure by ``2 pi r`` (see
    `node_mass_blocks`); along the radius the hat's moment then depends on the
    end it sits on, and differs between the lumped and the consistent mass.
    """
    if axis_a == axis_b:
        raise ValueError("the cross block couples two different axes")
    size = np.asarray(size, dtype=float)
    ndim = size.shape[1]
    bits = corner_bits(ndim)
    bits_a = bits[[start for start, _ in edge_corners(ndim, axis_a)]]
    bits_b = bits[[start for start, _ in edge_corners(ndim, axis_b)]]
    factor = np.full((1, bits_a.shape[0], bits_b.shape[0]), 0.25)
    for other in range(ndim):
        if other not in (axis_a, axis_b):
            factor = factor * _factor(
                lumped,
                bits_a[:, None, other],
                bits_b[None, :, other],
                other,
                radius,
                size,
            )
    if radius is not None and 0 in (axis_a, axis_b):
        moments = _ring_hat(lumped, radius, size[:, 0])
        # the edge across the radius is a hat in r, the one along it constant
        hat = bits_b[None, :, 0] if axis_a == 0 else bits_a[:, None, 0]
        factor = factor * 2 * moments[:, hat]
    scale = np.prod(size, axis=1) / (size[:, axis_a] * size[:, axis_b])
    return scale[:, None, None] * factor


@method(
    equations={
        "faces": r"M_{2,K}^{(a)} = \frac{h_a}{\prod_{i \ne a} h_i}\, m",
        "lumped_faces": r"M_{2,K}^{(a)} = \frac{h_a}{2 \prod_{i \ne a} h_i}\,I",
    },
    assumptions=(
        "a face value is the flux through it (Raviart–Thomas faces): the normal component varies linearly between the cell's two faces normal to the axis",
        "a tensor-product (box) cell; Cartesian measure",
    ),
)
def face_mass_blocks(
    size: np.ndarray, axis: int, lumped: bool, radius: np.ndarray | None = None
) -> np.ndarray:
    """The mass block of every cell's two faces normal to ``axis``, ``(m, 2, 2)``.

    Lower face first. ``f^T M f`` over a cell is the integral of the square of
    the face interpolant's component along ``axis``; lumped,
    ``h_axis / (2 prod(h_perp))`` on the diagonal. ``radius`` weights the
    measure by ``2 pi r`` (see `node_mass_blocks`).
    """
    size = np.asarray(size, dtype=float)
    scale = size[:, axis] / np.prod(np.delete(size, axis, axis=1), axis=1)
    bits = np.array([0, 1])
    factor = _factor(lumped, bits[:, None], bits[None, :], axis, radius, size)
    if radius is not None and axis != 0:  # constant across the faces, along r
        factor = factor * _ring(radius, size[:, 0])[:, None, None]
    return scale[:, None, None] * factor


def index_type(n: int) -> type:
    """The narrowest integer type of scipy's sparse indices for ``n`` rows or entries."""
    return np.int32 if n < np.iinfo(np.int32).max else np.int64


def scatter_blocks(
    blocks: np.ndarray, rows: np.ndarray, columns: np.ndarray, shape: tuple[int, int]
):
    """Sum per-cell blocks ``(m, a, b)`` into a sparse matrix.

    ``rows`` ``(m, a)`` and ``columns`` ``(m, b)`` are the global numbers of
    the blocks' rows and columns.
    """
    import scipy.sparse as sparse

    count, a, b = blocks.shape
    row = np.broadcast_to(rows[:, :, None], (count, a, b)).reshape(-1)
    column = np.broadcast_to(columns[:, None, :], (count, a, b)).reshape(-1)
    keep = blocks.reshape(-1) != 0.0
    return sparse.csr_matrix(
        sparse.coo_matrix(
            (blocks.reshape(-1)[keep], (row[keep], column[keep])), shape=shape
        )
    )


class BlockScatter:
    """`scatter_blocks` for blocks that change while their rows and columns stay.

    The pattern of the sum and where each block entry goes are found once;
    a call then sums the entries with one ``bincount``, about ten times
    faster than building the matrix again. The pattern keeps entries that
    are zero for some blocks (`scatter_blocks` drops the zero entries), so
    the matrices of all blocks have the same pattern.
    """

    def __init__(
        self, rows: np.ndarray, columns: np.ndarray, shape: tuple[int, int]
    ) -> None:
        """The pattern of blocks with rows ``rows`` ``(m, a)`` and columns ``columns`` ``(m, b)``."""
        count, a = rows.shape
        b = columns.shape[1]
        row = np.broadcast_to(rows[:, :, None], (count, a, b)).reshape(-1)
        column = np.broadcast_to(columns[:, None, :], (count, a, b)).reshape(-1)
        place = row.astype(np.int64) * shape[1] + column
        unique, self._position = np.unique(place, return_inverse=True)
        self._size = unique.size
        self._entries = count * a * b
        index = index_type(max(shape[1], unique.size))
        self._indices = (unique % shape[1]).astype(index)
        self._indptr = np.searchsorted(
            unique // shape[1], np.arange(shape[0] + 1)
        ).astype(index)
        self.shape = shape

    def __call__(self, blocks: np.ndarray):
        """The sum of ``blocks`` ``(m, a, b)``, a CSR matrix."""
        import scipy.sparse as sparse

        if blocks.size != self._entries:
            raise ValueError("the blocks do not match the scatter's pattern")
        data = np.bincount(
            self._position, weights=blocks.reshape(-1), minlength=self._size
        )
        return sparse.csr_matrix(
            (data, self._indices.copy(), self._indptr.copy()), shape=self.shape
        )


def _cell_gradient(ndim: int, axis: int) -> np.ndarray:
    """The differences of a cell's corners along its edges on ``axis``, ``(2**(d-1), 2**d)``."""
    pairs = edge_corners(ndim, axis)
    result = np.zeros((len(pairs), 2**ndim))
    for k, (start, end) in enumerate(pairs):
        result[k, start] = -1.0
        result[k, end] = 1.0
    return result


#: The corner patterns ``D_a^T D_a`` per edge of a cell, by dimension.
_EDGE_PATTERNS: dict[int, list[np.ndarray]] = {}


def _edge_patterns(ndim: int) -> list[np.ndarray]:
    """The ``(corners**2, edges)`` patterns of each axis's edge matrices."""
    if ndim not in _EDGE_PATTERNS:
        patterns = []
        corners = 2**ndim
        for axis in range(ndim):
            gradients = _cell_gradient(ndim, axis)
            patterns.append(
                (gradients[:, :, None] * gradients[:, None, :]).reshape(
                    gradients.shape[0], corners * corners
                )
            )
        _EDGE_PATTERNS[ndim] = patterns
    return _EDGE_PATTERNS[ndim]


@method(
    equations={
        "stiffness": r"S_K = \sum_{a, b} D_a^\top \big(K_{ab}\, M_{1,K}^{(a,b)}\big) D_b, \qquad M_{1,K}^{(a,a)} = M_{1,K}^{(a)}",
        "edges": r"M_{1,K}^{(a,b)} \to \mathrm{diag}(\sqrt{\kappa_a})\, M_{1,K}^{(a,b)}\, \mathrm{diag}(\sqrt{\kappa_b}) \quad \text{(a coefficient per edge)}",
        "energy": r"u^\top S_K u = \int_K \nabla u \cdot \mathsf{K}\, \nabla u \, dA \quad \text{(consistent mass, constant } \mathsf{K}\text{)}",
    },
    assumptions=(
        r"$D_a$ the corner differences along the cell's edges on axis $a$ (the local discrete gradient)",
        r"a symmetric coefficient $\mathsf{K}$ per cell; with the lumped mass the vertex quadrature of $\int \nabla u \cdot \mathsf{K} \nabla u$, positive for a positive definite $\mathsf{K}$",
        r"a coefficient per edge $\kappa \geq 0$ scales the edge's rows and columns by $\sqrt{\kappa}$: on the lumped (diagonal) blocks the edge's conductance times $\kappa$",
    ),
    components=(
        "patchwork.spaces.mass.edge_mass_blocks",
        "patchwork.spaces.mass.edge_cross_blocks",
    ),
)
def stiffness_blocks(
    size: np.ndarray,
    lumped: bool,
    tensor: np.ndarray | None = None,
    edge_scale: np.ndarray | None = None,
) -> np.ndarray:
    """The nodal stiffness block ``G^T M1(K) G`` of every cell, ``(m, 2**d, 2**d)``.

    ``size`` holds the cells' edge lengths ``(m, d)``. ``tensor`` is a
    symmetric coefficient per cell ``(m, d, d)`` (none: the identity), which
    weights the edge mass blocks along each axis and couples the edges of
    different axes (`edge_cross_blocks`). ``edge_scale`` ``(m, d 2**(d-1))``
    holds the square roots of a coefficient per edge of each cell, the edges
    along the first axis first, each axis's in the order of `edge_corners`.
    With neither, the lumped blocks give the five-point (seven-point in 3D)
    stencil and the consistent ones the Q1 stiffness.
    """
    size = np.asarray(size, dtype=float)
    count, ndim = size.shape
    per_axis = 2 ** (ndim - 1)
    corners = 2**ndim
    if lumped and (
        tensor is None or np.all(tensor[:, ~np.eye(ndim, dtype=bool)] == 0.0)
    ):
        # the lumped edge block is diagonal with 1/2^(d-1) on every edge; sum
        # the edge matrices without building or multiplying dense blocks
        patterns = _edge_patterns(ndim)
        result = np.zeros((count, corners, corners))
        weight = 0.5 ** (ndim - 1)
        for axis in range(ndim):
            scale = np.prod(np.delete(size, axis, axis=1), axis=1) / size[:, axis]
            edges = np.broadcast_to((scale * weight)[:, None], (count, per_axis))
            if tensor is not None:
                edges = edges * tensor[:, axis, axis, None]
            if edge_scale is not None:
                scale_edges = edge_scale[:, axis * per_axis : (axis + 1) * per_axis]
                edges = edges * scale_edges * scale_edges
            result += (edges @ patterns[axis]).reshape(count, corners, corners)
        return result
    gradients = [_cell_gradient(ndim, axis) for axis in range(ndim)]
    result = np.zeros((count, 2**ndim, 2**ndim))
    for a in range(ndim):
        for b in range(ndim):
            if a == b:
                block = edge_mass_blocks(size, a, lumped)
            elif tensor is None or not np.any(tensor[:, a, b]):
                continue
            else:
                block = edge_cross_blocks(size, a, b, lumped)
            if tensor is not None:
                block = block * tensor[:, a, b, None, None]
            if edge_scale is not None:
                block = (
                    block
                    * edge_scale[:, a * per_axis : (a + 1) * per_axis, None]
                    * edge_scale[:, None, b * per_axis : (b + 1) * per_axis]
                )
            # D_a^T B D_b for every cell: two batched products (an einsum over
            # the three indices at once is ten times slower)
            result += gradients[a].T @ block @ gradients[b]
    return result


def smallest_eigenvalue(tensor: np.ndarray) -> np.ndarray:
    """The smallest eigenvalue of every symmetric tensor of ``(m, d, d)``, ``(m,)``."""
    tensor = np.asarray(tensor, dtype=float)
    ndim = tensor.shape[1]
    if np.any(tensor[:, ~np.eye(ndim, dtype=bool)]):
        return np.linalg.eigvalsh(tensor)[:, 0]
    return np.diagonal(tensor, axis1=1, axis2=2).min(axis=1)


def center_gradient(ndim: int) -> np.ndarray:
    """The gradient at a unit cell's centre from its corner values, ``(d, 2**d)``.

    Along each axis the mean of the differences along the cell's parallel edges.
    """
    return (2.0 * corner_bits(ndim).T - 1.0) / 2 ** (ndim - 1)


@method(
    equations={
        "stiffness": r"S_K = |K|\, D^\top (\mathsf{K} - k_\perp \mathsf{I})\, D + k_\perp S_K^\mathrm{consistent}, \qquad k_\perp = \lambda_{\min}(\mathsf{K})",
        "gradient": r"(D u)_a = \frac{1}{2^{d-1} h_a} \sum_{\text{edges } pq \,\parallel\, a} (u_q - u_p)",
        "leak": r"\mathsf{K} = k_\parallel \mathbf{b}\mathbf{b}^\top + k_\perp(\mathsf{I} - \mathbf{b}\mathbf{b}^\top): \quad u^\top S_K u = |K|\,(k_\parallel - k_\perp)\, (\mathbf{b}\cdot D u)^2 + k_\perp\, u^\top S_K^\mathrm{consistent} u",
    },
    order=2,
    assumptions=(
        r"$\mathsf{K}$ symmetric and positive definite, one value per cell, at the cell's centre",
        r"one gradient per cell, so $k_\parallel$ sees only $\mathbf{b}\cdot\nabla u$ at the centre, which vanishes to second order for $u$ constant along $\mathbf{b}$",
        r"the gradient at the centre does not see a checkerboard; the isotropic part $k_\perp$ goes through the consistent stiffness, which does, and whose error does not grow with $k_\parallel$",
    ),
    references=(
        "[Günter, Yu, Krüger and Lackner, J. Comput. Phys. 209, 354 (2005)](https://doi.org/10.1016/j.jcp.2005.03.021): the gradient at the cell centre",
    ),
    components=("patchwork.spaces.mass.stiffness_blocks",),
)
def centered_stiffness_blocks(size: np.ndarray, tensor: np.ndarray) -> np.ndarray:
    """The stiffness block of every cell from the gradient at its centre, ``(m, 2**d, 2**d)``.

    For strongly anisotropic coefficients: ``tensor`` ``(m, d, d)`` is symmetric
    and positive definite, ``size`` the cells' edge lengths ``(m, d)``. For an
    isotropic coefficient the blocks are the consistent ones of `stiffness_blocks`.
    """
    size = np.asarray(size, dtype=float)
    ndim = size.shape[1]
    isotropic = smallest_eigenvalue(tensor)
    weight = tensor - isotropic[:, None, None] * np.eye(ndim)
    weight = weight * np.prod(size, axis=1)[:, None, None]
    weight = weight / (size[:, :, None] * size[:, None, :])
    gradient = center_gradient(ndim)
    blocks = gradient.T @ weight @ gradient
    return blocks + isotropic[:, None, None] * stiffness_blocks(size, lumped=False)
