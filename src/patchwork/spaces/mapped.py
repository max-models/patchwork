r"""The mass matrices and the measures of a mapped hierarchy, cell by cell.

On a mapped patch a leaf cell is the image of a logical box, so the integrals
of the basis functions carry the map's Jacobian and metric. At a logical point
$\xi$ the physical gradient of a function is $DF^{-\top}\nabla_\xi$, so the
1-form mass weight is $G^{-1}\sqrt{\det G}$, the 2-form one
$G/\sqrt{\det G}$ (up to the degree-of-freedom normalisation by the logical
edge length or face area), and the 0-form one $\sqrt{\det G}$. The integrals
are Gauss–Legendre quadrature over the reference cell, exact for the annulus
with three points per axis; the lumped masses use the vertex quadrature, as the
Cartesian blocks do. Where $DF$ jumps (the ``kinks`` of a map, which are faces of
cells) a vertex takes the value on the side of its cell.

The degrees of freedom stay the Cartesian-style integrals of the r–z metric:
node values, line integrals along the edges, fluxes through the faces and
integrals over the cells. Only the mass blocks (and with them the solvers),
the volumes and the areas carry the metric.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from patchwork.maps.mapping import CoordinateMap, quadrature
from patchwork.spaces.leaves import span_rows
from patchwork.spaces.mass import (
    center_gradient,
    corner_bits,
    edge_corners,
    smallest_eigenvalue,
)

#: How far inside a cell a corner is evaluated on a map with kinks, relative to the cell.
#: The maps choose the side of a kink with a tolerance of 1e-12, which this has to exceed
#: for the smallest cell: about 1e-6 of the logical domain.
KINK_MARGIN = 1.0e-6


def logical_cells(nodes: Any) -> tuple[np.ndarray, np.ndarray]:
    """The logical lower corners and spans of the leaf cells, ``(m, ndim)`` each."""
    lower = np.asarray(nodes.hierarchy.lower_bound, dtype=float) + np.asarray(
        nodes.cell_lower, dtype=float
    ) * np.asarray(nodes.hierarchy.spacing(nodes._finest), dtype=float)
    span = span_rows(np.asarray(nodes.cell_span, dtype=float)) * np.asarray(
        nodes.hierarchy.spacing(nodes._finest), dtype=float
    )
    return lower, span


def _rule(ndim: int, lumped: bool, order: int) -> tuple[np.ndarray, np.ndarray]:
    """The quadrature points ``(q, ndim)`` in the unit box and their weights."""
    if lumped:
        return corner_bits(ndim).astype(float), np.full(2**ndim, 2.0**-ndim)
    x, w = quadrature(order)
    grid = np.meshgrid(*([x] * ndim), indexing="ij")
    weights = np.meshgrid(*([w] * ndim), indexing="ij")
    points = np.stack([part.reshape(-1) for part in grid], axis=1)
    return points, np.prod([part.reshape(-1) for part in weights], axis=0)


def _metric_inverse(metric: np.ndarray) -> np.ndarray:
    """The inverse of a symmetric metric ``(d, d, ...)``, elementwise by dimension."""
    ndim = metric.shape[0]
    inverse = np.empty_like(metric)
    if ndim == 1:
        inverse[0, 0] = 1.0 / metric[0, 0]
        return inverse
    if ndim == 2:
        a, b, d = metric[0, 0], metric[0, 1], metric[1, 1]
        determinant = a * d - b * b
        inverse[0, 0] = d / determinant
        inverse[0, 1] = inverse[1, 0] = -b / determinant
        inverse[1, 1] = a / determinant
        return inverse
    a, b, c = metric[0, 0], metric[0, 1], metric[0, 2]
    d, e, f = metric[1, 1], metric[1, 2], metric[2, 2]
    determinant = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d)
    inverse[0, 0] = (d * f - e * e) / determinant
    inverse[0, 1] = inverse[1, 0] = (c * e - b * f) / determinant
    inverse[0, 2] = inverse[2, 0] = (b * e - c * d) / determinant
    inverse[1, 1] = (a * f - c * c) / determinant
    inverse[1, 2] = inverse[2, 1] = (b * c - a * e) / determinant
    inverse[2, 2] = (a * d - b * b) / determinant
    return inverse


def _metric_of(jacobian: np.ndarray) -> np.ndarray:
    """The metric ``DF^T DF`` of a Jacobian ``(d, d, ...)``, elementwise by dimension."""
    ndim = jacobian.shape[0]
    metric = np.empty_like(jacobian)
    if ndim == 1:
        metric[0, 0] = jacobian[0, 0] ** 2
        return metric
    if ndim == 2:
        j00, j01 = jacobian[0, 0], jacobian[0, 1]
        j10, j11 = jacobian[1, 0], jacobian[1, 1]
        metric[0, 0] = j00 * j00 + j10 * j10
        metric[0, 1] = metric[1, 0] = j00 * j01 + j10 * j11
        metric[1, 1] = j01 * j01 + j11 * j11
        return metric
    j00, j01, j02 = jacobian[0, 0], jacobian[0, 1], jacobian[0, 2]
    j10, j11, j12 = jacobian[1, 0], jacobian[1, 1], jacobian[1, 2]
    j20, j21, j22 = jacobian[2, 0], jacobian[2, 1], jacobian[2, 2]
    metric[0, 0] = j00 * j00 + j10 * j10 + j20 * j20
    metric[0, 1] = metric[1, 0] = j00 * j01 + j10 * j11 + j20 * j21
    metric[0, 2] = metric[2, 0] = j00 * j02 + j10 * j12 + j20 * j22
    metric[1, 1] = j01 * j01 + j11 * j11 + j21 * j21
    metric[1, 2] = metric[2, 1] = j01 * j02 + j11 * j12 + j21 * j22
    metric[2, 2] = j02 * j02 + j12 * j12 + j22 * j22
    return metric


def _at(
    mapping: CoordinateMap,
    lower: np.ndarray,
    span: np.ndarray,
    points: np.ndarray,
    *,
    metric: bool = False,
    inverse: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    r"""The measure and the requested metric data at the quadrature points of every cell.

    Returns ``measure`` ``(m, q)``, ``metric`` and ``inverse`` ``(d, d, m, q)``
    (``None`` unless asked for; each costs a Jacobian or a matrix inverse) and
    the determinant ``(m, q)``. ``measure`` is $|K| \sqrt{\det G}$; the
    quadrature weight is the caller's, and the lumped and consistent rules
    differ only in the points.
    """
    count, ndim = lower.shape
    if any(len(lines) for lines in getattr(mapping, "kinks", ())):
        # DF jumps at a kink, which is a face of cells: take the side of the cell
        points = np.clip(points, KINK_MARGIN, 1.0 - KINK_MARGIN)
    logical = lower[:, None, :] + span[:, None, :] * points[None, :, :]
    flat = logical.reshape(-1, ndim)
    coordinates = tuple(flat[:, axis] for axis in range(ndim))
    cell = np.prod(span, axis=1)
    metric_values = None
    inverse_values = None
    if (metric or inverse) and type(mapping).geometry is not CoordinateMap.geometry:
        # a map that evaluates these together (e.g. from a table) does one pass
        determinant, metric_data, inverse_data, _ = mapping.geometry(
            coordinates,
            metric=metric,
            inverse_metric=inverse,
            cofactor=False,
        )
        determinant = determinant.reshape(count, points.shape[0])
        if metric:
            assert metric_data is not None
            metric_values = metric_data.reshape(ndim, ndim, count, -1)
        if inverse:
            assert inverse_data is not None
            inverse_values = inverse_data.reshape(ndim, ndim, count, -1)
    elif (
        (metric or inverse)
        and type(mapping).metric is CoordinateMap.metric
        and (
            not inverse or type(mapping).inverse_metric is CoordinateMap.inverse_metric
        )
    ):
        # one Jacobian gives the metric, without the generic matrix product
        determinant = mapping.det(coordinates).reshape(count, points.shape[0])
        jacobian = np.asarray(mapping.jacobian(coordinates), dtype=float).reshape(
            ndim, ndim, count, -1
        )
        full_metric = _metric_of(jacobian)
        if inverse:
            inverse_values = _metric_inverse(full_metric)
        metric_values = full_metric if metric else None
    else:
        determinant = mapping.det(coordinates).reshape(count, points.shape[0])
        if inverse and type(mapping).inverse_metric is not CoordinateMap.inverse_metric:
            # a map with its own inverse metric knows it cheaper
            inverse_values = mapping.inverse_metric(coordinates).reshape(
                ndim, ndim, count, -1
            )
            if metric:
                metric_values = mapping.metric(coordinates).reshape(
                    ndim, ndim, count, -1
                )
        elif metric or inverse:
            metric_values = mapping.metric(coordinates).reshape(ndim, ndim, count, -1)
            if inverse:
                inverse_values = _metric_inverse(metric_values)
            if not metric:
                metric_values = None
    measure = determinant * cell[:, None]
    return measure, metric_values, inverse_values, determinant


def _basis(ndim: int, points: np.ndarray) -> np.ndarray:
    """The node basis at the quadrature points, ``(q, 2**ndim)``."""
    bits = corner_bits(ndim)
    return np.prod(
        np.where(bits[None, :, :] == 1, points[:, None, :], 1.0 - points[:, None, :]),
        axis=2,
    )


def _edge_basis(ndim: int, axis: int, points: np.ndarray) -> np.ndarray:
    """The edge basis along ``axis``: a constant along it, hats across, ``(q, 2**(d-1))``."""
    bits = corner_bits(ndim)[[start for start, _ in edge_corners(ndim, axis)]]
    others = [other for other in range(ndim) if other != axis]
    return np.prod(
        np.where(
            bits[None, :, others] == 1,
            points[:, None, others],
            1.0 - points[:, None, others],
        ),
        axis=2,
    )


def _face_basis(points: np.ndarray, axis: int) -> np.ndarray:
    """The face basis normal to ``axis``: a hat along it, constant across, ``(q, 2)``."""
    return np.stack((1.0 - points[:, axis], points[:, axis]), axis=1)


def node_mass_blocks(
    mapping: CoordinateMap,
    lower: np.ndarray,
    span: np.ndarray,
    lumped: bool = False,
    order: int = 3,
) -> np.ndarray:
    r"""The node mass block of every mapped cell, ``(m, 2**d, 2**d)``.

    ``u^T M u = \int u^2 \sqrt{\det G}\, d\xi`` for the multilinear interpolant.
    """
    points, weights = _rule(lower.shape[1], lumped, order)
    measure, _, _, _ = _at(mapping, lower, span, points)
    basis = _basis(lower.shape[1], points)
    products = (basis[:, :, None] * basis[:, None, :]).reshape(points.shape[0], -1)
    contracted = (measure * weights[None, :]) @ products
    return contracted.reshape(lower.shape[0], basis.shape[1], basis.shape[1])


def edge_mass_blocks(
    mapping: CoordinateMap,
    lower: np.ndarray,
    span: np.ndarray,
    lumped: bool = False,
    order: int = 3,
) -> np.ndarray:
    r"""The edge mass block of every mapped cell, ``(m, n1, n1)``, all axes stacked.

    ``n1 = d 2**(d-1)``, the edges along the first axis first, each axis in the
    order of `edge_corners`. The entry between two edges is
    ``\int \phi_i \phi_j (G^{-1})_{ab} \sqrt{\det G} / (h_a h_b)\, d\xi``.
    """
    ndim = lower.shape[1]
    points, weights = _rule(ndim, lumped, order)
    measure, _, inverse, _ = _at(mapping, lower, span, points, inverse=True)
    assert inverse is not None
    per_axis = 2 ** (ndim - 1)
    blocks = np.zeros((lower.shape[0], ndim * per_axis, ndim * per_axis))
    basis = [_edge_basis(ndim, axis, points) for axis in range(ndim)]
    count, q = measure.shape
    products = [
        [
            (basis[a][:, :, None] * basis[b][:, None, :]).reshape(q, -1)
            for b in range(ndim)
        ]
        for a in range(ndim)
    ]
    weighted = measure * weights[None, :]
    inverse_span = 1.0 / span
    for a in range(ndim):
        for b in range(ndim):
            factor = inverse_span[:, a] * inverse_span[:, b]
            weight = weighted * inverse[a, b] * factor[:, None]
            blocks[
                :, a * per_axis : (a + 1) * per_axis, b * per_axis : (b + 1) * per_axis
            ] = (weight @ products[a][b]).reshape(count, per_axis, per_axis)
    return blocks


def face_mass_blocks(
    mapping: CoordinateMap,
    lower: np.ndarray,
    span: np.ndarray,
    lumped: bool = False,
    order: int = 3,
) -> np.ndarray:
    r"""The face mass block of every mapped cell, ``(m, n2, n2)``, all axes stacked.

    ``n2 = 2 d``, the two faces normal to each axis. The entry between two faces
    is ``\int \phi_i \phi_j (G/\sqrt{\det G})_{ab} / (A_a A_b)\, d\xi``, with
    $\phi$ the linear profile along the normal and $A_a$ the logical area of a
    face normal to axis $a$ (the degrees of freedom are fluxes).
    """
    ndim = lower.shape[1]
    points, weights = _rule(ndim, lumped, order)
    measure, metric, _, determinant = _at(mapping, lower, span, points, metric=True)
    assert metric is not None
    area = np.prod(span, axis=1)[:, None] / span
    blocks = np.zeros((lower.shape[0], 2 * ndim, 2 * ndim))
    basis = [_face_basis(points, axis) for axis in range(ndim)]
    for a in range(ndim):
        for b in range(ndim):
            weight = (
                measure
                * metric[a, b]
                * weights[None, :]
                / (area[:, a, None] * area[:, b, None])
                / determinant**2
            )
            block = np.einsum(
                "mq,qi,qj->mij",
                weight,
                basis[a],
                basis[b],
                optimize=True,
            )
            blocks[:, 2 * a : 2 * (a + 1), 2 * b : 2 * (b + 1)] = block
    return blocks


def stiffness_blocks(
    mapping: CoordinateMap,
    lower: np.ndarray,
    span: np.ndarray,
    lumped: bool = False,
    order: int = 3,
) -> np.ndarray:
    r"""The nodal stiffness ``G^\top M_1 G`` of every mapped cell, ``(m, 2**d, 2**d)``.

    The corner differences of the cell's edges times the edge mass block: the
    discrete $-\nabla\cdot(K\nabla u)$ in the metric.
    """
    ndim = lower.shape[1]
    per_axis = 2 ** (ndim - 1)
    edges = edge_mass_blocks(mapping, lower, span, lumped, order)
    gradients = np.zeros((ndim * per_axis, 2**ndim))
    for axis in range(ndim):
        for k, (start, end) in enumerate(edge_corners(ndim, axis)):
            gradients[axis * per_axis + k, start] = -1.0
            gradients[axis * per_axis + k, end] = 1.0
    return np.einsum("ei,mef,fj->mij", gradients, edges, gradients, optimize=True)


def centered_stiffness_blocks(
    mapping: CoordinateMap,
    lower: np.ndarray,
    span: np.ndarray,
    tensor: np.ndarray,
) -> np.ndarray:
    r"""The stiffness of every mapped cell from the gradient at its centre, ``(m, 2**d, 2**d)``.

    ``tensor`` ``(m, d, d)`` is the coefficient $\mathsf{K}$ in physical
    components at the image of the logical centre (``cell_centers`` of the
    nodes), symmetric and positive definite. In logical coordinates it is
    $\det(DF)\, DF^{-1}\, \mathsf{K}\, DF^{-\top}$. As in
    `patchwork.spaces.mass.centered_stiffness_blocks`, its isotropic part goes
    through the consistent `stiffness_blocks`, which sees a checkerboard. (The lumped
    ones take the metric at the cell corners, where the disc and tokamak maps are
    singular, and are first order there.)
    """
    ndim = lower.shape[1]
    centers = lower + 0.5 * span
    coordinates = tuple(centers[:, axis] for axis in range(ndim))
    # (m, d, d), the physical component first
    jacobian = np.moveaxis(np.asarray(mapping.jacobian(coordinates)), 2, 0)
    inverse = np.linalg.inv(jacobian) / span[:, :, None]
    isotropic = smallest_eigenvalue(tensor)
    weight = inverse @ (tensor - isotropic[:, None, None] * np.eye(ndim))
    weight = weight @ np.swapaxes(inverse, 1, 2)
    volume = np.asarray(mapping.det(coordinates)) * np.prod(span, axis=1)
    gradient = center_gradient(ndim)
    blocks = gradient.T @ (weight * volume[:, None, None]) @ gradient
    laplacian = stiffness_blocks(mapping, lower, span, lumped=False)
    return blocks + isotropic[:, None, None] * laplacian


def cell_volumes(
    mapping: CoordinateMap,
    lower: np.ndarray,
    span: np.ndarray,
    order: int = 3,
) -> np.ndarray:
    r"""The physical volume of every mapped cell: ``\int \det DF\, d\xi``."""
    points, weights = _rule(lower.shape[1], False, order)
    measure, _, _, _ = _at(mapping, lower, span, points)
    return np.sum(measure * weights[None, :], axis=1)


def edge_lengths(
    nodes: Any,
    lattice: np.ndarray,
    direction: np.ndarray,
    span: np.ndarray,
    order: int = 4,
) -> np.ndarray:
    r"""The physical length of every mapped edge: $\int |DF e_a|\, d\xi_a$.

    ``lattice`` is the edge's lower corner on the finest lattice, ``direction``
    its axis and ``span`` its width there. The annulus's angular edges are arcs,
    not chords, so their length is $r\,\Delta\theta$.
    """
    hierarchy = nodes.hierarchy
    mapping = hierarchy.map
    ndim = nodes.ndim
    spacing = np.asarray(nodes._spacing, dtype=float)
    origin = np.asarray(hierarchy.lower_bound, dtype=float)
    start = origin + np.asarray(lattice, dtype=float) * spacing
    length = np.asarray(span, dtype=float) * spacing[direction]
    xi, weights = quadrature(order)
    total = np.zeros(lattice.shape[0])
    for axis in range(ndim):
        mine = np.nonzero(direction == axis)[0]
        if not mine.size:
            continue
        base = start[mine]
        extent = length[mine]
        for point, weight in zip(xi, weights, strict=True):
            logical = base.copy()
            logical[:, axis] += point * extent
            jacobian = mapping.jacobian(tuple(logical[:, a] for a in range(ndim)))
            speed = np.sqrt(np.sum(jacobian[:, axis, :] ** 2, axis=0))
            total[mine] += weight * extent * speed
    return total


def face_measures_at(
    mapping: CoordinateMap,
    axis: int,
    position: tuple[Any, ...],
    span: tuple[Any, ...],
    order: int = 3,
) -> np.ndarray:
    r"""The physical areas of mapped faces normal to ``axis``, $\int |\mathrm{cof}_a|\, d\xi_\perp$.

    ``position`` is the logical position of every face along each axis and
    ``span`` the logical extents of its cell (zero along ``axis``), one array
    per axis, broadcastable against each other. The cofactor column is taken
    from a single Jacobian evaluation at all quadrature points of all faces.
    """
    ndim = mapping.ndim
    position = tuple(np.asarray(value, dtype=float) for value in position)
    span = tuple(np.asarray(value, dtype=float) for value in span)
    if ndim == 1:
        shape = np.broadcast_shapes(*(np.shape(value) for value in position))
        return np.ones(shape)
    others = [other for other in range(ndim) if other != axis]
    shape = np.broadcast_shapes(
        *(np.shape(value) for value in position),
        *(np.shape(span[other]) for other in others),
    )
    xi, weights = quadrature(order)
    grids = np.meshgrid(*([xi] * len(others)), indexing="ij")
    weight_grids = np.meshgrid(*([weights] * len(others)), indexing="ij")
    offsets = np.zeros((xi.size ** len(others), ndim))
    weight = np.ones(offsets.shape[0])
    for k, other in enumerate(others):
        offsets[:, other] = grids[k].reshape(-1)
        weight *= weight_grids[k].reshape(-1)
    base = [np.broadcast_to(value, shape) for value in position]
    extents = [np.broadcast_to(value, shape) for value in span]
    logical = [
        base[a][..., None]
        + (extents[a][..., None] * offsets[None, :, a] if a != axis else 0.0)
        for a in range(ndim)
    ]
    jacobian = mapping.jacobian(tuple(logical))
    if ndim == 2:
        b = others[0]
        speed = np.sqrt(jacobian[0, b] ** 2 + jacobian[1, b] ** 2)
    else:
        b, c = others
        cross = (
            jacobian[1, b] * jacobian[2, c] - jacobian[2, b] * jacobian[1, c],
            jacobian[2, b] * jacobian[0, c] - jacobian[0, b] * jacobian[2, c],
            jacobian[0, b] * jacobian[1, c] - jacobian[1, b] * jacobian[0, c],
        )
        speed = np.sqrt(cross[0] ** 2 + cross[1] ** 2 + cross[2] ** 2)
    logical_area = np.ones(shape)
    for other in others:
        logical_area = logical_area * extents[other]
    return logical_area * np.sum(speed * weight, axis=-1)


def face_areas(
    nodes: Any,
    lattice: np.ndarray,
    normal: np.ndarray,
    span: np.ndarray,
    order: int = 4,
) -> np.ndarray:
    r"""The physical area of every mapped face: $\int |\mathrm{cof}_a|\, d\xi_\perp$.

    ``lattice`` is the face's lower corner on the finest lattice, ``normal`` its
    axis and ``span`` the width of the cell it bounds there.
    """
    hierarchy = nodes.hierarchy
    mapping = hierarchy.map
    ndim = nodes.ndim
    spacing = np.asarray(nodes._spacing, dtype=float)
    origin = np.asarray(hierarchy.lower_bound, dtype=float)
    position = origin + np.asarray(lattice, dtype=float) * spacing
    extent = span_rows(np.asarray(span, dtype=float)) * spacing[None, :]
    total = np.zeros(lattice.shape[0])
    for axis in range(ndim):
        mine = np.nonzero(normal == axis)[0]
        if not mine.size:
            continue
        face_span = extent[mine].copy()
        face_span[:, axis] = 0.0
        total[mine] = face_measures_at(
            mapping,
            axis,
            tuple(position[mine][:, a] for a in range(ndim)),
            tuple(face_span[:, a] for a in range(ndim)),
            order,
        )
    return total
