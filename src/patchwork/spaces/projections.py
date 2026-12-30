r"""Given fields onto the spaces: the de Rham interpolants and the L² projection.

`interpolate` gives the degrees of freedom of a field in each space, exactly
as the spaces define them: the values at the nodes, the line integrals along
the edges, the fluxes through the faces and the integrals over the leaf cells,
by Gauss–Legendre quadrature of ``order`` points per axis. These are the
commuting (de Rham) interpolants: the incidence matrices map one to the next,

$$
G\,\Pi_0 \phi = \Pi_1 \nabla\phi, \qquad C\,\Pi_1 \mathbf{A} = \Pi_2 \nabla\times\mathbf{A},
\qquad D\,\Pi_2 \mathbf{B} = \Pi_3 \nabla\cdot\mathbf{B},
$$

to the quadrature error (none for polynomials of degree below ``2 order``).
Every entity gets its own integral, hanging ones included; ``T @ values``
replaces those of the hanging entities by the constrained ones of the
conforming field.

`project` gives the L² projection instead: the conforming field (hanging
entities constrained) closest to the given one in the norm of the space's
mass matrix, lumped or consistent, Cartesian, over the rings of an r–z
hierarchy, or on a mapped hierarchy. It reproduces a field of the space
exactly with the consistent mass (up to the mapped mass' three-point
quadrature: pass ``order=3`` to match it and reproduce exactly).

The degrees of freedom do not depend on the metric (they are integrals in the
plane of the coordinates); the metric enters through the mass matrices only.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg
from methodcard import method

from patchwork.kernels.jacobian_solve import kernel as _jacobian_solve_kernel
from patchwork.spaces.cells import CompositeCells
from patchwork.spaces.edges import CompositeEdges
from patchwork.spaces.faces import CompositeFaces
from patchwork.spaces.leaves import span_along, span_rows
from patchwork.spaces.mass import corner_bits, cylindrical, edge_corners
from patchwork.spaces.nodes import CompositeNodes

#: A scalar field ``f(x, y, ...)`` or a vector one returning a component per axis.
Field = Callable[..., Any]

Space = CompositeNodes | CompositeEdges | CompositeFaces | CompositeCells


def _gauss(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss–Legendre points and weights on ``[0, 1]``."""
    if order < 1:
        raise ValueError(f"the quadrature order must be at least 1, got {order}")
    points, weights = np.polynomial.legendre.leggauss(order)
    return (points + 1.0) / 2.0, weights / 2.0


def _tensor(order: int, ndim: int) -> tuple[np.ndarray, np.ndarray]:
    """Tensor Gauss points ``(q, ndim)`` and weights ``(q,)`` on the unit box."""
    if ndim == 0:
        return np.zeros((1, 0)), np.ones(1)
    x, w = _gauss(order)
    grid = np.meshgrid(*([x] * ndim), indexing="ij")
    weights = np.meshgrid(*([w] * ndim), indexing="ij")
    return (
        np.stack([g.reshape(-1) for g in grid], axis=1),
        np.prod([g.reshape(-1) for g in weights], axis=0),
    )


def _scalar(function: Field, points: np.ndarray) -> np.ndarray:
    """A scalar field at ``points`` ``(k, ndim)``, broadcast to ``(k,)``."""
    value = np.asarray(function(*points.T), dtype=float)
    return np.broadcast_to(value, (points.shape[0],))


def _vector(function: Field, points: np.ndarray) -> list[np.ndarray]:
    """A vector field at ``points`` ``(k, ndim)``: one ``(k,)`` array per axis."""
    ndim = points.shape[1]
    value = function(*points.T)
    if len(value) != ndim:
        raise ValueError(
            f"a vector field on a {ndim}D mesh returns {ndim} components, "
            f"got {len(value)}"
        )
    return [
        np.broadcast_to(np.asarray(part, dtype=float), (points.shape[0],))
        for part in value
    ]


#: How far inside a cell the map is evaluated on a map with kinks, relative
#: to the cell; the same margin as the mapped masses take for a vertex rule.
_MAPPED_KINK_MARGIN = 1.0e-6


def _is_mapped(space: Space) -> bool:
    """Whether the space lives on a mapped hierarchy."""
    if isinstance(space, CompositeCells | CompositeNodes):
        return space.mapped
    return space.nodes.mapped


def _node_basis(ndim: int, points: np.ndarray) -> np.ndarray:
    """The node basis at the unit-box points, ``(q, 2**ndim)``."""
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


def _jacobian_det(jacobian: np.ndarray) -> np.ndarray:
    """The determinant of a Jacobian ``(d, d, ...)``, elementwise by dimension."""
    ndim = jacobian.shape[0]
    if ndim == 1:
        return jacobian[0, 0]
    if ndim == 2:
        return jacobian[0, 0] * jacobian[1, 1] - jacobian[0, 1] * jacobian[1, 0]
    a, b, c = jacobian[0]
    d, e, f = jacobian[1]
    g, h, i = jacobian[2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def _jacobian_solve(
    jacobian: np.ndarray, determinant: np.ndarray, components: np.ndarray
) -> np.ndarray:
    """The logical vector ``DF^{-1} f`` of a physical field at every point.

    ``jacobian`` is ``(d, d, m, q)``, ``determinant`` ``(m, q)`` and
    ``components`` ``(d, m, q)``; the result has the shape of ``components``.
    The inverse is applied directly, without forming it, by the compiled kernel
    (NumPy where there is no compiler).
    """
    jacobian = np.ascontiguousarray(jacobian, dtype=float)
    determinant = np.ascontiguousarray(determinant, dtype=float)
    given = np.ascontiguousarray(components, dtype=float)
    result = np.empty_like(given)
    _jacobian_solve_kernel(jacobian, determinant, given, result)
    return result


def _cofactor_column(jacobian: np.ndarray, normal: int) -> np.ndarray:
    """Column ``normal`` of the cofactor matrix of a Jacobian ``(d, d, ...)``.

    The area vector of a face normal to logical axis ``normal``: the cross
    product of the other two columns in two and three dimensions, with the
    alternating sign; ``(d, ...)``.
    """
    ndim = jacobian.shape[0]
    if ndim == 1:
        return jacobian[0, 0]
    if ndim == 2:
        if normal == 0:
            return np.stack((jacobian[1, 1], -jacobian[0, 1]))
        return np.stack((-jacobian[1, 0], jacobian[0, 0]))
    first, second = [axis for axis in range(3) if axis != normal]
    u, v = jacobian[:, first], jacobian[:, second]
    cross = np.stack(
        (
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        )
    )
    return -cross if normal == 1 else cross


def _add_local(load: np.ndarray, columns: np.ndarray, local: np.ndarray) -> None:
    """Add per-cell, per-entity contributions ``(m, k)`` to ``load``."""
    for j in range(columns.shape[1]):
        load += np.bincount(columns[:, j], weights=local[:, j], minlength=load.size)


def _mapped_quadrature(
    space: Space, order: int, *, jacobian: bool = True
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
]:
    """The Gauss rule and map data of every mapped leaf cell.

    Returns ``points`` ``(q, d)``, ``weights`` ``(q,)``, ``measure`` ``(m, q)``
    (including the quadrature weights and the logical cell volume), ``where``
    physical points ``(m q, d)``, ``jacobian`` ``(d, d, m, q)`` (``None``
    unless asked for), ``determinant`` ``(m, q)`` and ``span`` ``(m, d)``.
    """
    if isinstance(space, CompositeCells | CompositeNodes):
        hierarchy = space.hierarchy
        lower, span = space.logical_lower, space.logical_span
    else:
        nodes = space.nodes
        hierarchy = nodes.hierarchy
        lower, span = nodes.logical_lower, nodes.logical_span
    mapping = hierarchy.map
    assert mapping is not None
    ndim = lower.shape[1]
    count = lower.shape[0]
    points, weights = _tensor(order, ndim)
    if any(len(lines) for lines in getattr(mapping, "kinks", ())):
        points = np.clip(points, _MAPPED_KINK_MARGIN, 1.0 - _MAPPED_KINK_MARGIN)
    logical = lower[:, None, :] + span[:, None, :] * points[None, :, :]
    flat = logical.reshape(-1, ndim)
    coordinates = tuple(flat[:, axis] for axis in range(ndim))
    where = np.column_stack(hierarchy.physical_points(coordinates))
    values: np.ndarray | None = None
    if jacobian:
        values = np.asarray(mapping.jacobian(coordinates), dtype=float).reshape(
            ndim, ndim, count, -1
        )
        determinant = _jacobian_det(values)
    else:
        determinant = np.asarray(mapping.det(coordinates), dtype=float).reshape(
            count, points.shape[0]
        )
    measure = determinant * np.prod(span, axis=1)[:, None] * weights[None, :]
    return points, weights, measure, where, values, determinant, span


def _mapped_load(space: Space, function: Field, metric: str, order: int) -> np.ndarray:
    """The load ``b_i = int f . Lambda_i dV`` of the mapped spaces."""
    if isinstance(space, CompositeCells):
        raise TypeError("mapped cells are projected by their integrals")
    hierarchy = (
        space.hierarchy if isinstance(space, CompositeNodes) else space.nodes.hierarchy
    )
    cylindrical(hierarchy, metric)
    nodes_only = isinstance(space, CompositeNodes)
    points, weights, measure, where, jacobian, determinant, span = _mapped_quadrature(
        space, order, jacobian=not nodes_only
    )
    ndim = span.shape[1]
    count, q = measure.shape
    if isinstance(space, CompositeNodes):
        values = _scalar(function, where).reshape(count, q)
        local = (values * measure) @ _node_basis(ndim, points)
        load = np.zeros(space.num_nodes)
        _add_local(load, space.cell_corners, local)
        return load
    components = np.stack([part.reshape(count, q) for part in _vector(function, where)])
    if isinstance(space, CompositeEdges):
        assert jacobian is not None
        # J^-1 f: the physical vector in logical components of the 1-form
        covector = _jacobian_solve(jacobian, determinant, components)
        load = np.zeros(space.num_edges)
        per_axis = 2 ** (ndim - 1)
        for axis in range(ndim):
            weight = covector[axis] * measure / span[:, axis, None]
            local = weight @ _edge_basis(ndim, axis, points)
            columns = space.cell_edges[:, axis * per_axis : (axis + 1) * per_axis]
            _add_local(load, columns, local)
        return load
    # faces: the flux of J^T f through each logical face, times its span
    assert jacobian is not None
    flux = np.einsum("iamq,imq->amq", jacobian, components)
    load = np.zeros(space.num_faces)
    for axis in range(ndim):
        weight = flux[axis] * span[:, axis, None] * weights[None, :]
        local = weight @ _face_basis(points, axis)
        columns = space.cell_faces[:, [2 * axis, 2 * axis + 1]]
        _add_local(load, columns, local)
    return load


def _space_kind(space: Any) -> str:
    if isinstance(space, CompositeNodes):
        return "nodes"
    if isinstance(space, CompositeEdges):
        return "edges"
    if isinstance(space, CompositeFaces):
        return "faces"
    if isinstance(space, CompositeCells):
        return "cells"
    raise TypeError(
        "expected a CompositeNodes, CompositeEdges, CompositeFaces or "
        f"CompositeCells, got {type(space).__name__}"
    )


# The interpolants ---------------------------------------------------------------#
def _mapped_edge_integrals(
    edges: CompositeEdges, function: Field, order: int
) -> np.ndarray:
    r"""The line integral of the tangential component along every mapped edge.

    Each edge is the image of the logical segment: ``F`` along the axis, the
    tangent ``DF e_a`` at every Gauss point, so the integral carries the map.
    """
    nodes = edges.nodes
    hierarchy = nodes.hierarchy
    ndim = nodes.ndim
    start = np.asarray(hierarchy.lower_bound, dtype=float) + np.asarray(
        edges.lattice, dtype=float
    ) * np.asarray(nodes._spacing, dtype=float)
    length = (
        np.asarray(edges.span, dtype=float)
        * np.asarray(nodes._spacing)[edges.direction]
    )
    x, w = _gauss(order)
    total = np.zeros(edges.num_edges)
    for axis in range(ndim):
        mine = np.nonzero(edges.direction == axis)[0]
        if not mine.size:
            continue
        count = mine.size
        extent = length[mine]
        logical = np.repeat(start[mine][:, None, :], x.size, axis=1)
        logical[:, :, axis] += x[None, :] * extent[:, None]
        flat = logical.reshape(-1, ndim)
        coordinates = tuple(flat[:, a] for a in range(ndim))
        where = np.column_stack(hierarchy.physical_points(coordinates))
        jacobian = hierarchy.map.jacobian(coordinates)  # type: ignore[union-attr]
        tangent = jacobian[:, axis, :] * np.repeat(extent, x.size)[None, :]
        components = _vector(function, where)
        along = components[0] * tangent[0]
        for a in range(1, ndim):
            along = along + components[a] * tangent[a]
        total[mine] = (along.reshape(count, x.size) * w[None, :]).sum(axis=1)
    return total


def _edge_integrals(edges: CompositeEdges, function: Field, order: int) -> np.ndarray:
    """The line integral of the tangential component along every edge."""
    if edges.nodes.mapped:
        return _mapped_edge_integrals(edges, function, order)
    nodes = edges.nodes
    start = nodes.coordinates[edges.ends[:, 0]]
    x, w = _gauss(order)
    rows = np.arange(edges.num_edges)
    total = np.zeros(edges.num_edges)
    for point, weight in zip(x, w, strict=True):
        where = start.copy()
        where[rows, edges.direction] += point * edges.length
        components = _vector(function, where)
        tangential = np.choose(edges.direction, components)
        total += weight * tangential
    return total * edges.length


def _mapped_face_integrals(
    faces: CompositeFaces, function: Field, order: int
) -> np.ndarray:
    r"""The flux of the normal component through every mapped face.

    The face is the image of a logical rectangle; its area vector is the
    cofactor column of $\partial F/\partial\xi_a$, so the flux is
    ``B . cof_a`` integrated over the rectangle.
    """
    nodes = faces.nodes
    hierarchy = nodes.hierarchy
    ndim = nodes.ndim
    lower = np.asarray(hierarchy.lower_bound, dtype=float) + np.asarray(
        faces.lattice, dtype=float
    ) * np.asarray(nodes._spacing, dtype=float)
    extents = (
        span_rows(np.asarray(faces.span, dtype=float))
        * np.asarray(nodes._spacing, dtype=float)[None, :]
    )
    unit, weights = _tensor(order, ndim - 1)
    total = np.zeros(faces.num_faces)
    for normal in range(ndim):
        mine = np.nonzero(faces.normal == normal)[0]
        if not mine.size:
            continue
        count = mine.size
        tangential = [a for a in range(ndim) if a != normal]
        size = extents[mine]
        area = np.prod(size[:, tangential], axis=1)
        logical = np.repeat(lower[mine][:, None, :], unit.shape[0], axis=1)
        for k, axis in enumerate(tangential):
            logical[:, :, axis] += unit[None, :, k] * size[:, axis][:, None]
        flat = logical.reshape(-1, ndim)
        coordinates = tuple(flat[:, a] for a in range(ndim))
        where = np.column_stack(hierarchy.physical_points(coordinates))
        jacobian = hierarchy.map.jacobian(coordinates)  # type: ignore[union-attr]
        area_vector = _cofactor_column(np.asarray(jacobian), normal)
        components = _vector(function, where)
        flux = components[0] * area_vector[0]
        for a in range(1, ndim):
            flux = flux + components[a] * area_vector[a]
        total[mine] = area * (
            flux.reshape(count, unit.shape[0]) * weights[None, :]
        ).sum(axis=1)
    return total


def _face_integrals(faces: CompositeFaces, function: Field, order: int) -> np.ndarray:
    """The flux of the normal component through every face."""
    if faces.nodes.mapped:
        return _mapped_face_integrals(faces, function, order)
    nodes = faces.nodes
    ndim = nodes.ndim
    corner = nodes._lookup(*(faces.lattice[:, axis] for axis in range(ndim)))
    if (corner < 0).any():
        raise RuntimeError("a face corner is not a node of the composite mesh")
    lower = nodes.coordinates[corner]
    sizes = np.zeros((faces.num_faces, ndim))
    for axis in range(ndim):
        across = faces.normal != axis
        sizes[across, axis] = nodes.arm_lengths(
            corner[across], axis, span_along(faces.span, axis)[across]
        )
    unit, weights = _tensor(order, ndim - 1)
    total = np.zeros(faces.num_faces)
    for normal in range(ndim):
        mine = np.nonzero(faces.normal == normal)[0]
        if not mine.size:
            continue
        count = mine.size
        tangential = [a for a in range(ndim) if a != normal]
        size = sizes[mine]
        where = np.repeat(lower[mine][:, None, :], unit.shape[0], axis=1)
        for k, axis in enumerate(tangential):
            where[:, :, axis] += unit[None, :, k] * size[:, axis][:, None]
        components = _vector(function, where.reshape(-1, ndim))[normal]
        total[mine] = (components.reshape(count, unit.shape[0]) * weights[None, :]).sum(
            axis=1
        )
    area = np.prod(np.where(sizes == 0.0, 1.0, sizes), axis=1)
    return total * area


def _cell_points(
    centers: np.ndarray, sizes: np.ndarray, order: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauss points in every leaf cell: points ``(m q, ndim)``, the cell of each, weights."""
    unit, weights = _tensor(order, centers.shape[1])
    lower = centers - sizes / 2
    points = lower[:, None, :] + unit[None, :, :] * sizes[:, None, :]
    volume = np.prod(sizes, axis=1)
    cells = np.repeat(np.arange(volume.size), unit.shape[0])
    return (
        points.reshape(-1, centers.shape[1]),
        cells,
        (volume[:, None] * weights).reshape(-1),
    )


def _cells_of(space: Any) -> tuple[np.ndarray, np.ndarray]:
    """The centres and sizes of the leaf cells of any of the spaces."""
    if isinstance(space, CompositeCells):
        return space.centers, space.sizes
    nodes = space if isinstance(space, CompositeNodes) else space.nodes
    return nodes.cell_centers, nodes.cell_size


def _mapped_cell_integrals(
    cells: CompositeCells, function: Field, order: int
) -> np.ndarray:
    r"""The integral of a scalar over every mapped leaf cell: ``f det DF``."""
    hierarchy = cells.hierarchy
    unit, weights = _tensor(order, hierarchy.ndim)
    lower = cells.logical_lower
    span = cells.logical_span
    logical = lower[:, None, :] + span[:, None, :] * unit[None, :, :]
    count, points, ndim = logical.shape
    flat = logical.reshape(-1, ndim)
    coordinates = tuple(flat[:, a] for a in range(ndim))
    where = np.column_stack(hierarchy.physical_points(coordinates))
    determinant = hierarchy.map.det(coordinates)  # type: ignore[union-attr]
    measure = (
        determinant.reshape(count, points)
        * np.prod(span, axis=1)[:, None]
        * weights[None, :]
    )
    values = _scalar(function, where).reshape(count, points)
    return np.sum(measure * values, axis=1)


@method(
    equations={
        "nodes": r"(\Pi_0 \phi)_p = \phi(\mathbf{x}_p)",
        "edges": r"(\Pi_1 \mathbf{E})_e = \int_e \mathbf{E}\cdot\mathbf{t}\, dl",
        "faces": r"(\Pi_2 \mathbf{B})_f = \int_f \mathbf{B}\cdot\mathbf{n}\, dA",
        "cells": r"(\Pi_3 \rho)_K = \int_K \rho\, dV",
        "commuting": r"G\,\Pi_0 = \Pi_1 \nabla, \quad C\,\Pi_1 = \Pi_2 \nabla\times, \quad D\,\Pi_2 = \Pi_3 \nabla\cdot",
    },
    assumptions=(
        "Gauss–Legendre quadrature with `order` points per axis: exact for polynomials of degree below 2 order",
        "every entity, hanging ones included, gets its own integral; `T @ values` gives the conforming field",
        "Cartesian measure: the degrees of freedom do not depend on the metric",
    ),
    references=(
        "[Arnold, Falk and Winther, Acta Numer. 15, 1 (2006)](https://doi.org/10.1017/S0962492906210018)",
        "[Bossavit, IEE Proc. A 135, 493 (1988)](https://doi.org/10.1049/ip-a-1.1988.0077)",
    ),
)
def interpolate(space: Space, function: Field, *, order: int = 4) -> np.ndarray:
    """The degrees of freedom of ``function`` in ``space``: the de Rham interpolant.

    ``function(x, y[, z])`` takes arrays of coordinates and returns a scalar
    (nodes, cells) or one component per axis (edges, faces). On nodes the
    values at the nodes, on edges the line integrals of the tangential
    component, on faces the fluxes (in 2D through the cell sides, normal to
    their axis), on cells the integrals over the leaf cells, in the order of
    the space's entities.
    """
    _space_kind(space)
    if isinstance(space, CompositeNodes):
        return _scalar(function, space.coordinates).copy()
    if isinstance(space, CompositeEdges):
        return _edge_integrals(space, function, order)
    if isinstance(space, CompositeFaces):
        return _face_integrals(space, function, order)
    if isinstance(space, CompositeCells) and space.mapped:
        return _mapped_cell_integrals(space, function, order)
    points, cells, weights = _cell_points(space.centers, space.sizes, order)
    return np.bincount(
        cells, weights * _scalar(function, points), minlength=space.num_cells
    )


# The L2 projection ----------------------------------------------------------------#
def _ring_weights(
    space: Any, points: np.ndarray, weights: np.ndarray, metric: str
) -> np.ndarray:
    """Quadrature weights with ``2 pi r`` for the cylindrical metric."""
    hierarchy = (
        space.hierarchy
        if isinstance(space, CompositeNodes | CompositeCells)
        else space.nodes.hierarchy
    )
    if not cylindrical(hierarchy, metric):
        return weights
    return weights * 2.0 * np.pi * points[:, 0]


def _solve_mass(system: sparse.csc_matrix, load: np.ndarray) -> np.ndarray:
    """Solve the symmetric positive definite mass system ``system u = load``.

    A Jacobi-preconditioned conjugate gradient solve converges in a few tens of
    iterations for the mass matrices of the spaces; the sparse LU is the
    fallback. ``load`` is one-dimensional, as the projection load is.
    """
    size = int(np.shape(system)[0])
    if not size:
        return np.zeros(0)
    right_hand_side = np.asarray(load)
    diagonal = system.diagonal()
    if not (np.isfinite(diagonal).all() and (diagonal > 0.0).all()):
        return np.atleast_1d(scipy.sparse.linalg.spsolve(system, right_hand_side))
    norm = float(np.sqrt(np.vdot(right_hand_side, right_hand_side).real))
    if norm == 0.0:
        return np.zeros_like(right_hand_side, dtype=np.result_type(system, load))
    inverse = 1.0 / diagonal
    solution = np.zeros_like(
        right_hand_side, dtype=np.result_type(system, right_hand_side)
    )
    residual = right_hand_side.astype(solution.dtype, copy=True)
    preconditioned = residual * inverse
    direction = preconditioned.copy()
    scalar = np.vdot(residual, preconditioned)
    target = 1.0e-15 * norm
    maxiter = max(100, min(5000, size))
    converged = False
    for _ in range(maxiter):
        image = system @ direction
        curvature = np.vdot(direction, image)
        if not np.isfinite(curvature) or curvature <= 0.0:
            break
        step = scalar / curvature
        solution += step * direction
        residual -= step * image
        if np.sqrt(np.vdot(residual, residual).real) <= target:
            converged = True
            break
        preconditioned = residual * inverse
        updated = np.vdot(residual, preconditioned)
        if scalar == 0.0 or not np.isfinite(updated):
            break
        direction = preconditioned + (updated / scalar) * direction
        scalar = updated
    if not converged or not np.isfinite(solution).all():
        return np.atleast_1d(scipy.sparse.linalg.spsolve(system, right_hand_side))
    return solution


@method(
    equations={
        "projection": r"\big(P^\top M P\big)\,u = P^\top b, \qquad b_i = \int \mathbf{f}\cdot\boldsymbol{\Lambda}_i\, d\mu, \qquad \Pi^{L^2} \mathbf{f} = P u",
        "conforming": r"P = T_{:, \mathrm{free}}: \text{ the hanging entities constrained}",
    },
    assumptions=(
        "the load by Gauss quadrature in every leaf cell, `order` points per axis; the measure the plane's, the rings' ($2\\pi r\\,dr\\,dz$), or the map's ($\\det DF$ with its metric weights)",
        "the consistent mass reproduces a field of the space; the lumped one gives the diagonal (finite-difference) approximation",
    ),
)
def project(
    space: Space,
    function: Field,
    *,
    lumped: bool = False,
    metric: str = "cartesian",
    order: int = 4,
) -> np.ndarray:
    """The L² projection of ``function`` onto ``space``, hanging entities filled.

    ``function`` as for `interpolate`. Solves the mass system of the space
    (``lumped`` or consistent, ``metric`` ``"cartesian"`` or ``"cylindrical"``)
    on the entities that do not hang and fills the hanging ones (``T``).
    On a mapped hierarchy the load and the mass carry the map's Jacobian and
    metric weights; the mapped mass uses three points per axis, so pass
    ``order=3`` to reproduce a field of the space exactly there. The lumped
    ring mass is refused on a mesh that touches the axis, where the vertex
    quadrature of ``2 pi r`` vanishes. On cells, the mean of the field over
    every leaf cell times its volume, in the metric's measure.
    """
    _space_kind(space)
    hierarchy = (
        space.hierarchy
        if isinstance(space, CompositeNodes | CompositeCells)
        else space.nodes.hierarchy
    )
    if _is_mapped(space):
        if isinstance(space, CompositeCells):
            cylindrical(hierarchy, metric)
            return _mapped_cell_integrals(space, function, order)
        load = _mapped_load(space, function, metric, order)
    else:
        from patchwork.spaces.mass import require_unmapped

        require_unmapped(space, "the L2 projection")
        if (
            lumped
            and not isinstance(space, CompositeCells)
            and cylindrical(hierarchy, metric)
            and hierarchy.on_axis
        ):
            raise ValueError(
                "the lumped ring mass gives the entities on the axis no mass (2 pi r = 0 "
                "there): project with lumped=False on a mesh that touches the axis"
            )
        centers, sizes = _cells_of(space)
        points, cells, weights = _cell_points(centers, sizes, order)
        weights = _ring_weights(space, points, weights, metric)
        if isinstance(space, CompositeCells):
            measure = np.bincount(cells, weights, minlength=space.num_cells)
            integral = np.bincount(
                cells, weights * _scalar(function, points), minlength=measure.size
            )
            return integral / measure * np.prod(sizes, axis=1)
        if isinstance(space, CompositeNodes):
            load = space.evaluation(points.T).T @ (weights * _scalar(function, points))
        else:
            components = _vector(function, points)
            load = sum(
                matrix.T @ (weights * part)
                for matrix, part in zip(
                    space.evaluation(points.T), components, strict=True
                )
            )
    mass = space.mass(lumped=lumped, metric=metric)
    reduction = sparse.csr_matrix(space.reduction)
    free = np.nonzero(~np.asarray(space.hanging))[0]
    conforming = sparse.csr_matrix(reduction[:, free])
    system = sparse.csc_matrix(conforming.T @ mass @ conforming)
    solution = _solve_mass(system, conforming.T @ load)
    return conforming @ solution
