r"""Bodies in a mesh of any shape: the values inside them, extrapolated through the surface.

Next to a body the equation of a node outside reaches nodes inside it. The
Shortley-Weller stencils of `NodalPoisson` replace such rows, which needs a
Cartesian mesh. Here the rows stay those of the finite elements and the nodes
inside get *ghost* values. A ghost $g$ is mirrored across the nearest point
$\mathbf{s}$ of the surface, which has the potential $U$:

$$
\phi_g = 2U - \phi_h(2\mathbf{s} - \mathbf{x}_g),
$$

with $\phi_h$ the interpolant of the mesh at the image. This is second-order accurate at
the surface, and no factor exceeds two, however close the surface is to a node. The line from
$g$ to a node outside would do for an isotropic operator, but its factor is unbounded where
the surface comes close to that node, and with a strongly anisotropic coefficient a mirror
that is not along the normal is unstable.

The matrix is not symmetric. With a strong anisotropy it alone is nearly singular for a few percent of
the places of a surface (from a ratio of about $10^4$): its smallest singular value is there up to 80 times
smaller than elsewhere, and the error, up to 100 times larger, is that singular vector. So a
tensor coefficient adds a penalty (`CutEdges`, as in Nitsche's method) for the misfit at the
surface. Over the edges $e$ of the cells $K$ that it crosses, at the fraction $\theta$ from the node $p$
outside to the ghost $g$,

$$
\sum_{K, e} \frac{\beta\, |K|\, (\mathbf{n}\cdot\mathsf{K}\mathbf{n} - k_\perp)}{2^{d-1} h_n^2}\,
\big((1-\theta)\,\phi_p + \theta\,\phi_g - U\big)\,\big((1-\theta)\, v_p + \theta\, v_g\big),
$$

with the normal $\mathbf{n}$, the cell's extent $h_n$ along it, the smallest eigenvalue $k_\perp$ of
$\mathsf{K}$ and $\beta = 5$. The misfit of a smooth potential is of second order, so the scheme stays so, and an isotropic
coefficient has no penalty. At a ratio of $10^6$, for 200 random places of a circle and 48 to 144 cells, the
largest error was 1.8 times that of the mesh without a body in a tokamak mesh and 1.5 times in a Cartesian
one. This is measured, not proven: the symmetric part of the matrix is not definite for every place in the tokamak mesh.
A gap of one or two cells between bodies is not resolved: at such ratios the potential there can exceed the
bodies' several times.

Only where there is no image (outside the domain, in a gap narrower than a cell) the ghost takes
the line from the node $p$ that shares a cell with it, crossed at the fraction $\theta$ from $p$,
at least one half: with a larger factor than one the centered scheme is not definite.

$$
\phi_g = U + \frac{1-\theta}{\theta}\,(U - \phi_p).
$$
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import KDTree

from patchwork.spaces.boundaries import (
    EmbeddedDirichlet,
    _surface_crossing,
    _surface_normals,
)
from patchwork.spaces.leaves import span_rows
from patchwork.spaces.mass import corner_bits, smallest_eigenvalue
from patchwork.spaces.moves import any_corner, columns_of, rows_with

#: Which of the points ``(ndim, k)`` a body contains.
Inside = Callable[[np.ndarray], Any]

#: The factor of the penalty of `CutEdges`. The error hardly depends on it between 1 and 20.
PENALTY = 5.0


def _cell_sides(nodes: Any, cells: np.ndarray) -> np.ndarray:
    """The vectors along the axes of each cell, ``(k, axis, component)``: at the centre on a map."""
    if not nodes.mapped:
        return nodes.cell_size[cells][:, :, None] * np.eye(nodes.ndim)
    span = nodes.logical_span[cells]
    centers = nodes.logical_lower[cells] + 0.5 * span
    jacobian = np.asarray(nodes.hierarchy.map.jacobian(tuple(centers.T)))
    return np.moveaxis(jacobian, 2, 0).swapaxes(1, 2) * span[:, :, None]


@dataclass(frozen=True)
class CutEdges:
    """The edges of the cells that a surface crosses, from a node outside to a ghost.

    Attributes:
        values: ``(m, n)``: the linear interpolant at the crossing, from all node values.
        body: The body of each edge, ``(m,)``.
        normal: The surface's unit normal near each crossing, ``(ndim, m)``.
        edge: The edge of every pair of an edge and a cell around it.
        cell: The leaf cell of every such pair.
    """

    values: sparse.csr_matrix
    body: np.ndarray
    normal: np.ndarray
    edge: np.ndarray
    cell: np.ndarray

    def penalty(self, nodes: Any, tensor: np.ndarray) -> np.ndarray:
        r"""The weight ``(m,)`` of each edge's squared misfit, ``tensor`` ``(cells, d, d)`` the coefficient.

        Of every cell around it `PENALTY` times $|K| (k_n - k_\perp) / (2^{d-1} h_n^2)$, with
        $k_n = \mathbf{n}\cdot\mathsf{K}\mathbf{n}$, $k_\perp$ the smallest eigenvalue and $h_n$ the
        cell's extent along the normal: zero for an isotropic coefficient.
        """
        cells, inverse = np.unique(self.cell, return_inverse=True)
        sides = _cell_sides(nodes, cells)
        volume = np.abs(np.linalg.det(sides))
        normal = self.normal[:, self.edge].T
        extent = np.einsum("pad,pd->pa", sides[inverse], normal)
        cell_tensor = tensor[cells]
        through = np.einsum("pd,pde,pe->p", normal, cell_tensor[inverse], normal)
        smallest = smallest_eigenvalue(cell_tensor)[inverse]
        # round-off is no anisotropy
        through = np.where(
            through > (1.0 + 1.0e-12) * smallest, through - smallest, 0.0
        )
        weight = volume[inverse] * through / (extent**2).sum(axis=1)
        share = PENALTY / 2 ** (nodes.ndim - 1)
        return share * np.bincount(self.edge, weights=weight, minlength=self.body.size)


def _corner_points(nodes: Any, cells: np.ndarray, corner: np.ndarray) -> np.ndarray:
    """The physical points ``(ndim, k)`` of one corner of each cell, of the cell's own side.

    Not the coordinates of the node, which has one place: across a periodic face
    the edge of a cell would be the long way round.
    """
    bits = corner_bits(nodes.ndim)[corner]
    if nodes.mapped:
        logical = nodes.logical_lower[cells] + bits * nodes.logical_span[cells]
        return np.stack(nodes.hierarchy.map.physical(tuple(logical.T)))
    return (nodes.cell_centers[cells] + (bits - 0.5) * nodes.cell_size[cells]).T


def _pairs(
    nodes: Any, cells: np.ndarray, outside: np.ndarray, ghost: np.ndarray
) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    """The nodes outside and the ghosts that share a cell, along its edges and across it.

    Returns both nodes of every pair and their points ``(ndim, k)``; then the pair and the
    cell of every edge of a cell between two such nodes.
    """
    bits = corner_bits(nodes.ndim)
    corners = nodes.cell_corners[cells]
    found = []
    for a in range(len(bits)):
        for b in range(len(bits)):
            mine = np.flatnonzero(outside[corners[:, a]] & ghost[corners[:, b]])
            found.append((cells[mine], np.full(mine.size, a), np.full(mine.size, b)))
    cell, first, second = (np.concatenate(part) for part in zip(*found, strict=True))
    out, into = nodes.cell_corners[cell, first], nodes.cell_corners[cell, second]
    # the cells around an edge name it once each
    _, once, pair = np.unique(
        np.stack((into, out)), axis=1, return_index=True, return_inverse=True
    )
    along = np.flatnonzero(np.abs(bits[first] - bits[second]).sum(axis=1) == 1)
    edge, edge_cell = np.asarray(pair).reshape(-1)[along], cell[along]
    cell, first, second = cell[once], first[once], second[once]
    pairs = (
        out[once],
        into[once],
        _corner_points(nodes, cell, first),
        _corner_points(nodes, cell, second),
    )
    return pairs, edge, edge_cell


def _domain(nodes: Any) -> Callable[[np.ndarray], np.ndarray]:
    """What moves points into the domain, where a body's ``inside`` is defined.

    Whole periods along periodic axes; a point beyond a wall goes to the wall, so that a
    body that reaches the wall goes on behind it.
    """
    hierarchy = nodes.hierarchy

    def limited(points: np.ndarray) -> np.ndarray:
        points = np.array(points)
        for axis, (lower, upper) in enumerate(hierarchy.bounds):
            if not hierarchy.periodic[axis]:
                np.clip(points[axis], lower, upper, out=points[axis])
        return points

    def into(points: np.ndarray) -> np.ndarray:
        if not nodes.mapped:
            return limited(hierarchy.wrapped(points))
        logical = limited(np.stack(hierarchy.logical_points(tuple(points))))
        found = np.stack(hierarchy.physical_points(tuple(logical)))
        # the others keep their place to the last bit
        size = 1.0e-9 * np.abs(points).max(initial=0.0)
        moved = np.abs(found - points).max(axis=0) > size
        return np.where(moved, found, points)

    return into


def _near_the_edge(nodes: Any, cells: np.ndarray) -> np.ndarray:
    """The nodes (a mask) whose lines, normals and images may leave the domain."""
    corners = nodes.cell_corners[cells]
    spans = nodes.cell_span[cells]
    span = np.zeros((nodes.num_nodes, *spans.shape[1:]), dtype=np.int64)
    np.maximum.at(span, corners.ravel(), np.repeat(spans, corners.shape[1], axis=0))
    reach = 3 * span_rows(span)
    end = np.asarray(nodes._cells)
    return ((nodes.lattice < reach) | (nodes.lattice > end - reach)).any(axis=1)


def _crossing(
    body: EmbeddedDirichlet, inside: Inside, start: np.ndarray, end: np.ndarray
) -> np.ndarray:
    """The fraction of each line from ``start`` outside to ``end`` inside at the surface."""
    if body.fraction is not None:
        return np.asarray(body.fraction(start, end), dtype=float)
    return _surface_crossing(inside, start, end - start)


def _nearest(
    body: EmbeddedDirichlet,
    inside: Inside,
    points: np.ndarray,
    surface: np.ndarray,
    length: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The surface point nearest to each point in the body, from a guess ``surface``; its normal.

    Twice from the point along the normal at the last guess, up to 1.5 times as
    far; a guess is kept where that does not leave the body or there is no normal.
    ``length`` is that of the cells at each point: the probes for the normal are
    never smaller than a small part of it, also for a point on the surface. The normal
    is NaN where there is none.
    """
    surface = surface.copy()
    normal = np.full_like(surface, np.nan)
    for _ in range(2):
        depth = np.linalg.norm(surface - points, axis=0)
        size = np.maximum(depth, 1.0e-3 * length)
        normal = _surface_normals(inside, surface, 0.25 * size, required=False)
        there = np.flatnonzero(np.isfinite(normal).all(axis=0))
        beyond = points[:, there] + 1.5 * size[there] * normal[:, there]
        leaves = ~np.asarray(inside(beyond), dtype=bool)
        there, start = there[leaves], beyond[:, leaves]
        if there.size:
            end = points[:, there]
            found = start + _crossing(body, inside, start, end) * (end - start)
            nearer = np.linalg.norm(found - end, axis=0) <= size[there]
            surface[:, there[nearer]] = found[:, nearer]
    return surface, normal


def _inverse(matrix: sparse.csc_matrix, block: int = 256) -> sparse.csr_matrix:
    """The inverse without its entries below 1e-14: they fall off along the surface."""
    size = int(np.shape(matrix)[0])
    factors = splu(matrix)
    columns = []
    for start in range(0, size, block):
        unit = np.zeros((size, min(block, size - start)))
        unit[start + np.arange(unit.shape[1]), np.arange(unit.shape[1])] = 1.0
        found = factors.solve(unit)
        columns.append(sparse.csc_matrix(np.where(np.abs(found) > 1.0e-14, found, 0.0)))
    return sparse.csr_matrix(sparse.hstack(columns))


def ghost_extension(
    nodes: Any,
    owner: np.ndarray,
    bodies: Sequence[EmbeddedDirichlet],
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, CutEdges | None]:
    r"""The node values that the cells next to the bodies see, from those of the nodes outside.

    Parameters
    ----------
    nodes : CompositeNodes
        The nodes of the hierarchy, Cartesian or mapped.
    owner : numpy.ndarray
        The body that every node is inside of, -1 outside all.
    bodies : sequence of EmbeddedDirichlet
        The bodies.

    Returns:
    -------
    extension : scipy.sparse.csr_matrix
        ``(n, n)``: `CompositeNodes.reduction` with the ghosts' share of the nodes outside.
    walls : scipy.sparse.csr_matrix
        ``(n, len(bodies))``: the share of the bodies' potentials.
    cut : CutEdges or None
        The edges through the surfaces, ``None`` without ghosts.
    """
    n = nodes.num_nodes
    reduction = sparse.csr_matrix(nodes.reduction)
    corners = nodes.cell_corners
    solid, hanging = owner >= 0, nodes.hanging
    outside = ~solid
    # the rows that enter an equation: also of a node in a body that hangs from one outside
    active = outside | (hanging & rows_with(reduction, outside & ~hanging))
    cells = np.flatnonzero(
        any_corner(active, corners) & any_corner(solid | hanging, corners)
    )
    touched = np.zeros(n, dtype=bool)
    touched[corners[cells]] = True
    needed = np.zeros(n, dtype=bool)
    needed[columns_of(reduction, touched)] = True
    ghost = needed & solid & ~hanging
    ghosts = np.flatnonzero(ghost)
    everywhere = np.flatnonzero(any_corner(ghost, corners))

    if not ghosts.size:
        return reduction, sparse.csr_matrix((n, len(bodies))), None
    pairs, edge_pair, edge_cell = _pairs(nodes, everywhere, outside, ghost)
    parts = [pairs]
    left = ghost.copy()
    left[parts[0][1]] = False
    if left.any():
        # only a hanging node needs it: from the nearest node outside
        rest, candidates = np.flatnonzero(left), np.flatnonzero(outside)
        _, nearest = KDTree(nodes.coordinates[candidates]).query(
            nodes.coordinates[rest]
        )
        near = candidates[np.asarray(nearest)]
        parts.append((near, rest, nodes.coordinates[near].T, nodes.coordinates[rest].T))
    out, into, start, end = (
        np.concatenate(part, axis=-1) for part in zip(*parts, strict=True)
    )
    fraction = np.ones(out.size)
    # near the edge of the domain a body is asked about points moved into it: on a map
    # that costs an inversion, so only there
    into_domain, edge = _domain(nodes), _near_the_edge(nodes, everywhere)
    asked: list[tuple[int, EmbeddedDirichlet, bool, Inside]] = []
    for number, body in enumerate(bodies):
        asked.append((number, body, False, body.inside))
        asked.append((number, body, True, lambda x, b=body: b.inside(into_domain(x))))
    for number, body, at_edge, inside in asked:
        mine = (owner[into] == number) & (edge[into] == at_edge)
        if mine.any():
            fraction[mine] = _crossing(body, inside, start[:, mine], end[:, mine])

    pair_out, pair_into, pair_fraction = out, into, fraction
    # of every ghost the line with the nearest surface point
    depth = (1.0 - fraction) * np.linalg.norm(end - start, axis=0)
    order = np.lexsort((depth, into))
    _, first = np.unique(into[order], return_index=True)
    best = order[first]  # in the order of `ghosts`
    out, fraction, start, end = out[best], fraction[best], start[:, best], end[:, best]
    surface = start + fraction * (end - start)
    length = np.linalg.norm(end - start, axis=0)
    normal = np.full_like(surface, np.nan)
    for number, body, at_edge, inside in asked:
        mine = (owner[ghosts] == number) & (edge[ghosts] == at_edge)
        if mine.any():
            surface[:, mine], normal[:, mine] = _nearest(
                body, inside, end[:, mine], surface[:, mine], length[mine]
            )
    normal = np.where(np.isfinite(normal).all(axis=0), normal, (start - end) / length)
    image = 2.0 * surface - end
    interpolant = sparse.csr_matrix(nodes.evaluation(image))
    mirrored = np.diff(interpolant.indptr) > 0
    for _, _, at_edge, inside in asked:  # a gap narrower than a cell
        mine = mirrored & (edge[ghosts] == at_edge)
        if mine.any():
            mirrored[mine] = ~np.asarray(inside(image[:, mine]), dtype=bool)
    fraction = np.maximum(fraction, 0.5)
    share = np.where(mirrored, 0.0, (1.0 - fraction) / fraction)
    count = np.arange(ghosts.size)
    size = (ghosts.size, n)
    # ghosts = `of_nodes` (all values) + `of_walls` (potentials)
    of_nodes = -(
        sparse.diags(mirrored.astype(float)) @ interpolant
        + sparse.csr_matrix((share, (count, out)), shape=size)
    )
    of_walls = sparse.csr_matrix(
        (np.where(mirrored, 2.0, 1.0 + share), (count, owner[ghosts])),
        shape=(ghosts.size, len(bodies)),
    )
    # a node outside may hang from a ghost, an image lie next to one: those are solved
    # for together
    of_nodes = sparse.csr_matrix(of_nodes @ reduction)
    among = sparse.csr_matrix(of_nodes[:, ghosts])
    among.eliminate_zeros()
    keep = sparse.diags((~ghost).astype(float))
    of_nodes = sparse.csr_matrix(of_nodes @ keep)
    coupled = np.flatnonzero(np.diff(among.indptr))
    if coupled.size:
        # x = r + B x with only the rows `coupled` of B:
        # x_c = (1 - B_cc)^-1 (r_c + B_co r_o)
        system = sparse.identity(coupled.size) - among[coupled][:, coupled]
        inverse = _inverse(sparse.csc_matrix(system))
        place = sparse.csr_matrix(
            (np.ones(coupled.size), (coupled, np.arange(coupled.size))),
            shape=(ghosts.size, coupled.size),
        )
        others = np.ones(ghosts.size)
        others[coupled] = 0.0
        solve = sparse.diags(others) + place @ inverse @ (
            place.T + among[coupled] @ sparse.diags(others)
        )
        of_nodes = sparse.csr_matrix(solve @ of_nodes)
        of_walls = sparse.csr_matrix(solve @ of_walls)
    put = sparse.csr_matrix(
        (np.ones(ghosts.size), (ghosts, np.arange(ghosts.size))), shape=(n, ghosts.size)
    )
    extension = reduction @ (keep + put @ of_nodes)

    used, edge = np.unique(edge_pair, return_inverse=True)
    count, theta = np.arange(used.size), pair_fraction[used]
    first, second = pair_out[used], pair_into[used]
    values = sparse.csr_matrix(
        (
            np.concatenate((1.0 - theta, theta)),
            (np.tile(count, 2), np.concatenate((first, second))),
        ),
        shape=(used.size, n),
    )
    cut = CutEdges(
        values=values,
        body=owner[second],
        normal=normal[:, np.searchsorted(ghosts, second)],
        edge=edge,
        cell=edge_cell,
    )
    return (
        sparse.csr_matrix(extension),
        sparse.csr_matrix(reduction @ put @ of_walls),
        cut,
    )
