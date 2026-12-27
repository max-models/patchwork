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
that is not along the normal is unstable. Along the normal, at a ratio of $10^3$ the error in a
tokamak mesh is that without a body for any place of the surface; at $10^6$ single places have up
to three times that error. Only where there is no image (outside the
domain, in a gap narrower than a cell) the ghost takes the line from the node $p$ that
shares a cell with it, crossed at the fraction $\theta$ from $p$:

$$
\phi_g = U + \frac{1-\theta}{\theta}\,(U - \phi_p).
$$
"""

from __future__ import annotations

from collections.abc import Sequence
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
from patchwork.spaces.mass import corner_bits
from patchwork.spaces.moves import any_corner, columns_of, rows_with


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The nodes outside and the ghosts that share a cell, along its edges and across it.

    Returns both nodes of every pair and their points ``(ndim, k)``.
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
    _, once = np.unique(np.stack((into, out)), axis=1, return_index=True)
    cell, first, second = cell[once], first[once], second[once]
    return (
        out[once],
        into[once],
        _corner_points(nodes, cell, first),
        _corner_points(nodes, cell, second),
    )


def _crossing(
    body: EmbeddedDirichlet, start: np.ndarray, end: np.ndarray
) -> np.ndarray:
    """The fraction of each line from ``start`` outside to ``end`` inside at the surface."""
    if body.fraction is not None:
        return np.asarray(body.fraction(start, end), dtype=float)
    return _surface_crossing(body.inside, start, end - start)


def _nearest(
    body: EmbeddedDirichlet, points: np.ndarray, surface: np.ndarray
) -> np.ndarray:
    """The surface point nearest to each point in the body, from a guess ``surface``.

    Twice from the point along the normal at the last guess, up to 1.5 times as
    far; a guess is kept where that does not leave the body.
    """
    surface = surface.copy()
    for _ in range(2):
        depth = np.linalg.norm(surface - points, axis=0)
        size = np.maximum(depth, 1.0e-6 * depth.max(initial=0.0))
        normal = _surface_normals(body.inside, surface, 0.25 * size, lambda x: x)
        beyond = points + 1.5 * size * normal
        leaves = ~np.asarray(body.inside(beyond), dtype=bool)
        start, end = beyond[:, leaves], points[:, leaves]
        if leaves.any():
            found = start + _crossing(body, start, end) * (end - start)
            nearer = np.linalg.norm(found - end, axis=0) <= size[leaves]
            place = np.flatnonzero(leaves)[nearer]
            surface[:, place] = found[:, nearer]
    return surface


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
    min_fraction: float,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    r"""The node values that the cells next to the bodies see, from those of the nodes outside.

    Parameters
    ----------
    nodes : CompositeNodes
        The nodes of the hierarchy, Cartesian or mapped.
    owner : numpy.ndarray
        The body that every node is inside of, -1 outside all.
    bodies : sequence of EmbeddedDirichlet
        The bodies.
    min_fraction : float
        The smallest $\theta$ where there is no image: a closer surface is moved away.

    Returns:
    -------
    extension : scipy.sparse.csr_matrix
        ``(n, n)``: `CompositeNodes.reduction` with the ghosts' share of the nodes outside.
    walls : scipy.sparse.csr_matrix
        ``(n, len(bodies))``: the share of the bodies' potentials.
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
        return reduction, sparse.csr_matrix((n, len(bodies)))
    parts = [_pairs(nodes, everywhere, outside, ghost)]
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
    for number, body in enumerate(bodies):
        mine = owner[into] == number
        if mine.any():
            fraction[mine] = _crossing(body, start[:, mine], end[:, mine])

    # of every ghost the line with the nearest surface point
    depth = (1.0 - fraction) * np.linalg.norm(end - start, axis=0)
    order = np.lexsort((depth, into))
    _, first = np.unique(into[order], return_index=True)
    best = order[first]  # in the order of `ghosts`
    out, fraction, start, end = out[best], fraction[best], start[:, best], end[:, best]
    surface = start + fraction * (end - start)
    for number, body in enumerate(bodies):
        mine = owner[ghosts] == number
        if mine.any():
            surface[:, mine] = _nearest(body, end[:, mine], surface[:, mine])
    image = 2.0 * surface - end
    interpolant = sparse.csr_matrix(nodes.evaluation(image))
    mirrored = np.diff(interpolant.indptr) > 0
    for body in bodies:  # a gap narrower than a cell
        mirrored &= ~np.asarray(body.inside(image), dtype=bool)
    fraction = np.maximum(fraction, min_fraction)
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
    return sparse.csr_matrix(extension), sparse.csr_matrix(reduction @ put @ of_walls)
