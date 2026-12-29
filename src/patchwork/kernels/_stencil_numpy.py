"""The levels of the matrix-free nodal multigrid: the NumPy side of ``stencil_levels.hpp``.

The arrays of `patchwork.solvers.stencil_multigrid.StencilLevels`, which the kernels
``stencil_apply``, ``stencil_cycle`` and ``stencil_cg`` take first and in this order. All
levels are in one list, the coarsest first, and so are their patches; a mesh of two axes has a
first axis of one node.

``levels`` ``(L, 8)``
    Begin and end of a level's patches, links, zeros and transfers.
``patches`` ``(P, 15)``
    The lower corner and the cells of a patch along three axes, the number of its first node,
    and the begin and end of its runs, its runs without the refined cells, its irregular nodes
    and its irregular nodes without the refined cells.
``coefs`` ``(L, 3)``
    The conductance of an edge with leaf cells all around, per axis.
``systems`` ``(S, 5)``
    The operators of the multigrid, the finest first: their first and last level, the begin of
    their vectors and of their part of ``inverse``, and the number of their nodes.
``segments`` ``(., 2)``
    Runs of nodes along the last axis with leaf cells of their patch all around: the first
    node and their number.
``nodes``, ``counts``
    The other nodes, and the number of leaf cells of the patch around their edges: four bits
    for the lower and the upper one of each axis.
``link_nodes``, ``link_starts``, ``link_sources``
    Nodes whose value is the mean of other nodes: the copies of a node and the hanging nodes.
``zeros``
    The nodes with a prescribed value.
``transfers`` ``(., 8)``
    A patch, one of the level below, and the lower and upper bounds of the nodes that take
    their correction from it.
``inverse``
    One over the diagonal of each system at its irregular nodes, zero off the unknowns.
``reaction``
    The weight of the reaction at every node of every system; empty without one.
``threads``
    The OpenMP threads of the C++ versions, not used here.
"""

from __future__ import annotations

import numpy as np

#: The number of arguments that describe the mesh.
NUM_ARGUMENTS = 15


def expanded(begin: np.ndarray, count: np.ndarray) -> np.ndarray:
    """The numbers ``begin[i], ..., begin[i] + count[i] - 1`` of all runs."""
    count = np.asarray(count, dtype=np.int64)
    total = int(count.sum())
    if not total:
        return np.zeros(0, dtype=np.int64)
    ends = np.cumsum(count)
    return np.arange(total) + np.repeat(np.asarray(begin) - (ends - count), count)


class System:
    """One operator of the multigrid on vectors indexed by node (minus ``first``)."""

    @staticmethod
    def _strides(row: np.ndarray) -> tuple[int, int, int]:
        return int((row[4] + 1) * (row[5] + 1)), int(row[5] + 1), 1

    def __init__(self, arguments: tuple, number: int) -> None:
        """Collect the node numbers of the system from the arrays of the mesh."""
        (
            self.levels, patches, coefs, systems, segments, nodes, counts,
            self.link_nodes, self.link_starts, self.link_sources,
            self.zeros, self.transfers, inverse, reaction, _,
        ) = arguments  # fmt: skip
        self.patches = patches
        self.lo, self.hi, self.begin, places, self.size = (
            int(value) for value in systems[number]
        )
        self.end = self.begin + self.size
        self.first = int(patches[self.levels[self.lo, 0], 6])
        self.three = bool(coefs[self.lo, 0] != 0.0)
        self.reaction = (
            reaction[self.begin : self.end]
            if reaction.shape[0]
            else np.zeros(self.size)
        )
        runs, spots, edges = [], [], []
        #: One entry per level: its regular and irregular nodes.
        self.live: list[np.ndarray] = []
        share = 0.25 if self.three else 0.5
        for level in range(self.lo, self.hi + 1):
            shift = 0 if level == self.hi else 2
            live = [np.zeros(0, dtype=np.int64)]
            for p in range(self.levels[level, 0], self.levels[level, 1]):
                row = patches[p]
                strides = self._strides(row)
                part = slice(row[7 + shift], row[8 + shift])
                run = expanded(segments[part, 0], segments[part, 1]) - self.first
                part = slice(row[11 + shift], row[12 + shift])
                spot = nodes[part].astype(np.int64) - self.first
                runs.append((run, strides, coefs[level]))
                spots.append(spot)
                for axis in range(3):
                    for side, step in enumerate((-strides[axis], strides[axis])):
                        count = (counts[part] >> (8 * axis + 4 * side)) & 15
                        on = np.flatnonzero(count)
                        edges.append(
                            (spot[on], step, share * coefs[level, axis] * count[on])
                        )
                live += [run, spot]
            self.live.append(np.concatenate(live))
        self.runs, self.edges = runs, edges
        self.spots = np.concatenate(spots)
        self.places = slice(places, places + self.spots.size)
        self.inverse = inverse

    def _links(self, level: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The linked nodes of a level, their sources and the number of these per link."""
        begin, end = self.levels[level, 2:4]
        starts = self.link_starts[begin : end + 1].astype(np.int64)
        return (
            self.link_nodes[begin:end].astype(np.int64) - self.first,
            self.link_sources[starts[0] : starts[-1]].astype(np.int64) - self.first,
            np.diff(starts),
        )

    def fill(self, x: np.ndarray) -> None:
        """Set the linked nodes of ``x`` from their sources, the coarsest level first."""
        for level in range(self.lo, self.hi + 1):
            nodes, sources, count = self._links(level)
            if nodes.size:
                starts = np.cumsum(count) - count
                x[nodes] = np.add.reduceat(x[sources], starts) / count

    def reduce(self, x: np.ndarray) -> None:
        """Add the linked nodes of ``x`` to their sources, the transpose of `fill`."""
        for level in range(self.hi, self.lo - 1, -1):
            nodes, sources, count = self._links(level)
            share = np.repeat(x[nodes] / count, count).astype(x.dtype)
            x[nodes] = 0.0
            np.add.at(x, sources, share)
        for level in range(self.lo, self.hi + 1):
            begin, end = self.levels[level, 4:6]
            x[self.zeros[begin:end] - self.first] = 0.0

    def image(self, x: np.ndarray, out: np.ndarray) -> None:
        """Set ``out`` to the operator on ``x`` at the live nodes; fills the links of ``x``."""
        self.fill(x)
        rest = np.zeros(self.size, dtype=x.dtype)
        self.irregular(x, rest)
        self.reduce(rest)
        out[self.spots] = rest[self.spots]
        for nodes, strides, coefs in self.runs:
            total = (2.0 * coefs.sum() + self.reaction[nodes]) * x[nodes]
            for step, coef in zip(strides, coefs, strict=True):
                if coef:
                    total -= coef * (x[nodes - step] + x[nodes + step])
            out[nodes] = total

    def irregular(self, x: np.ndarray | None, out: np.ndarray) -> None:
        """Set ``out`` at the irregular nodes to their patch's share of the operator on ``x``.

        Without ``x`` the sum of the conductances around the node and its reaction.
        """
        total = np.zeros(self.size)
        for nodes, step, coef in self.edges:
            total[nodes] += coef if x is None else coef * (x[nodes] - x[nodes + step])
        values = self.reaction[self.spots]
        out[self.spots] = total[self.spots] + (
            values if x is None else values * x[self.spots]
        )

    def inverse_diagonal(self) -> np.ndarray:
        """One over the diagonal at every node, zero off the unknowns."""
        result = np.zeros(self.size)
        for nodes, _, coefs in self.runs:
            result[nodes] = 1.0 / (2.0 * coefs.sum() + self.reaction[nodes])
        result[self.spots] = self.inverse[self.places]
        return result

    def interpolation(self) -> list[tuple[np.ndarray, list[np.ndarray]]]:
        """The nodes of the finest patches and eight nodes of the level below for each.

        The value at a node is the mean of the eight, which are not distinct for a node on a
        coarse node, edge or face.
        """
        result = []
        for row in self.transfers[slice(*self.levels[self.hi, 6:8])]:
            fine, coarse = self.patches[row[0]], self.patches[row[1]]
            nodes = np.full((1, 1, 1), fine[6])
            sources = [np.full((1, 1, 1), coarse[6]) for _ in range(8)]
            for a in range(3):
                shape = [-1 if a == b else 1 for b in range(3)]
                along = np.arange(row[2 + a], row[5 + a]).reshape(shape)
                nodes = nodes + (along - fine[a]) * self._strides(fine)[a]
                ratio = 2 if a > 0 or self.three else 1
                for corner in range(8):
                    below = (along + ((corner >> a) & 1) * (ratio - 1)) // ratio
                    step = (below - coarse[a]) * self._strides(coarse)[a]
                    sources[corner] = sources[corner] + step
            result.append((nodes.reshape(-1), [s.reshape(-1) for s in sources]))
        return result

    def restrict(self, rest: np.ndarray, coarse: System, target: np.ndarray) -> None:
        """Set ``target`` to the transposed interpolation of ``rest`` on the next system.

        ``rest`` is zero off the unknowns. On the levels that both systems have the
        unknowns are the same.
        """
        target[:] = 0.0
        if self.lo == coarse.lo:
            shared = self.shared_nodes()
            target[shared] = rest[shared]
        for nodes, sources in self.interpolation():
            share = (0.125 * rest[nodes - self.first]).astype(target.dtype)
            for source in sources:
                np.add.at(target, source - coarse.first, share)
        coarse.reduce(target)

    def prolong(self, correction: np.ndarray, coarse: System, x: np.ndarray) -> None:
        """Add the interpolation of the next system's ``correction`` to ``x``."""
        coarse.fill(correction)
        if self.lo == coarse.lo:
            shared = self.shared_nodes()
            x[shared] += correction[shared]
        for nodes, sources in self.interpolation():
            x[nodes - self.first] += 0.125 * sum(
                correction[source - coarse.first] for source in sources
            )

    def shared_nodes(self) -> np.ndarray:
        """The live nodes below the finest level."""
        return np.concatenate([np.zeros(0, dtype=np.int64), *self.live[:-1]])
