r"""One nodal Poisson problem on several hierarchies joined along shared nodes, in 2D.

A device needs a core mesh that follows the flux surfaces and a Cartesian mesh
with refinement at the edge. Each is a hierarchy of its own; `JoinedPoisson`
solves $-\nabla\cdot(\mathsf{K}\nabla\phi) = f$ on all of them together. The
meshes meet along a line where their nodes coincide, so nothing is interpolated
between two meshes and no cell is cut (`SquareRingMap` gives a ring such a line
around a flux surface). Where one side is refined, its extra nodes hang from the
nodes both sides have, as at a coarse-fine edge inside a hierarchy. The blocks may also
all be $(r, z)$ planes of one axisymmetric device.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from methodcard import method
from scipy import sparse
from scipy.spatial import KDTree

from patchwork.solvers.backends import Backend, LinearSystem, LUBackend
from patchwork.solvers.nodal_poisson import NodalPoisson
from patchwork.spaces.boundaries import Dirichlet, Neumann

#: One side of a join: the number of a block and one of its faces, or the faces that
#: make up the line together (the four of a square).
Side = tuple[int, str | Sequence[str]]

#: How far nodes of the two sides may lie apart, relative to the shortest edge on the join.
MATCH = 1.0e-6
#: How far a node of the finer side may lie off the chord between the two it hangs from,
#: relative to the chord: the arc of a curved join.
SAGITTA = 0.1


class _Share:
    """The solver of one block: its part of the joint solution."""

    def __init__(self) -> None:
        """Nothing solved yet."""
        self.solution = np.zeros(0)

    def solve(self, right_hand_side: np.ndarray) -> np.ndarray:  # noqa: ARG002
        """The part `JoinedPoisson.solve` left here."""
        return self.solution


class _Part(Backend):
    """The backend of one block, which only assembles: the blocks are solved together."""

    name = "joined"

    def unsupported(self, system: LinearSystem) -> str | None:  # noqa: ARG002
        """Every system, also one that nothing fixes on its own."""
        return None

    def setup(self, system: LinearSystem) -> _Share:  # noqa: ARG002
        """A place for the block's part of the solution."""
        return _Share()


def _faces_of(side: Side) -> tuple[str, ...]:
    """The names of the faces of one side of a join."""
    return (side[1],) if isinstance(side[1], str) else tuple(side[1])


def _along(
    pieces: np.ndarray,
    lengths: np.ndarray,
    middles: np.ndarray,
    points: np.ndarray,
    common: np.ndarray,
    node: int,
) -> tuple[list[int], list[float], list[np.ndarray]]:
    """The common nodes on both sides of ``node`` along a line, the distances and ways to them.

    ``pieces`` ``(k, 2)`` are the edges of the line with their ``lengths`` and
    ``middles``, ``points`` the nodes, ``common`` a mask over them.
    """
    ends: list[int] = []
    distances: list[float] = []
    ways: list[np.ndarray] = []
    for first in np.flatnonzero((pieces == node).any(axis=1)):
        here, edge, distance, way = node, int(first), 0.0, np.zeros(points.shape[1])
        while True:
            a, b = pieces[edge]
            there = int(b if a == here else a)
            start, end, middle = points[here], points[there], middles[edge]
            step = end - start
            if np.linalg.norm(0.5 * (start + end) - middle) > 0.25 * lengths[edge]:
                # the edge crosses a periodic seam: one end is a period away
                before, after = middle - start, end - middle
                near = np.linalg.norm(before) < np.linalg.norm(after)
                step = 2.0 * (before if near else after)
            here, way = there, way + step
            distance += float(lengths[edge])
            if common[here]:
                ends.append(here)
                distances.append(distance)
                ways.append(way)
                break
            following = np.flatnonzero((pieces == here).any(axis=1))
            following = following[following != edge]
            if not following.size:
                break
            edge = int(following[0])
    return ends, distances, ways


@method(
    equations={
        "problem": r"-\nabla\cdot(\mathsf{K}\nabla\phi) = f \ \text{on } \Omega = \cup_b \Omega_b, \qquad \phi \text{ and } \mathbf{n}\cdot\mathsf{K}\nabla\phi \text{ continuous across the joins}",
        "joint": r"\Big(\sum_b J_b^\top A_b J_b\Big)\,\phi = \sum_b J_b^\top (r_b - A_b\, g_b), \qquad \phi_b = J_b\,\phi + g_b",
        "hanging": r"\phi_p = \frac{s_2\,\phi_1 + s_1\,\phi_2}{s_1 + s_2} \quad \text{for a node } p \text{ of one side only, at the distances } s_{1,2} \text{ along the join from the shared nodes } 1, 2",
        "flux": r"\int_\Gamma \mathbf{n}\cdot\mathsf{K}\nabla\phi\, ds = \sum_{p \in \Gamma} (A_b\,\phi_b - r_b)_p, \qquad \text{the same from both sides } (2\pi r\,ds \text{ for } ds \text{ in } (r, z))",
    },
    order=2,
    assumptions=(
        r"$A_b$, $r_b$ the operator and the right-hand side of `NodalPoisson` on block $b$, the join a face without flux; $g_b$ the prescribed values that nodes of a join hang from",
        "2D; the nodes of the coarser side of every join coincide with nodes of the finer one",
        r"the blocks are all Cartesian or mapped, or all cylindrical $(r, z)$ blocks with the cylindrical metric and lumped mass",
        "every rank holds all the nodes and factorizes the joint matrix (SuperLU)",
    ),
    components=(NodalPoisson,),
)
class JoinedPoisson:
    r"""Solve $-\nabla\cdot(\mathsf{K}\nabla\phi) = f$ on several 2D hierarchies joined at faces.

    ``hierarchies`` are the blocks. ``joins`` lists the pairs of sides that
    are one line in the domain, each side a block number and a face of it:
    ``((0, "inner"), (1, "x_upper"))`` joins the hole of a Cartesian mesh
    (``AMRHierarchy(base_boxes=...)``) to the outer line of a mapped ring. A
    side can be several faces, as the four of a square inside a ring. Both sides
    must cover the whole line, and the nodes of the coarser side must lie on
    nodes of the finer one; the others hang from their neighbours along the
    join. The potential is then continuous and what flows out of one block flows
    into the other to round-off. At the end of a join on a wall every block has its own
    prescribed value, so give both blocks the same one.

    The blocks may all be axisymmetric ``(r, z)`` hierarchies
    (``geometry="cylindrical"``): they are solved with the cylindrical metric and need
    ``mass="lumped"``. They cannot be mixed with Cartesian or mapped blocks, and the axis
    is no side of a join, but a join may end on it. As at a coarse-fine edge that reaches
    the axis inside one hierarchy, the error at the node on the axis is first order where
    one side of such a join is finer; the root mean square error stays second order.

    ``faces``, ``coefficient`` and ``embedded`` have one entry per block, each
    as `NodalPoisson` takes it (``None``: its default, so a face that is
    neither listed nor joined is grounded). ``mass`` is that of all blocks:
    ``"consistent"``, ``"lumped"`` or, for a strongly anisotropic coefficient,
    ``"centered"``. Embedded bodies need ``"lumped"`` or ``"centered"``; a body on a
    join has to be given to both blocks. With ``"lumped"`` in Cartesian and cylindrical
    blocks the nodes next to its surface on the join have the two-point flux of a boundary
    node. Where the surface crosses a join with hanging nodes the error next to it can stop
    falling, as at a coarse-fine edge: give both sides the same nodes there.

    Example::

        ring = SquareRingMap(inner=0.125, radius=0.2, outer=0.25)
        n = 16  # cells along a side of the squares
        core = AMRHierarchy((n, n), ((-0.125, 0.125),) * 2)
        middle = AMRHierarchy(
            (8, 4 * n), ((0.0, 2.0), (0.0, 4.0)), periodic=(False, True), map=ring
        )
        square = ("x_lower", "x_upper", "y_lower", "y_upper")
        solver = JoinedPoisson([core, middle], [((0, square), (1, "x_lower"))])

    Attributes:
        blocks: The `NodalPoisson` of every block; its ``nodes`` number the values.
        joins: The pairs of sides.
        matrix: The joint operator on the unknowns.
        num_unknowns: The number of unknowns, a shared node counted once.
    """

    # The joins ---------------------------------------------------------------------#
    def _match(
        self, pair: tuple[Side, Side]
    ) -> tuple[np.ndarray, list[tuple[int, list[int], list[float]]]]:
        """The shared nodes of a join ``(k, 2)`` and the others with those they hang from."""
        lines = []
        for side in pair:
            block = side[0]
            nodes = self.blocks[block].nodes
            found = [nodes.face_pieces(face) for face in _faces_of(side)]
            pieces, lengths, middles = (
                np.concatenate(part) for part in zip(*found, strict=True)
            )
            if not pieces.shape[0]:
                raise ValueError(
                    f"{side[1]} of block {block} is no part of its boundary"
                )
            lines.append((block, nodes, pieces, lengths, np.unique(pieces), middles))
        shortest = min(float(line[3].min()) for line in lines)
        (first, second) = lines
        points = [line[1].coordinates[line[4]] for line in lines]
        distance, nearest = KDTree(points[1]).query(points[0])
        near = np.asarray(distance) < MATCH * shortest
        shared = np.stack(
            (first[4][near], second[4][np.asarray(nearest)[near]]), axis=1
        )
        # an open line has two ends, a closed one none: the same on both sides
        ends_of = [
            np.flatnonzero(np.bincount(line[2].reshape(-1)) == 1) for line in lines
        ]
        is_end = [np.isin(shared[:, column], ends_of[column]) for column in (0, 1)]
        if (is_end[0] != is_end[1]).any() or any(
            on.sum() != ends.size for on, ends in zip(is_end, ends_of, strict=True)
        ):
            raise ValueError(
                f"the two sides of the join {pair} do not fit: one goes on where the "
                "other ends (list all faces that make up the line)"
            )
        hanging = []
        spans: dict[tuple[int, ...], int] = {}  # the side whose nodes hang from a pair
        for column, (block, nodes, pieces, lengths, on_line, middles) in enumerate(
            lines
        ):
            common = np.zeros(nodes.num_nodes, dtype=bool)
            common[shared[:, column]] = True
            row = {int(node): k for k, node in enumerate(shared[:, column])}
            for node in on_line[~common[on_line]]:
                ends, distances, ways = _along(
                    pieces, lengths, middles, nodes.coordinates, common, int(node)
                )
                place = nodes.coordinates[node]
                good = len(ends) == 2
                if good:
                    # the ways lead to both ends: their weighted mean is the sagitta
                    t = distances[0] / sum(distances)
                    chord = float(np.linalg.norm(ways[1] - ways[0]))
                    off = np.linalg.norm((1.0 - t) * ways[0] + t * ways[1])
                    good = bool(off <= SAGITTA * chord)
                x, y = place
                if not good:
                    raise ValueError(
                        f"the two sides of the join {pair} do not fit: the node of block "
                        f"{block} at ({x:g}, {y:g}) lies between no two nodes that both "
                        "sides have"
                    )
                span = tuple(sorted(row[end] for end in ends))
                if spans.setdefault(span, column) != column:
                    raise ValueError(
                        f"the two sides of the join {pair} do not fit: near ({x:g}, {y:g}) "
                        "each has nodes that the other lacks"
                    )
                offset = int(self._offsets[block])
                total = sum(distances)
                hanging.append(
                    (
                        offset + int(node),
                        [offset + end for end in ends],
                        [distances[1] / total, distances[0] / total],
                    )
                )
        shared = shared + self._offsets[[first[0], second[0]]]
        return shared, hanging

    def _connect(self) -> None:
        """The map from the joint unknowns to the unknowns of every block."""
        total = int(self._offsets[-1])
        pairs = [np.zeros((0, 2), dtype=np.int64)]
        hanging: list[tuple[int, list[int], list[float]]] = []
        for pair in self.joins:
            shared, others = self._match(pair)
            pairs.append(shared)
            hanging += others
        links = np.concatenate(pairs)
        graph = sparse.csr_matrix(
            (np.ones(links.shape[0]), (links[:, 0], links[:, 1])), (total, total)
        )
        _, group = sparse.csgraph.connected_components(graph, directed=False)
        free = np.zeros(total, dtype=bool)
        values = np.zeros(total)
        for offset, block in zip(self._offsets[:-1], self.blocks, strict=True):
            free[offset + block.free] = True
            values[offset : offset + block.nodes.num_nodes] = block.values
        groups = int(group.max()) + 1
        linked = np.unique(links)
        some_free = np.zeros(groups, dtype=bool)
        some_free[group[linked[free[linked]]]] = True
        some_fixed = np.zeros(groups, dtype=bool)
        some_fixed[group[linked[~free[linked]]]] = True
        if (some_free & some_fixed).any():
            raise ValueError(
                "a node of a join has a prescribed value in one block only: give the "
                "faces that meet at the end of a join the same kind of condition"
            )
        slaves = np.array([node for node, _, _ in hanging], dtype=np.int64)
        if np.unique(slaves).size != slaves.size or np.isin(slaves, linked).any():
            raise ValueError("a node hangs in one join and belongs to another one too")
        # one unknown per group of free nodes that hang from nothing
        own = free.copy()
        own[slaves] = False
        numbers, inverse = np.unique(group[own], return_inverse=True)
        self.num_unknowns = int(numbers.size)
        column = np.full(total, -1, dtype=np.int64)
        column[own] = inverse
        rows, columns, weights = [np.flatnonzero(own)], [inverse], [np.ones(own.sum())]
        prescribed = np.zeros(total)
        for node, masters, shares in hanging:
            for master, share in zip(masters, shares, strict=True):
                if column[master] >= 0:
                    rows.append(np.array([node]))
                    columns.append(column[[master]])
                    weights.append(np.array([share]))
                else:
                    prescribed[node] += share * values[master]
        everywhere = sparse.csr_matrix(
            (np.concatenate(weights), (np.concatenate(rows), np.concatenate(columns))),
            shape=(total, self.num_unknowns),
        )
        # of every block: its unknowns from the joint ones, and their prescribed part.
        # A block that only assembles (`_Part`) holds all its rows on every rank, so
        # nothing is summed over the ranks
        self._maps = []
        self._prescribed = []
        for offset, block in zip(self._offsets[:-1], self.blocks, strict=True):
            self._maps.append(everywhere[offset + block.unknowns])
            self._prescribed.append(prescribed[offset + block.unknowns])

    def _factorize(self) -> None:
        """Sum the blocks' operators over the joint unknowns and factorize."""
        if not self.num_unknowns:
            raise ValueError("every node has a prescribed value: nothing to solve")
        if all(block.system.singular for block in self.blocks):
            raise ValueError(
                "nothing fixes the potential: give a face of a block a Dirichlet condition"
            )
        self.matrix = sparse.csr_matrix(
            sum(
                share.T @ block.matrix @ share
                for share, block in zip(self._maps, self.blocks, strict=True)
            )
        )
        parts, labels = sparse.csgraph.connected_components(self.matrix, directed=False)
        anchored = np.zeros(parts, dtype=bool)
        for share, block in zip(self._maps, self.blocks, strict=True):
            if not block.system.singular:
                anchored[labels[share.indices]] = True
        if not anchored.all():
            raise ValueError(
                "nothing fixes the potential of a block that is joined to no other: give "
                "it a Dirichlet condition or a join"
            )
        self.solver = LUBackend().setup(
            LinearSystem(
                matrix=self.matrix,
                unknowns=np.arange(self.num_unknowns),
                rows=np.arange(self.num_unknowns),
                nodes=self.blocks[0].nodes,  # type: ignore[arg-type]
                faces={},
                bodies=0,
                singular=False,
                symmetric=all(block.system.symmetric for block in self.blocks),
                comm=None,
            )
        )

    def __init__(
        self,
        hierarchies: Sequence[Any],
        joins: Sequence[tuple[Side, Side]],
        *,
        faces: Sequence[Mapping[str, Dirichlet | Neumann] | None] | None = None,
        coefficient: Sequence[Any] | None = None,
        embedded: Sequence[Any] | None = None,
        mass: str = "consistent",
    ) -> None:
        """Assemble every block, join their nodes and factorize the joint operator."""
        count = len(hierarchies)
        if not count:
            raise ValueError("a joined problem needs at least one hierarchy")
        if any(hierarchy.ndim != 2 for hierarchy in hierarchies):
            raise NotImplementedError("the joins are lines: 2D hierarchies only")
        cylindrical = [bool(hierarchy.cylindrical) for hierarchy in hierarchies]
        if any(cylindrical) and not all(cylindrical):
            raise NotImplementedError(
                "the joined blocks are all cylindrical or all Cartesian or mapped"
            )
        metric = "cylindrical" if cylindrical[0] else "cartesian"
        ranks = [1 if h.comm is None else h.comm.Get_size() for h in hierarchies]
        if len(set(ranks)) > 1:
            raise ValueError(f"the blocks are on different numbers of ranks: {ranks}")
        given = {"faces": faces, "coefficient": coefficient, "embedded": embedded}
        for name, values in given.items():
            if values is not None and len(values) != count:
                raise ValueError(
                    f"{name} needs one entry per block: expected {count}, got {len(values)}"
                )
        self.joins = tuple((a, b) for a, b in joins)
        conditions = [dict((faces or [None] * count)[b] or {}) for b in range(count)]
        for side in (side for pair in self.joins for side in pair):
            block = side[0]
            if not 0 <= block < count:
                raise ValueError(f"there is no block {block} among {count}")
            for face in _faces_of(side):
                if (
                    metric == "cylindrical"
                    and hierarchies[block].on_axis
                    and face == "x_lower"
                ):
                    raise ValueError(
                        f"x_lower is the axis of cylindrical block {block}: it is no join"
                    )
                if face in conditions[block]:
                    raise ValueError(
                        f"{face} of block {block} is joined: it takes no condition "
                        "and no other join"
                    )
                conditions[block][face] = Neumann(0.0)
        self.blocks = [
            NodalPoisson(
                hierarchy,
                faces=conditions[b],
                coefficient=None if coefficient is None else coefficient[b],
                embedded=() if embedded is None else (embedded[b] or ()),
                mass=mass,
                metric=metric,
                backend=_Part(),
            )
            for b, hierarchy in enumerate(hierarchies)
        ]
        if any(block._distributed_local for block in self.blocks):
            raise NotImplementedError("the joined blocks need all nodes on every rank")
        self._offsets = np.cumsum([0] + [s.nodes.num_nodes for s in self.blocks])
        self._connect()
        self._factorize()

    # Solving -----------------------------------------------------------------------#
    def set_coefficient(self, coefficient: Sequence[Any]) -> None:
        """Take a new coefficient per block (as `NodalPoisson.set_coefficient`) and factorize."""
        if len(coefficient) != len(self.blocks):
            raise ValueError(
                f"coefficient needs one entry per block: expected {len(self.blocks)}, "
                f"got {len(coefficient)}"
            )
        for block, value in zip(self.blocks, coefficient, strict=True):
            block.set_coefficient(value)
        self._factorize()

    def _right_hand_sides(self, sources: Sequence[Any]) -> list[np.ndarray]:
        """The right-hand side of every block from its source on the nodes."""
        if len(sources) != len(self.blocks):
            raise ValueError(
                f"expected one source per block, {len(self.blocks)}, got {len(sources)}"
            )
        sides = []
        for b, (block, source) in enumerate(zip(self.blocks, sources, strict=True)):
            if np.iscomplexobj(source):
                raise TypeError(f"the source of block {b} is complex")
            values = np.asarray(source, dtype=float)
            if values.shape != (block.nodes.num_nodes,):
                raise ValueError(
                    f"expected a source on the {block.nodes.num_nodes} nodes of block "
                    f"{b}, got {values.shape}"
                )
            sides.append(block.load @ values + block.constant)
        return sides

    def solve(self, sources: Sequence[np.ndarray]) -> list[np.ndarray]:
        """The potential on the nodes of every block, for a source on the nodes of each."""
        sides = self._right_hand_sides(sources)
        joint = np.zeros(self.num_unknowns)
        for share, block, side, fixed in zip(
            self._maps, self.blocks, sides, self._prescribed, strict=True
        ):
            joint += share.T @ (side - block.matrix @ fixed)
        solution = self.solver.solve(joint)
        potentials = []
        for share, block, side, fixed in zip(
            self._maps, self.blocks, sides, self._prescribed, strict=True
        ):
            if isinstance(block.solver, _Share):  # None: every node has a value
                block.solver.solution = share @ solution + fixed
            potentials.append(block.solve_reduced(side))
        return potentials

    def flux(
        self, join: int, potentials: Sequence[np.ndarray], sources: Sequence[np.ndarray]
    ) -> tuple[float, float]:
        r"""What flows through a join, $\int \mathbf{n}\cdot\mathsf{K}\nabla\phi\,ds$, from both sides.

        ``potentials`` is what `solve` gave for ``sources``. The normal points out
        of each side's block, so the two numbers are opposite: their sum is
        zero to round-off (of the largest conductivity), unless the join ends at a node
        of a third block. The ends on a face with a prescribed value are left out, so the
        value is first order there, and the sum too if a node next to such an end hangs
        from it. For ``(r, z)`` blocks it is the flux through the surface of revolution,
        $\int \mathbf{n}\cdot\mathsf{K}\nabla\phi\,2\pi r\,ds$.
        """
        sides = self._right_hand_sides(sources)
        found = []
        for side in self.joins[join]:
            block = self.blocks[side[0]]
            potential = np.asarray(potentials[side[0]], dtype=float)
            residual = block.matrix @ potential[block.unknowns] - sides[side[0]]
            line = [block.nodes.face_nodes(face) for face in _faces_of(side)]
            on_join = np.isin(block.unknowns, np.concatenate(line))
            found.append(float(residual[on_join].sum()))
        return found[0], found[1]
