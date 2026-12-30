r"""The nodal multigrid without matrices: the lumped Laplacian as stencils on the patches.

`StencilMultigrid` solves what `CompositeMultigrid` does with the same levels (the hierarchy
without its finest levels, then the base level coarsened by two), but stores no matrix and
multiplies none. A vector has one value per node of every patch, copies and hidden nodes too.
On a node whose cells are all leaves of its patch the operator is the five- or seven-point
stencil; the others (the faces of the patches, the edges of refined regions) are listed with
the number of leaf cells around each of their edges. A copy of a node and a hanging node are the
mean of one, two or four other nodes, $x = T u$, and the operator is $T^\top K T$ with the
sum over the leaf cells $K$: the assembled one to round-off (`StencilLevels.apply`).

The coarse operators are the same stencils on the coarser meshes, not Galerkin products. The
smoother is the Chebyshev iteration with a Jacobi preconditioner. Its diagonal is
$D = T^\top \operatorname{diag}(K)$, for which $\lambda_\max(D^{-1} T^\top K T) \le 2$:
$K$ is a graph Laplacian, so $x^\top T^\top K T x \le 2 \sum_j K_{jj} (T x)_j^2$, and the
weights of a node sum to one. No eigenvalue is estimated. The coarsest level is
assembled and solved by `CompositeMultigrid`: directly, or by its cycle on a base level with an
odd number of cells.

It applies to the lumped scheme on Cartesian hierarchies in 2D and 3D with a refinement ratio of
two, without bodies, with one coefficient everywhere and a reaction that is not negative
(`why_assembled`); `NodalPoisson` assembles its matrix for the others, and where something asks for it.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from typing import TYPE_CHECKING, Any, cast

import cunumpy as xp
import numpy as np
import scipy.sparse.linalg
import scope_profiler as sp

from patchwork._profiling import PROFILE_TAGS
from patchwork.kernels.stencil_apply import kernel as stencil_apply
from patchwork.kernels.stencil_cg import kernel as stencil_cg
from patchwork.kernels.stencil_cycle import kernel as stencil_cycle
from patchwork.kernels.stencil_nodes import kernel as stencil_nodes
from patchwork.solvers import multigrid
from patchwork.solvers.backends import AUTO_LU_UNKNOWNS, AutoBackend
from patchwork.solvers.warm_start import SolutionHistory
from patchwork.spaces.boundaries import INNER, Dirichlet, Neumann, faces_of

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import AMRHierarchy
    from patchwork.solvers.backends import LinearSystem
    from patchwork.solvers.nodal_poisson import NodalPoisson
    from patchwork.spaces.nodes import CompositeNodes

#: The interval of the Chebyshev smoother, the bound of the largest eigenvalue being 2.
INTERVAL = (0.2, 2.0)

#: Node numbers are 32-bit in the kernels.
MOST_NODES = 2**31 - 1

#: What `StencilMultigrid` takes from the assembled multigrid when it is asked for.
_ASSEMBLED = (
    "interpolations",
    "hierarchies",
    "levels",
    "coarse_rows",
    "smoother",
)


def _base_hierarchies(hierarchy: AMRHierarchy, unknowns: int) -> list[AMRHierarchy]:
    """The base level of ``hierarchy`` and its coarsenings, as `coarser_hierarchies` ends."""
    base = multigrid.without_finest(hierarchy, 0)
    return [base, *multigrid.coarser_hierarchies(base, unknowns)]


def _boxes(boxes: list[Any]) -> np.ndarray:
    """Boxes as rows of three lower and three upper cells, a missing first axis one cell wide."""
    if not boxes:
        return np.zeros((0, 6), dtype=np.int64)
    given: Any = np.asarray(boxes, dtype=np.int64)
    result = np.zeros((given.shape[0], 6), dtype=np.int64)
    result[:, 3:] = 1
    ndim = given.shape[1]
    result[:, 3 - ndim : 3] = given[:, :, 0]
    result[:, 6 - ndim : 6] = given[:, :, 1]
    return result


def why_assembled(solver: NodalPoisson) -> str | None:
    """Why `StencilMultigrid` cannot solve the operator of ``solver``; ``None`` if it can.

    ``"auto"`` takes the stencil multigrid on one rank where it would otherwise take the
    distributed multigrid: a refined lumped Cartesian hierarchy above the LU's size.
    """
    backend, hierarchy = solver.backend, solver.nodes.hierarchy
    if isinstance(backend, AutoBackend):
        if hierarchy.comm.Get_size() > 1:
            return "several ranks take the distributed multigrid"
        if not hierarchy.max_level:
            return "an unrefined mesh is not a refined solve"
        if solver.free.size <= AUTO_LU_UNKNOWNS:
            return "a small operator is solved by the LU"
        options = multigrid.MultigridBackend().options
    elif (
        type(backend) is multigrid.MultigridBackend and backend.matrix_free is not False
    ):
        options = backend.options
    else:
        return "the backend takes a matrix"
    if options["smoother"] != "chebyshev":
        return "Gauss-Seidel needs the rows"
    if options["smoothing_steps"] < 1:
        return "a cycle without smoothing"
    if (
        isinstance(backend, multigrid.MultigridBackend)
        and backend.matrix_free is None
        or isinstance(backend, AutoBackend)
    ) and stencil_cycle.selected() == "numpy":
        return "the stencils are slow without a compiler"
    if hierarchy.ndim < 2:
        return "a line has a tridiagonal matrix"
    if solver.mass != "lumped" or solver.metric != "cartesian" or hierarchy.mapped:
        return "the stencil is that of the lumped scheme in Cartesian coordinates"
    if any(nodes is not None for nodes in hierarchy.axis_nodes):
        return "the cells of a graded axis differ"
    if hierarchy.max_level and hierarchy.refinement_ratio != 2:
        return "the levels are not refined by two"
    if solver._embedded or solver._pinned.size:
        return "bodies and pinned nodes have rows of their own"
    if solver._edge_scale is not None or solver._uniform_coefficient() is None:
        return "the coefficient varies"
    if (
        solver._reaction is not None
        and not ((solver._reaction >= 0.0) & np.isfinite(solver._reaction)).all()
    ):
        return "a negative reaction can make the operator indefinite"
    if len(_base_hierarchies(hierarchy, options["coarsest_unknowns"])) < (
        1 if hierarchy.max_level else 2
    ):
        return "one level is solved directly"
    boxes = _boxes([patch.box for patch in hierarchy.patches])
    nodes = int(np.prod(boxes[:, 3:] - boxes[:, :3] + 1, axis=1).sum())
    return "too many nodes" if 2 * nodes > MOST_NODES else None


class StencilLevels:
    """The levels, their lists of nodes and the arguments of the ``stencil_*`` kernels.

    Attributes:
        hierarchies: The base level and its coarsenings.
        num_systems: The levels of the multigrid.
        size: The nodes of all patches of the hierarchy, the length of a vector.
        places: Where the vectors have the value of every composite node.
    """

    @staticmethod
    def _find(*mesh: np.ndarray) -> tuple[np.ndarray, ...]:
        """The lists of one level: the arguments and results of the ``stencil_nodes`` kernel."""
        real, boxes, finer, coarse = mesh[0], mesh[4], mesh[7], mesh[8]

        def surface(some: np.ndarray) -> tuple[int, int]:
            """The nodes on the faces of boxes, and the rows of nodes in them."""
            cells = some[:, 3:] - some[:, :3]
            whole = np.where(real != 0, cells + 1, 1)
            inner = np.where(real != 0, np.maximum(cells - 1, 0), 1)
            nodes = whole.prod(axis=1) - inner.prod(axis=1)
            return int(nodes.sum()), int(whole[:, :2].prod(axis=1).sum())

        (faces, rows), (holes, more) = surface(boxes), surface(finer)
        sizes = np.array(
            [2 * rows + more, 2 * faces + holes, faces, 4 * faces, faces,
             4 * (boxes.shape[0] + coarse.shape[0])],
            dtype=np.int64,
        )  # fmt: skip
        while True:
            room = sizes.copy()
            ranges = np.zeros((boxes.shape[0], 8), dtype=np.int64)
            segments = np.empty((room[0], 2), dtype=np.int32)
            spots, counts = (np.empty(room[1], dtype=np.int32) for _ in range(2))
            links = np.empty(room[2], dtype=np.int32)
            starts = np.empty(room[2] + 1, dtype=np.int32)
            sources = np.empty(room[3], dtype=np.int32)
            zeros = np.empty(room[4], dtype=np.int32)
            pairs = np.empty((room[5], 8), dtype=np.int64)
            stencil_nodes(
                *mesh, ranges, segments, spots, counts, links, starts, sources,
                zeros, pairs, sizes,
            )  # fmt: skip
            if (sizes <= room).all():
                break
        # copies: the arrays were as large as they could be
        return (
            ranges,
            segments[: sizes[0]].copy(),
            spots[: sizes[1]].copy(),
            counts[: sizes[1]].copy(),
            links[: sizes[2]].copy(),
            starts[: sizes[2]].copy(),
            sources[: sizes[3]].copy(),
            zeros[: sizes[4]].copy(),
            pairs[: sizes[5]].copy(),
        )

    def __init__(
        self,
        nodes: CompositeNodes,
        faces: Mapping[str, Dirichlet | Neumann],
        coarsest_unknowns: int,
    ) -> None:
        """Find the lists of all levels; no coefficient yet (`set_operator`)."""
        hierarchy = nodes.hierarchy
        self.ndim = ndim = hierarchy.ndim
        self.hierarchies = _base_hierarchies(hierarchy, coarsest_unknowns)
        halvings = len(self.hierarchies) - 1
        top = hierarchy.max_level
        coarser = [h.patches for h in reversed(self.hierarchies[1:])]
        members = coarser + [hierarchy.patches_at_level(k) for k in range(top + 1)]
        boxes = [_boxes([patch.box for patch in level]) for level in members]
        count = np.array([b.shape[0] for b in boxes])
        real = np.array([ndim == 3, True, True], dtype=np.int64)
        cells = np.vstack(boxes)
        cells = np.where(real != 0, cells[:, 3:] - cells[:, :3], 0)
        sizes = np.prod(cells + 1, axis=1)
        offsets = np.concatenate([[0], np.cumsum(sizes)])
        first = np.concatenate([[0], np.cumsum(count)])
        self._levels = np.zeros((len(boxes), 8), dtype=np.int64)
        self._levels[:, 0], self._levels[:, 1] = first[:-1], first[1:]
        self._patches = np.zeros((cells.shape[0], 15), dtype=np.int64)
        self._patches[:, :3] = np.vstack(boxes)[:, :3]
        self._patches[:, 3:6] = cells
        self._patches[:, 6] = offsets[:-1]

        pad = 3 - ndim
        dirichlet = np.zeros(7, dtype=np.int64)
        for face, (axis, side) in faces_of(ndim).items():
            dirichlet[2 * (axis + pad) + side] = isinstance(faces.get(face), Dirichlet)
        dirichlet[6] = isinstance(faces.get(INNER), Dirichlet)
        periodic = np.array([False] * pad + list(hierarchy.periodic), dtype=np.int64)
        shape = np.array([1] * pad + list(hierarchy.base_shape), dtype=np.int64)
        lists: list[list[np.ndarray]] = [[] for _ in range(8)]
        totals = np.zeros(6, dtype=np.int64)
        none = _boxes([])
        for level, own in enumerate(boxes):
            depth = level - halvings  # of refinement; negative below the base level
            scale = np.where(real != 0, 2 ** max(depth, 0), 1)
            domain = boxes[min(level, halvings)] * np.tile(scale, 2)
            finer = none
            if 0 <= depth < top:
                finer = boxes[level + 1] // np.tile(real + 1, 2)
            here = slice(first[level], first[level + 1])
            below = slice(first[level - 1], first[level]) if level else slice(0, 0)
            found = self._find(
                real,
                shape * scale if depth >= 0 else shape // np.where(real, 2**-depth, 1),
                periodic,
                dirichlet,
                own,
                offsets[:-1][here],
                domain,
                finer,
                boxes[level - 1] if level else none,
                offsets[:-1][below],
            )
            ranges, segments, spots, counts, links, starts, sources, zeros, pairs = (
                found
            )
            self._patches[here, 7:11] = ranges[:, :4] + totals[0]
            self._patches[here, 11:15] = ranges[:, 4:] + totals[1]
            pairs[:, 0] += first[level]
            pairs[:, 1] += first[level - 1] if level else 0
            sizes_here = [
                part.shape[0]
                for part in (segments, spots, links, sources, zeros, pairs)
            ]
            for column, k in ((2, 2), (4, 4), (6, 5)):
                self._levels[level, column] = totals[k]
                self._levels[level, column + 1] = totals[k] + sizes_here[k]
            parts = (
                segments, spots, counts, links, starts + totals[3], sources, zeros,
                pairs,
            )  # fmt: skip
            for one, part in zip(lists, parts, strict=True):
                one.append(part)
            totals += sizes_here
        (
            self._segments, self._nodes, self._counts, self._links, starts,
            self._sources, self._zeros, self._transfers,
        ) = (np.concatenate(part) for part in lists)  # fmt: skip
        self._starts = np.append(starts, totals[3]).astype(np.int32)

        # the systems: the hierarchy without its finest levels, then the coarser base levels
        bounds = [(halvings, halvings + k) for k in range(top, -1, -1)]
        bounds += [(k, k) for k in range(halvings - 1, -1, -1)]
        rows, vectors, spots_before = [], 0, 0
        for lo, hi in bounds:
            size = int(offsets[first[hi + 1]] - offsets[first[lo]])
            rows.append((lo, hi, vectors, spots_before, size))
            vectors += size
            for level in range(lo, hi + 1):
                part = self._patches[first[level] : first[level + 1]]
                begin = 11 if level == hi else 13
                spots_before += int((part[:, begin + 1] - part[:, begin]).sum())
        self._systems = np.array(rows, dtype=np.int64)
        self._num_inverse = spots_before
        self.num_systems = len(rows)
        self.vector_size = vectors
        self.size = int(self._systems[0, 4])
        self.places = self.places_of(nodes, 0)

    def places_of(self, nodes: CompositeNodes, system: int) -> np.ndarray:
        """Where the vectors of ``system`` have the value of every node of its hierarchy.

        The first copy of a node, which is no link, or a hanging node's own place.
        """
        lo, hi, _, _, size = self._systems[system]
        rows = self._patches[self._levels[lo, 0] : self._levels[hi, 1]]
        order = np.argsort([p.level for p in nodes.hierarchy.patches], kind="stable")
        row_of = np.empty(order.size, dtype=np.int64)
        row_of[order] = np.arange(order.size)
        strides = np.ones((rows.shape[0], 3), dtype=np.int64)
        strides[:, 1] = rows[:, 5] + 1
        strides[:, 0] = strides[:, 1] * (rows[:, 4] + 1)
        begin = rows[:, 6] - rows[0, 6] - (rows[:, :3] * strides).sum(axis=1)
        # the lower corner of every leaf cell; the cells of a patch follow each other
        cells = np.bincount(nodes.cell_patch, minlength=order.size)
        real = strides[:, 3 - self.ndim :][row_of]
        flat = np.zeros(nodes.cell_span.size, dtype=np.int64)
        for axis in range(self.ndim):
            flat += nodes.cell_lower[:, axis] * np.repeat(real[:, axis], cells)
        flat //= nodes.cell_span
        flat += np.repeat(begin[row_of], cells)
        places = np.full(nodes.num_nodes, -1, dtype=np.int32)
        places[nodes.cell_corners[:, 0]] = flat
        for corner in range(1, 2**self.ndim):
            left = np.flatnonzero(places < 0)
            if not left.size:
                break
            numbers = nodes.cell_corners[:, corner]
            some = np.flatnonzero(places[numbers] < 0)
            step = sum(
                real[:, axis] * ((corner >> axis) & 1) for axis in range(self.ndim)
            )
            places[numbers[some]] = (
                flat[some] + np.asarray(step)[nodes.cell_patch[some]]
            )
        first = np.arange(size, dtype=np.int32)
        for level in range(lo, hi + 1):
            links = slice(*self._levels[level, 2:4])
            starts = self._starts[links.start : links.stop + 1]
            single = np.flatnonzero(np.diff(starts) == 1)
            shift = rows[0, 6]
            first[self._links[links][single] - shift] = first[
                self._sources[starts[single]] - shift
            ]
        return first[places]

    def set_operator(
        self,
        spacing: np.ndarray,
        coefficient: float,
        weights: np.ndarray | None,
        threads: int,
    ) -> None:
        """Take a coefficient and the reaction's weight on the composite nodes.

        ``spacing`` is that of the base level.
        """
        halvings = len(self.hierarchies) - 1
        pad = 3 - self.ndim
        coefs = np.zeros((self._levels.shape[0], 3))
        for level in range(coefs.shape[0]):
            h = np.asarray(spacing, dtype=float) * 2.0 ** (halvings - level)
            for axis in range(self.ndim):
                others = np.prod([h[b] for b in range(self.ndim) if b != axis])
                coefs[level, pad + axis] = coefficient * others / h[axis]
        self.coefs = coefs
        self.inverse = np.zeros(self._num_inverse)
        self.reaction = np.zeros(0)
        self.threads = threads
        if weights is not None:
            reaction = np.zeros(self.vector_size)
            reaction[self.places] = weights
            for system in range(self.num_systems - 1):
                rest = reaction[self.part(system)].copy()
                self.run(system, 2, rest)
                self.run(system, 4, rest, reaction[self.part(system + 1)])
            self.reaction = reaction
        for system in range(self.num_systems):
            self.run(system, 1, np.zeros(0), np.zeros(int(self._systems[system, 4])))

    def part(self, system: int) -> slice:
        """The entries of ``system`` in a vector over all systems."""
        begin, size = int(self._systems[system, 2]), int(self._systems[system, 4])
        return slice(begin, begin + size)

    @property
    def arguments(self) -> tuple[Any, ...]:
        """What the ``stencil_*`` kernels take first (`patchwork.kernels._stencil_numpy`)."""
        return (
            self._levels, self._patches, self.coefs, self._systems, self._segments,
            self._nodes, self._counts, self._links, self._starts, self._sources,
            self._zeros, self._transfers, self.inverse, self.reaction,
            multigrid._usable(self.threads),
        )  # fmt: skip

    def run(
        self, system: int, what: int, x: np.ndarray, out: np.ndarray | None = None
    ) -> None:
        """The ``stencil_apply`` kernel."""
        stencil_apply(
            *self.arguments, system, what, x, np.zeros(0) if out is None else out
        )

    def apply(self, values: np.ndarray) -> np.ndarray:
        """The operator on values at all composite nodes, zero at the prescribed ones.

        The hanging nodes' values are not read. A prescribed node has its value here, so this
        is also the share of the prescribed values in the equations of the unknowns.
        """
        x, out = np.zeros(self.size), np.zeros(self.size)
        x[self.places] = values
        self.run(0, 0, x, out)
        return out[self.places]


class StencilMultigrid:
    """Conjugate gradients with the matrix-free V-cycle (see the module docstring).

    The solver of ``backend="multigrid"`` where `why_assembled` has nothing against it, with
    the options and the results of `CompositeMultigrid`. What needs a matrix (`matrix`, the
    ``update_*`` methods, a CuPy right-hand side) goes to an assembled `CompositeMultigrid`,
    built when it is first asked for.

    Attributes:
        levels_of_nodes: The `StencilLevels`.
        num_levels: The levels of the V-cycle.
        iterations: The Krylov iterations of the last solve.
        residuals: The relative residual after each iteration of the last solve.
        history: The solutions that the next solve starts from (``warm_start``).
    """

    symmetric = True

    def __init__(self, solver: NodalPoisson, options: dict[str, Any]) -> None:
        """Find the levels of the mesh of ``solver`` and take its operator."""
        self.options = options
        self.rtol = float(options["rtol"])
        self.max_iterations = int(options["max_iterations"])
        self.smoothing_steps = int(options["smoothing_steps"])
        threads = options["num_threads"]
        self.num_threads = multigrid._num_threads() if threads is None else int(threads)
        self.history = SolutionHistory(options["warm_start"])
        self.levels_of_nodes = StencilLevels(
            cast("CompositeNodes", solver.nodes),
            solver._faces,
            int(options["coarsest_unknowns"]),
        )
        self.num_levels = self.levels_of_nodes.num_systems
        self.iterations = 0
        self.residuals: list[float] = []
        self._work: tuple[np.ndarray, ...] | None = None
        self.take(solver)

    def _set_coarsest(
        self, solver: NodalPoisson, coefficient: float, reacts: bool
    ) -> None:
        """Assemble the coarsest level and set up its solver."""
        from patchwork.solvers.nodal_poisson import NodalPoisson  # noqa: PLC0415

        levels = self.levels_of_nodes
        options = {**self.options, "warm_start": 0}
        coarse = NodalPoisson(
            levels.hierarchies[-1],
            faces={
                face: type(condition)(0.0) for face, condition in solver._faces.items()
            },
            backend=multigrid.MultigridBackend(**options, matrix_free=False),
            coefficient=None if coefficient == 1.0 else coefficient,
        )
        coarse_nodes = cast("CompositeNodes", coarse.nodes)
        places = levels.places_of(coarse_nodes, levels.num_systems - 1)
        if reacts:
            weights = levels.reaction[levels.part(levels.num_systems - 1)][places]
            coarse.set_reaction(weights / coarse.volumes)
        self._coarsest = cast("multigrid.CompositeMultigrid | None", coarse.solver)
        self._coarse_places = places[coarse.free]

    def _vector_type(self) -> type:
        """Single precision for the vectors of the cycle where it costs no iterations.

        The bounds of `CompositeMultigrid` (`multigrid.VECTOR_SPREAD`, `multigrid.VECTOR_GAIN`).
        """
        levels = self.levels_of_nodes
        lo, hi = levels._systems[0, :2]
        plain = 2.0 * levels.coefs[lo : hi + 1].sum(axis=1)
        reaction = levels.reaction[levels.part(0)] if levels.reaction.size else None
        low, high = float(plain.min()), float(plain.max())
        if reaction is not None:
            high += float(reaction.max())
        if not (
            multigrid.CYCLE_VALUES is np.float32
            and multigrid.VECTOR_RANGE[0] <= low
            and high <= multigrid.VECTOR_RANGE[1]
            and high <= multigrid.VECTOR_SPREAD * low
        ):
            return np.float64
        if not self.singular and self._coarsest is not None:
            count = self._coarse_places.size
            ones = np.full(count, self.unknowns.size / count)
            gain = high * float(np.abs(self._coarsest.cycle(ones)).max())
            if not gain <= multigrid.VECTOR_GAIN:
                return np.float64
        return np.float32

    def take(self, solver: NodalPoisson) -> None:
        """Take the coefficient, the reaction and the unknowns of ``solver``, on the same mesh."""
        nodes, reaction = solver.nodes, solver._reaction
        weights = None if reaction is None else solver.volumes * reaction
        if weights is not None and not weights.any():
            weights = None
        coefficient = solver._uniform_coefficient()
        assert coefficient is not None
        # the operator as it is now, for what needs its matrix; no reference to `solver`,
        # which holds this one
        self._problem = copy(solver)
        self._problem.solver = self._problem._moved = None
        self._composite: multigrid.CompositeMultigrid | None = None
        self._replaced = False
        self.unknowns = solver.free
        self.singular = not solver._anchored and weights is None
        volumes = nodes.volumes
        if self.singular:
            # the hanging nodes' volumes go to the nodes they hang from
            self._volumes = solver.integrated(volumes)
        levels = copy(self.levels_of_nodes)  # a copy of this solver keeps its operator
        levels.set_operator(
            np.array(nodes.hierarchy.spacing(0)), coefficient, weights, self.num_threads
        )
        self.levels_of_nodes = levels
        self._set_coarsest(solver, coefficient, weights is not None)
        self.vector_type = self._vector_type()
        self.history.retarget(self.product)

    # What needs a matrix -----------------------------------------------------------#
    @property
    def matrix(self) -> Any:
        """The operator of the unknowns as a matrix, assembled when it is asked for."""
        return self._problem.matrix if not self._replaced else self.assembled.matrix

    @property
    def assembled(self) -> multigrid.CompositeMultigrid:
        """The same solver with matrices, built when it is asked for."""
        if self._composite is None:
            self._composite = multigrid.CompositeMultigrid(
                self._problem.system, **self.options
            )
        return self._composite

    def _replace(self) -> multigrid.CompositeMultigrid:
        """The assembled solver, which solves from now on: its operator is no longer this one's."""
        solver = self.assembled
        solver.history = self.history
        self._replaced = True
        return solver

    def update(self, system: LinearSystem) -> None:
        """Take the operator of ``system`` (`CompositeMultigrid.update`)."""
        self._replace().update(system)

    def update_operator(self, matrix: Any, **options: Any) -> None:
        """Take a new operator on the same unknowns (`CompositeMultigrid.update_operator`)."""
        self._replace().update_operator(matrix, **options)

    def update_diagonal(self, diagonal: np.ndarray) -> None:
        """Take the operator with a new diagonal (`CompositeMultigrid.update_diagonal`)."""
        self._replace().update_diagonal(diagonal)

    def update_reaction(self, weights: np.ndarray) -> None:
        """Take the operator with a new reaction (`CompositeMultigrid.update_reaction`)."""
        self._replace().update_reaction(weights)

    def copied(self) -> StencilMultigrid:
        """A copy with its own history and work arrays."""
        from patchwork.solvers.reuse import copy_solver  # noqa: PLC0415

        new = copy(self)
        new.history = self.history.copied()
        new._work = None
        if self._composite is not None:
            new._composite = copy_solver(self._composite)
        return new

    # Solving -------------------------------------------------------------------------#
    def _vectors(self, kind: type) -> tuple[np.ndarray, ...]:
        """The work arrays: solutions and sides of all systems, two of the finest system.

        The fifth is a vector in double precision in the memory of these two, which only the
        cycle uses.
        """
        if self._work is None or self._work[0].dtype != kind:
            levels = self.levels_of_nodes
            xs, bs = (np.zeros(levels.vector_size, dtype=kind) for _ in range(2))
            both = np.zeros(levels.size * (np.dtype(kind).itemsize // 4))
            step, rest = both.view(kind).reshape(2, -1)
            self._work = (xs, bs, step, rest, both[: levels.size])
        return self._work

    def _cycle(self, residual: np.ndarray, scale: float, kind: type) -> np.ndarray:
        """One V-cycle on ``residual * scale``, over the nodes of the finest system."""
        levels = self.levels_of_nodes
        xs, bs, step, rest, _ = self._vectors(kind)
        np.multiply(residual, scale, out=bs[: levels.size], casting="same_kind")
        arguments = (
            self.smoothing_steps, *INTERVAL, xs, bs, step, rest,
        )  # fmt: skip
        stencil_cycle(*levels.arguments, 0, *arguments)
        last = levels.part(levels.num_systems - 1)
        if self._coarsest is not None:
            places = self._coarse_places
            xs[last][places] = self._coarsest.cycle(bs[last][places].astype(float))
        stencil_cycle(*levels.arguments, 1, *arguments)
        return xs[: levels.size]

    def cycle(self, right_hand_side: Any) -> Any:
        """One V-cycle from zero: the preconditioner applied to ``right_hand_side``."""
        if self._replaced or xp.is_gpu(right_hand_side):
            return self.assembled.cycle(right_hand_side)
        places = self.levels_of_nodes.places[self.unknowns]
        residual = np.zeros(self.levels_of_nodes.size)
        residual[places] = right_hand_side
        return self._cycle(residual, 1.0, np.float64)[places]

    @property
    def preconditioner(self) -> scipy.sparse.linalg.LinearOperator:
        """The V-cycle as a SciPy `LinearOperator`."""
        return self.as_linear_operator()

    def as_linear_operator(self) -> scipy.sparse.linalg.LinearOperator:
        """The V-cycle as a SciPy `LinearOperator` (a preconditioner ``M``)."""
        size = self.unknowns.size
        return scipy.sparse.linalg.LinearOperator(
            (size, size),
            matvec=self.cycle,  # pyright: ignore[reportCallIssue]
            dtype=float,  # pyright: ignore[reportCallIssue]
        )

    def product(self, x: np.ndarray) -> np.ndarray:
        """The operator on values at the unknowns."""
        levels = self.levels_of_nodes
        places = levels.places[self.unknowns]
        values, out = np.zeros(levels.size), np.zeros(levels.size)
        values[places] = x
        levels.run(0, 0, values, out)
        return out[places]

    def _conjugate_gradients(
        self, b: np.ndarray, size: float, norm: float
    ) -> np.ndarray:
        """Preconditioned CG from zero; ``norm`` is what the tolerance refers to."""
        levels = self.levels_of_nodes
        places = levels.places[self.unknowns]
        residual, x, direction = (np.zeros(levels.size) for _ in range(3))
        image = self._vectors(self.vector_type)[4]
        residual[places] = b
        sums = np.zeros(3)
        for iteration in range(1, self.max_iterations + 1):
            # a power of two brings a source of any size into the range of the vectors
            exponent = int(np.clip(np.frexp(size)[1], -1000, 1000))
            z = self._cycle(residual, float(np.ldexp(1.0, -exponent)), self.vector_type)
            image[:] = 0.0  # the kernel leaves out the nodes without cells
            stencil_cg(
                *levels.arguments, float(np.ldexp(1.0, exponent)), z,
                direction, image, x, residual, sums,
            )  # fmt: skip
            size = float(np.sqrt(sums[2]))
            relative = size / norm
            self.residuals.append(relative)
            if relative <= self.rtol:
                self.iterations = iteration
                del residual, direction  # the peak of the memory is here
                return x[places]
        raise RuntimeError(
            f"the multigrid solve did not converge in {self.max_iterations} "
            f"iterations (relative residual {self.residuals[-1]:.2e})"
        )

    @sp.profile("patchwork.multigrid_solve", tags=PROFILE_TAGS)
    def solve(self, right_hand_side: Any) -> Any:
        """The unknowns for the right-hand side, to ``rtol``.

        A singular operator (no Dirichlet face) gets the right-hand side without its mean and
        gives the solution of zero volume-weighted mean. A CuPy right-hand side is solved on
        the device by the assembled multigrid.
        """
        size = self.unknowns.size
        if np.shape(right_hand_side) != (size,):
            raise ValueError(
                f"expected a right-hand side of length {size}, got "
                f"{np.shape(right_hand_side)}"
            )
        if self._replaced or xp.is_gpu(right_hand_side):
            solver = self.assembled
            result = solver.solve(right_hand_side)
            self.iterations, self.residuals = solver.iterations, solver.residuals
            return result
        b = np.asarray(right_hand_side, dtype=float)
        if self.singular:
            b = b - b.mean()
        self.iterations = 0
        self.residuals = []
        norm = float(np.linalg.norm(b))
        if norm == 0.0:
            return np.zeros(b.size)
        x = self.history.solve(
            b,
            norm,
            self.rtol,
            self.product,
            lambda rest, size: self._conjugate_gradients(rest, size, norm),
        )
        if self.singular:
            x -= (self._volumes @ x) / float(self._volumes.sum())
        return x

    def __getattr__(self, name: str) -> Any:
        """The attributes that only the assembled multigrid has."""
        if name in _ASSEMBLED:
            return getattr(self.assembled, name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )
