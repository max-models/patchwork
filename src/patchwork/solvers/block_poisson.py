r"""The nodal Poisson solve of a uniform grid split into blocks over the ranks.

`NodalPoisson` numbers every node of its mesh on every rank: right for a patch
hierarchy, whose patches any rank may need, but on a large uniform grid split
over many ranks every rank then holds arrays of the whole grid.
`BlockPoisson` solves the same operator with no array larger than a rank's
block. The grid's nodes are split as an `mpiarray.Layout` splits them (blocks
along every axis, the ranks row-major over the process grid). Every rank
builds a `NodalPoisson` on its own block grown by one layer of the
neighbours' nodes (the *ghost* layer), with a natural (zero-flux) condition on
the faces between blocks. The equation of a node of its block reaches only
the next nodes (also across a cut edge to a body), so its row there is the row
of the whole grid. The ghost layer's rows are dropped, and the rows of the
block are numbered as the layout numbers the nodes, rank after rank and
C-ordered in each block (as mpiarray and a PETSc DMDA number them). A node
without an equation (a Dirichlet face, inside a body) gets the row of its
prescribed value. The rows are solved by a geometric multigrid split as the
grid is (`BlockMultigrid`, also on the GPU; the default), by PETSc
(`PetscSystem`) or, on a box without bodies, by distributed transforms
(`BlockFFT`, a direct solve).

The source and the potential are the rank's block of the grid: what the
`DistributedArray` of a field split by the same layout holds without its halos.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import cunumpy as xp
import numpy as np
import scipy.sparse as sparse
from maybempi import MPI
from methodcard import method

from patchwork.mesh.hierarchy import AMRHierarchy
from patchwork.solvers.backends import (
    Backend,
    DeviceOperators,
    LinearSystem,
    PetscBackend,
)
from patchwork.solvers.block_fft import BlockFFT, BlockFFTBackend
from patchwork.solvers.block_multigrid import BlockMultigridBackend, layout_rows
from patchwork.solvers.nodal_poisson import NodalPoisson
from patchwork.spaces.boundaries import (
    Dirichlet,
    EmbeddedDirichlet,
    EmbeddedNeumann,
    Neumann,
    faces_of,
)


class _AssembleOnly(Backend):
    """A backend that solves nothing: the block's `NodalPoisson` only assembles."""

    name = "assemble-only"

    def unsupported(self, system: LinearSystem) -> str | None:
        """Every system: a block with only natural faces is singular, the grid is not."""
        return None

    def setup(self, system: LinearSystem) -> Any:
        """Nothing to set up."""
        return None


def _wrapped(
    inside: Callable[[np.ndarray], Any],
    lower: np.ndarray,
    length: np.ndarray,
    axes: Sequence[int],
) -> Callable[[np.ndarray], Any]:
    """``inside`` of points mapped back into the grid along the periodic ``axes``."""

    def test(points: np.ndarray) -> Any:
        points = np.array(points, dtype=float)
        for axis in axes:
            points[axis] = lower[axis] + np.mod(
                points[axis] - lower[axis], length[axis]
            )
        return inside(points)

    return test


def default_backend() -> BlockMultigridBackend:
    """The block multigrid (`BlockMultigrid`): faster than PETSc's BoomerAMG here.

    Measured on 1–4 ranks (Dirichlet faces, with and without a body): 3D grids
    of 65³ and 129³ nodes solve in 0.4–0.6 of PETSc's time, 2D grids of 1025²
    nodes in about the same time. `PetscBackend` stays the choice for PETSc's
    own solvers and options.
    """
    return BlockMultigridBackend()


@method(
    equations={
        "rows": r"A_{ij} \text{ of the block's nodes } i \text{ from a NodalPoisson on the block and one ghost layer, natural faces between blocks}",
        "fixed": r"s\,\phi_i = s\,g_i \text{ for a prescribed node } (s \text{ the block's median diagonal})",
        "solve": r"\text{PETSc (CG or GMRES, BoomerAMG) or BlockMultigrid, the solution kept on the block}",
    },
    assumptions=(
        "one uniform level, lumped mass, no `inner` faces; the operator is that of `NodalPoisson` on the whole grid",
        "an equation reaches the next nodes only: one ghost layer suffices, also next to a body",
        "no array larger than a rank's block with its ghost layer",
    ),
)
class BlockPoisson:
    r"""Solve $-\nabla^2\phi = f$ on a uniform grid split into blocks (see the module).

    ``layout`` is the `mpiarray.Layout` of the grid's nodes: its shape is the
    number of nodes per axis (on a periodic axis without the copy of the
    first node), and every rank solves for the nodes of its block. ``bounds``
    are the physical bounds of every axis, from the first to the last node
    (on a periodic axis to the first node's copy). ``periodic``,
    ``geometry`` (``"cylindrical"``: the r–z plane, the radius the first
    axis, `NodalPoisson`'s ``metric="cylindrical"``), ``faces``,
    ``embedded`` and ``min_fraction`` are those of `AMRHierarchy` and
    `NodalPoisson`; a cylindrical grid that reaches the axis takes no
    condition on ``x_lower``. ``backend`` is a `PetscBackend` (its tolerance
    and options), a `BlockMultigridBackend` (the default,
    `default_backend`) or a `BlockFFTBackend` (a Cartesian box without
    bodies, both faces of every axis that is not periodic of one kind:
    `BlockFFT`; refused with a `ValueError` otherwise). ``axes`` gives, for every axis of the solve (the order of
    ``bounds``, ``periodic`` and the faces), the axis of the layout it is:
    ``(1, 0)`` solves an r–z plane whose layout has the radius second. The
    source and the potential are in the layout's order. Collective over
    ``layout.comm``.

    Attributes:
        layout: The layout of the nodes.
        block: The `NodalPoisson` of this rank's block with its ghost layer.
        matrix: This rank's rows of the operator over all nodes, in the
            layout's numbering (a row of a prescribed node is its diagonal).
        system: The `PetscSystem`, `BlockMultigrid` or `BlockFFT` that solves it.
        num_unknowns: The number of nodes with an equation, over all ranks.
    """

    def _block_hierarchy(self) -> None:
        """The hierarchy of the block with its ghost layer, and its faces."""
        layout = self.layout
        lower = np.asarray([b[0] for b in self._bounds], dtype=float)
        spacing = self._spacing
        split = [layout.process_grid[a] > 1 for a in self._axes]
        first, last, periodic, faces = [], [], [], {}
        self._artificial: set[str] = set()
        known = list(faces_of(layout.ndim))
        for axis, ((start, stop), n) in enumerate(
            zip(self._index_bounds, self._shape, strict=True)
        ):
            if not split[axis]:
                first.append(0)
                last.append(n if self._periodic[axis] else n - 1)
                periodic.append(self._periodic[axis])
                artificial = (False, False)
            elif self._periodic[axis]:
                first.append(start - 1)
                last.append(stop)
                periodic.append(False)
                artificial = (True, True)
            else:
                first.append(max(start - 1, 0))
                last.append(min(stop, n - 1))
                periodic.append(False)
                artificial = (start > 0, stop < n)
            if periodic[-1]:
                continue
            for side, face in enumerate(known[2 * axis : 2 * axis + 2]):
                if artificial[side]:
                    faces[face] = Neumann(0.0)
                    self._artificial.add(face)
                elif axis == 0 and side == 0 and self._on_axis:
                    continue  # the axis: no condition
                else:
                    faces[face] = self._faces.get(face, Dirichlet(0.0))
        self._first = np.asarray(first, dtype=np.int64)
        cells = tuple(int(b - a) for a, b in zip(first, last, strict=True))
        self._hierarchy = AMRHierarchy(
            base_shape=cells,
            bounds=tuple(
                (lower[a] + first[a] * spacing[a], lower[a] + last[a] * spacing[a])
                for a in range(layout.ndim)
            ),
            periodic=tuple(periodic),
            comm=MPI.COMM_SELF,
            geometry=self._geometry,
        )
        self._block_faces = faces
        self._wrap_axes = [
            a for a in range(layout.ndim) if split[a] and self._periodic[a]
        ]

    def _bodies(self) -> list[EmbeddedDirichlet | EmbeddedNeumann]:
        """The bodies, their ``inside`` mapped back into the grid on split periodic axes."""
        if not self._wrap_axes:
            return list(self._embedded)
        lower = np.asarray([b[0] for b in self._bounds], dtype=float)
        length = np.asarray([b[1] - b[0] for b in self._bounds], dtype=float)
        from dataclasses import replace

        return [
            replace(body, inside=_wrapped(body.inside, lower, length, self._wrap_axes))
            for body in self._embedded
        ]

    def _block_multigrid(self, backend: BlockMultigridBackend) -> Any:
        """The `BlockMultigrid` of the rows."""
        from patchwork.solvers.block_multigrid import BlockMultigrid

        layout = self.layout
        periodic = [False] * layout.ndim
        for axis, layout_axis in enumerate(self._axes):
            periodic[layout_axis] = self._periodic[axis]
        return BlockMultigrid(
            self.matrix,
            equation=self._equation,
            shape=tuple(int(n) for n in layout.shape),
            periodic=periodic,
            cuts=layout.bounds,
            process_grid=layout.process_grid,
            comm=layout.comm,
            symmetric=not self._embedded,
            **backend.options,
        )

    def _block_fft(self, backend: BlockFFTBackend, diagonal: float) -> BlockFFT:
        """The `BlockFFT` of the rows; raises where the transforms do not apply."""
        layout = self.layout
        kinds = self.axis_kinds()
        reason = BlockFFTBackend.refuses(
            kinds,
            geometry=self._geometry,
            bodies=len(self._embedded),
            shape=self._shape,
            size=layout.comm.Get_size(),
            grid=[layout.process_grid[a] for a in self._axes],
        )
        if reason is not None:
            raise ValueError(reason)
        layout_kinds: list[str] = [""] * layout.ndim
        layout_spacing = [0.0] * layout.ndim
        for axis, layout_axis in enumerate(self._axes):
            layout_kinds[layout_axis] = str(kinds[axis])
            layout_spacing[layout_axis] = float(self._spacing[axis])
        volumes = np.zeros(self._equation.size)
        block = self.block
        volumes[self._equation] = block.volumes[block.free[self._position]]
        return BlockFFT(
            layout,
            layout_kinds,
            layout_spacing,
            volumes,
            self._equation,
            diagonal,
            workers=backend.workers,
            precision=backend.precision,
        )

    def _assemble(self) -> None:
        """This rank's rows over all nodes, in the layout's numbering."""
        layout = self.layout
        block = self.block
        nodes = block.nodes
        shape = np.asarray(self._shape, dtype=np.int64)
        grid_index = nodes.lattice.astype(np.int64) + self._first
        start = np.asarray([b[0] for b in self._index_bounds], dtype=np.int64)
        stop = np.asarray([b[1] for b in self._index_bounds], dtype=np.int64)
        owned = np.all((grid_index >= start) & (grid_index < stop), axis=1)
        grid_index = np.mod(grid_index, shape)
        axes = list(self._axes)

        def numbered(index: np.ndarray) -> np.ndarray:
            # the layout's axes are the block's in the order ``axes`` gives
            in_layout = np.empty_like(index)
            in_layout[:, axes] = index
            return layout_rows(in_layout, layout.bounds, layout.process_grid)

        rows = numbered(grid_index)
        offset = int(numbered(start[None, :])[0])
        local = int(np.prod(stop - start))
        # this rank's nodes, in the order of its rows
        order = np.empty(local, dtype=np.int64)
        mine = np.nonzero(owned)[0]
        order[rows[mine] - offset] = mine
        self._order = order

        free_position = np.full(nodes.num_nodes, -1, dtype=np.int64)
        free_position[block.free] = np.arange(block.free.size)
        position = free_position[order]
        equation = position >= 0
        self._equation = equation
        self._position = position[equation]
        matrix = block.matrix[self._position].tocoo()
        columns = rows[block.unknowns][matrix.col]
        diagonal = block.matrix.diagonal()[self._position]
        scale = float(np.median(np.abs(diagonal))) if diagonal.size else 1.0
        self._scale = scale
        fixed_rows = np.nonzero(~equation)[0]
        row_numbers = np.nonzero(equation)[0][matrix.row]
        total = int(np.prod(shape))
        self.matrix = sparse.csr_matrix(
            (
                np.concatenate((matrix.data, np.full(fixed_rows.size, scale))),
                (
                    np.concatenate((row_numbers, fixed_rows)),
                    np.concatenate((columns, fixed_rows + offset)),
                ),
            ),
            shape=(local, total),
        )
        comm = layout.comm
        self.num_unknowns = int(comm.allreduce(int(equation.sum()), op=MPI.SUM))
        anchored = comm.allreduce(int(block._anchored), op=MPI.MAX)
        if not anchored:
            raise ValueError(
                "the Poisson operator is singular: without a Dirichlet face or "
                "a fixed body the potential is only known up to a constant"
            )
        if isinstance(self._backend, BlockMultigridBackend):
            self.system = self._block_multigrid(self._backend)
            return
        if isinstance(self._backend, BlockFFTBackend):
            self.system = self._block_fft(self._backend, diagonal=scale)
            return
        from patchwork.solvers.distributed import PetscSystem

        self.system = PetscSystem(
            self.matrix,
            comm,
            symmetric=not self._embedded,
            options=self._backend.options,
            prefix=self._backend.prefix,
            rtol=self._backend.rtol,
        )

    def _update_values(self) -> None:
        """The prescribed values of this rank's nodes and the constant of its rows."""
        block = self.block
        equation = self._equation
        # per row: the weight of the source and the constant (the prescribed value)
        load = np.zeros(equation.size)
        load[equation] = block.volumes[block.free[self._position]]
        constant = np.empty(equation.size)
        constant[equation] = block.constant[self._position]
        constant[~equation] = self._scale * block.values[self._order[~equation]]
        # one tuple per set of values: its device copy is made once
        self._rhs_arrays = (load, constant)

    def __init__(
        self,
        layout: Any,
        bounds: Sequence[Sequence[float]],
        *,
        periodic: Sequence[bool] | None = None,
        geometry: str = "cartesian",
        faces: Mapping[str, Dirichlet | Neumann] | None = None,
        embedded: Sequence[EmbeddedDirichlet | EmbeddedNeumann] = (),
        min_fraction: float = 1.0e-3,
        backend: PetscBackend | BlockMultigridBackend | BlockFFTBackend | None = None,
        axes: Sequence[int] | None = None,
    ) -> None:
        """Assemble this rank's rows and set up the distributed solve."""
        self.layout = layout
        ndim = layout.ndim
        self._axes = tuple(range(ndim)) if axes is None else tuple(int(a) for a in axes)
        if sorted(self._axes) != list(range(ndim)):
            raise ValueError(f"axes must order the {ndim} axes, got {self._axes}")
        self._shape = tuple(int(layout.shape[a]) for a in self._axes)
        self._index_bounds = tuple(layout.index_bounds[a] for a in self._axes)
        self._periodic = tuple(bool(p) for p in (periodic or (False,) * ndim))
        self._bounds = tuple(tuple(float(x) for x in b) for b in bounds)
        cells = [
            n if p else n - 1 for n, p in zip(self._shape, self._periodic, strict=True)
        ]
        self._spacing = np.asarray(
            [(b[1] - b[0]) / c for b, c in zip(self._bounds, cells, strict=True)]
        )
        self._geometry = geometry
        self._on_axis = geometry == "cylindrical" and self._bounds[0][0] == 0.0
        known = faces_of(ndim)
        unknown = set(faces or ()) - set(known)
        if unknown:
            raise ValueError(f"unknown faces {sorted(unknown)}; expected {list(known)}")
        self._faces = dict(faces or {})
        self._embedded = tuple(embedded)
        self._backend = backend if backend is not None else default_backend()
        self._device = DeviceOperators()
        self._block_hierarchy()
        self.block = NodalPoisson(
            self._hierarchy,
            faces=self._block_faces,
            embedded=self._bodies(),
            min_fraction=min_fraction,
            backend=_AssembleOnly(),
            metric="cylindrical" if geometry == "cylindrical" else "cartesian",
        )
        self._assemble()
        self._update_values()

    def axis_kinds(self) -> tuple[str | None, ...]:
        """Per axis of the solve: ``"periodic"``, ``"dirichlet"``, ``"neumann"`` or None (mixed faces)."""
        known = list(faces_of(self.layout.ndim))
        kinds: list[str | None] = []
        for axis, periodic in enumerate(self._periodic):
            if periodic:
                kinds.append("periodic")
                continue
            lower, upper = (
                self._faces.get(face, Dirichlet(0.0))
                for face in known[2 * axis : 2 * axis + 2]
            )
            if type(lower) is not type(upper):
                kinds.append(None)
            else:
                kinds.append("dirichlet" if isinstance(lower, Dirichlet) else "neumann")
        return tuple(kinds)

    def set_conditions(
        self,
        faces: Mapping[str, Dirichlet | Neumann] | None = None,
        body_values: Sequence[float] | None = None,
    ) -> None:
        """Change prescribed values without assembling again (`NodalPoisson.set_conditions`).

        Values given as functions (of the coordinates, or of a time the caller
        keeps) are evaluated again even when nothing is passed.
        """
        unknown = set(faces or ()) - set(faces_of(self.layout.ndim))
        if unknown:
            raise ValueError(f"unknown faces {sorted(unknown)}")
        self._faces.update(faces or {})
        # the grid's faces this block has: not those between blocks
        block_faces = {
            face: condition
            for face, condition in (faces or {}).items()
            if face in self._block_faces and face not in self._artificial
        }
        self._block_faces.update(block_faces)
        self.block.set_conditions(faces=block_faces, body_values=body_values)
        self._update_values()

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of this rank's block."""
        return tuple(int(b - a) for a, b in self.layout.index_bounds)

    def right_hand_side(self, source: Any) -> Any:
        """The right-hand side of this rank's rows for ``source`` on its block.

        A CuPy ``source`` gets a CuPy right-hand side, made on the device.
        """
        module = xp.get_array_module(source)
        source = module.asarray(source, dtype=float)
        if source.shape != self.shape:
            raise ValueError(
                f"expected a source of the block {self.shape}, got {source.shape}"
            )
        load, constant = self._rhs_arrays
        if xp.is_gpu(source):
            load, constant = self._device.array("right_hand_side", self._rhs_arrays)
        return load * source.reshape(-1) + constant  # load 0 on a prescribed row

    def solve(self, source: Any) -> Any:
        """The potential on this rank's block for ``source`` on it. Collective.

        With `BlockMultigridBackend` a CuPy ``source`` is
        solved on the device and gives a CuPy potential; PETSc solves on the
        host (two copies).
        """
        if isinstance(self.system, BlockFFT) and not xp.is_gpu(source):
            source = np.asarray(source)
            if source.dtype not in (np.float32, np.float64):
                source = source.astype(float)
            if source.shape != self.shape:
                raise ValueError(
                    f"expected a source of the block {self.shape}, got {source.shape}"
                )
            return self.system.solve_source(source, self._rhs_arrays).reshape(
                self.shape
            )
        rhs = self.right_hand_side(source)
        if xp.is_gpu(rhs) and not isinstance(self._backend, BlockMultigridBackend):
            return xp.to_cupy(self.solve(xp.to_numpy(source)))
        solution = self.system.solve_local(rhs)
        return solution.reshape(self.shape)
