r"""The direct solve of a uniform grid split into blocks over the ranks: transforms and lines.

`BlockPoisson` gives every rank the rows of its block. Where the grid is a box
without bodies, Cartesian, and every axis is periodic or has the same kind of
condition on both faces, the operator divided by the control volumes is the
difference Laplacian $-\sum_a \delta_a^2$ (as in `FFTSolver`). `BlockFFT`
solves it directly:

* An axis between Dirichlet faces (the one the blocks split most) is the
  *line* axis and the others are transformed: the real FFT on one
  periodic axis (half the modes, complex from then on), the complex FFT on the
  other periodic ones, the sine transform (DST-I) between Dirichlet faces and
  the cosine transform (DCT-I) between Neumann faces. Every mode
  $\mathbf{k}$ is then one tridiagonal system along the line axis,
  $(-\phi_{i-1} + 2\phi_i - \phi_{i+1}) / h^2 + \lambda_\mathbf{k}\,\phi_i = g_i$.
  Every rank solves its rows of every mode by the Thomas algorithm with zero
  beyond its ends, and adds the responses to the values just beyond them
  (computed once). Those values come from the first and last row of every
  rank along the line (one ``Allgather`` of two rows) and the inverse of a
  system of ``2 p`` unknowns per mode for ``p`` ranks along the line, also
  computed once. The line axis is never moved.

A transform needs its axis whole on a rank. An axis the blocks split is moved
to a *pencil* (that axis whole, the line axis cut as in the blocks, the others
split over the remaining ranks) and back, by `mpiarray.RedistributePlan`: one
``Alltoallv`` each, its buffers kept between solves.

With ``precision="single"`` the transforms, the moves and the lines run in 32-bit
floats (complex64 after the real FFT), which halves what they read, write and send;
the right-hand side, the system of the lines' ends and the solution stay 64-bit. The
potential is then exact to a few 1e-7 of its range, far below the noise of a
particle code's charge density.

On the 65 x 64 x 64 nodes of a slab split 2 x 1 x 2 over 4 ranks (Dirichlet x,
periodic y and z), a solve takes the real FFT along y in the blocks, one move
to the pencil of z and back, the FFT along z there and the lines along x: two
moves of half a block, where transforming every axis took four of a block.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import mpiarray as mpa
import numpy as np
import scipy.fft
import scope_profiler as sp
from methodcard import method

from patchwork._profiling import PROFILE_TAGS
from patchwork.kernels.line_correct import kernel as line_correct
from patchwork.kernels.line_sweep import kernel as line_sweep
from patchwork.kernels.solve_source import kernel as solve_source
from patchwork.solvers.backends import Backend, LinearSystem

#: The kinds of an axis that `BlockFFT` solves.
KINDS = ("periodic", "dirichlet", "neumann")

#: The float type of the transforms, the moves and the lines, per ``precision``.
PRECISIONS = {"double": np.float64, "single": np.float32}


def _eigenvalues(
    kind: str, nodes: int, spacing: float, real: bool = False
) -> np.ndarray:
    """The eigenvalue of every index of an axis after its transform.

    Between Dirichlet faces the ``nodes - 2`` inner nodes have the sine modes
    ``k = 1 .. cells - 1`` (zero on the face nodes, which the transform leaves
    alone), between Neumann faces all ``cells + 1`` nodes the cosine modes
    ``k = 0 .. cells``; on a periodic axis the ``n`` nodes (the copy of the
    first excluded) have ``sin^2(pi k / n)``, only ``n // 2 + 1`` of them after
    a real FFT (``real``).
    """
    if kind == "periodic":
        count = nodes // 2 + 1 if real else nodes
        return (4.0 / spacing**2) * np.sin(np.pi * np.arange(count) / nodes) ** 2
    cells = nodes - 1
    values = (4.0 / spacing**2) * np.sin(0.5 * np.pi * np.arange(nodes) / cells) ** 2
    if kind == "dirichlet":
        values[[0, -1]] = 0.0
    return values


def _factor(
    diagonal: np.ndarray, rows: int, off: float
) -> tuple[np.ndarray, np.ndarray]:
    """The Thomas factors of ``rows`` rows ``(off, d, off)`` per mode, zero beyond the ends.

    ``diagonal`` is ``d`` per mode. Returns the eliminated upper diagonal and the
    inverse pivots, each ``(rows, modes)``.
    """
    upper = np.empty((rows, diagonal.size))
    inverse = np.empty((rows, diagonal.size))
    pivot = diagonal
    for row in range(rows):
        if row:
            pivot = diagonal - off * upper[row - 1]
        inverse[row] = 1.0 / pivot
        upper[row] = off * inverse[row]
    return upper, inverse


def _sweep(
    data: np.ndarray, upper: np.ndarray, inverse: np.ndarray, off: float
) -> None:
    """Solve the factored rows for ``data`` (``(rows, modes)``, real) in place."""
    data[0] *= inverse[0]
    for row in range(1, data.shape[0]):
        data[row] -= off * data[row - 1]
        data[row] *= inverse[row]
    for row in range(data.shape[0] - 2, -1, -1):
        data[row] -= upper[row] * data[row + 1]


def _cuts(length: int, parts: int) -> tuple[int, ...] | None:
    """The near-even cut points of an axis, as `mpiarray.Layout` cuts it; None for one part."""
    if parts == 1:
        return None
    return tuple(mpa.chunk_bounds(length, parts, i)[0] for i in range(parts)) + (
        length,
    )


def _keeps_cut(
    kinds: Sequence[str | None], shape: Sequence[int], grid: Sequence[int], line: int
) -> bool:
    """Whether every pencil can keep the blocks' cut of the ``line`` axis (`BlockFFT._pencil`).

    The other axes of a pencil then share the ranks beside the line's, which
    needs a node (or a mode of the real FFT's half spectrum) for each, and
    every rank along the line a node between its Dirichlet faces.
    """
    if shape[line] < 2 * grid[line]:
        return False
    ranks = int(np.prod(grid)) // grid[line]
    nodes = [
        n // 2 + 1 if kind == "periodic" else n
        for n, kind in zip(shape, kinds, strict=True)
    ]
    for axis in range(len(shape)):
        rest = [a for a in range(len(shape)) if a not in (axis, line)]
        if axis == line or grid[axis] == 1 or not rest:
            continue
        counts = mpa.process_grid(ranks, len(rest), range(len(rest)))
        if any(nodes[a] < count for a, count in zip(rest, counts, strict=True)):
            return False
    # two axes: the pencil of the other axis has no axis left to split over the ranks beside
    return len(shape) != 2 or ranks == 1


@method(
    equations={
        "scaled": r"V^{-1} A\,\phi = V^{-1} b, \qquad V^{-1} A = -\sum_a \delta^2_a",
        "transforms": r"\text{real and complex FFT (periodic), DST-I (Dirichlet), DCT-I (Neumann)}",
        "lines": r"\big(-\phi_{i-1} + 2\phi_i - \phi_{i+1}\big)/h^2 + \lambda_\mathbf{k}\phi_i = \hat g_{\mathbf{k},i}",
        "split_lines": r"\phi = y + \phi_\text{left}\, v + \phi_\text{right}\, w \text{ on every rank, the ends from } 2p \text{ unknowns per mode}",
    },
    assumptions=(
        "one uniform level, Cartesian, no bodies; both faces of a non-periodic axis of one kind",
        "a direct solve: the potential of the whole grid's operator to round-off",
        "every rank along the line axis holds a node between its faces; every pencil has a node per rank",
    ),
)
class BlockFFT:
    r"""The rows of a `BlockPoisson` solved by transforms and lines (see the module).

    Built by `BlockPoisson` with `BlockFFTBackend`. ``layout`` is the layout
    of the nodes, ``kinds`` and ``spacing`` per axis of the layout,
    ``volumes`` the control volume of every row of this rank (zero on a
    prescribed row), ``equation`` whether a row is an equation, and
    ``scale`` the diagonal of a prescribed row, ``precision`` the float
    type of the transforms, the moves and the lines (`PRECISIONS`).
    Collective over ``layout.comm``.

    Attributes:
        line: The axis solved by lines.
        moves: The moves (``Alltoallv``) of one solve.
        iterations: Always 0: a direct solve.
    """

    @staticmethod
    def _pencil(current: Any, axis: int, line: int) -> Any:
        """The layout with ``axis`` whole and the line axis cut as in ``current`` where it can be."""
        shape = current.shape
        comm = current.comm
        size = comm.Get_size()
        rest = [a for a in range(len(shape)) if a not in (axis, line)]
        if rest:
            parts = current.process_grid[line]
            grid = mpa.process_grid(size // parts, len(rest), range(len(rest)))
            cuts: list[Any] = [None] * len(shape)
            cuts[line] = current.bounds[line] if parts > 1 else None
            for a, count in zip(rest, grid, strict=True):
                cuts[a] = _cuts(shape[a], count)
            try:
                return mpa.Layout(shape, comm=comm, bounds=cuts, halo=0)
            except ValueError:
                pass  # an axis with fewer nodes than ranks: split them all
        split = [a for a in range(len(shape)) if a != axis]
        return mpa.Layout(shape, comm=comm, split=split, halo=0)

    def _modes(
        self, final: Any, spacing: Sequence[float], real_axis: int | None
    ) -> None:
        """The modes' eigenvalues, the factored lines and the system of their ends."""
        ndim = len(self.shape)
        line = self.line
        bounds = final.index_bounds
        local = tuple(int(b - a) for a, b in bounds)
        total = np.zeros((1,) * ndim)
        for axis in range(ndim):
            if axis == line:
                continue
            values = _eigenvalues(
                self.kinds[axis], self.shape[axis], float(spacing[axis]),
                real=axis == real_axis,
            )[slice(*bounds[axis])]  # fmt: skip
            where: list[Any] = [None] * ndim
            where[axis] = slice(None)
            total = total + values[tuple(where)]
        others = local[:line] + local[line + 1 :]
        modes = np.broadcast_to(np.moveaxis(total, line, 0)[0], others).reshape(-1)
        if real_axis is not None:
            modes = np.repeat(modes, 2)  # the real and imaginary parts
        h = float(spacing[line])
        self._off = off = -1.0 / h**2
        start, stop = bounds[line]
        first, end = max(start, 1), min(stop, self.shape[line] - 1)
        if end <= first:
            raise ValueError(
                "every rank along the line axis needs a node between its Dirichlet faces"
            )
        self._rows = slice(first - start, end - start)
        upper, pivots = _factor(2.0 / h**2 + modes, end - first, off)
        self._upper = upper.astype(self._real)
        self._pivots = pivots.astype(self._real)
        parts = final.process_grid[line]
        self._parts = parts
        if parts == 1:
            return
        coord = final.process_coord
        rest = [a for a in range(ndim) if a != line]
        color = int(
            np.ravel_multi_index(
                tuple(coord[a] for a in rest),
                tuple(final.process_grid[a] for a in rest),
            )
        ) if rest else 0  # fmt: skip
        self._position = coord[line]
        self._line_comm = final.comm.Split(color, coord[line])
        count = modes.size
        # the responses of the rows to a value 1 just before and just after them
        unit = np.zeros((end - first, 2 * count))
        unit[0, :count] = -off
        unit[-1, count:] = -off
        _sweep(unit, np.tile(upper, 2), np.tile(pivots, 2), off)
        self._left = np.ascontiguousarray(unit[:, :count], dtype=self._real)
        self._right = np.ascontiguousarray(unit[:, count:], dtype=self._real)
        ends = np.stack(
            [unit[0, :count], unit[-1, :count], unit[0, count:], unit[-1, count:]]
        )
        everyone = np.empty((parts, 4, count))
        self._line_comm.Allgather(np.ascontiguousarray(ends), everyone)
        # per mode, the unknowns (first, last) of every rank along the line:
        # first_r - left_first_r last_{r-1} - right_first_r first_{r+1} = y first_r
        system = np.zeros((count, 2 * parts, 2 * parts))
        for r in range(parts):
            left_first, left_last, right_first, right_last = everyone[r]
            for k, (on_left, on_right) in enumerate(
                ((left_first, right_first), (left_last, right_last))
            ):
                row = 2 * r + k
                system[:, row, row] = 1.0
                if r > 0:
                    system[:, row, 2 * r - 1] = -on_left
                if r < parts - 1:
                    system[:, row, 2 * r + 2] = -on_right
        # a rank needs only the last end of the rank before it and the first of
        # the rank after it: those rows of the inverse, laid out (row, end, mode)
        r = self._position
        self._before = r > 0
        self._after = r < parts - 1
        needed = [2 * r - 1] * self._before + [2 * r + 2] * self._after
        inverse = np.linalg.inv(system)[:, needed, :]
        self._ends_rows = np.ascontiguousarray(
            np.moveaxis(inverse, 0, -1), dtype=self._real
        )
        self._gathered = np.empty((parts, 2, count), dtype=self._real)
        self._zeros = np.zeros(count, dtype=self._real)

    def __init__(
        self,
        layout: Any,
        kinds: Sequence[str],
        spacing: Sequence[float],
        volumes: np.ndarray,
        equation: np.ndarray,
        scale: float,
        workers: int | None = None,
        precision: str = "double",
    ) -> None:
        """Plan the transforms and the moves, and factor the lines."""
        if precision not in PRECISIONS:
            raise ValueError(
                f"precision {precision!r}: expected one of {tuple(PRECISIONS)}"
            )
        self.precision = precision
        self._real = np.dtype(PRECISIONS[precision])
        self._complex = np.result_type(self._real, np.complex64)
        shape = tuple(int(n) for n in layout.shape)
        ndim = len(shape)
        self.shape = shape
        self.kinds = tuple(kinds)
        self.workers = workers
        self.iterations = 0
        comm = layout.comm
        grid = tuple(int(g) for g in layout.process_grid)
        dirichlet = [a for a in range(ndim) if self.kinds[a] == "dirichlet"]
        if not dirichlet:
            raise ValueError("the block FFT needs an axis between Dirichlet faces")
        # the axis the blocks split most, of those that every pencil can cut
        size = comm.Get_size()
        wide = [
            a
            for a in dirichlet
            if shape[a] >= 2 * size or _keeps_cut(self.kinds, shape, grid, a)
        ] or dirichlet
        line = max(wide, key=lambda a: (grid[a], -a))
        self.line = line
        self._block_shape = tuple(int(b - a) for a, b in layout.index_bounds)
        current = mpa.Layout(shape, comm=comm, bounds=layout.bounds, halo=0)
        others = [a for a in range(ndim) if a != line]
        # the sine and cosine transforms while the data is real, the axes that
        # need no move first: the real FFT halves what the moves carry
        order = sorted(others, key=lambda a: (grid[a] > 1, self.kinds[a] == "periodic"))
        steps: list[tuple] = []
        dtype: Any = self._real
        real_axis = None
        for axis in order:
            if current.process_grid[axis] > 1:
                pencil = self._pencil(current, axis, line)
                steps.append(("move", mpa.RedistributePlan(current, pencil, dtype)))
                current = pencil
            real = self.kinds[axis] == "periodic" and real_axis is None
            steps.append(("transform", axis, self.kinds[axis], shape[axis], real))
            if real:
                real_axis = axis
                dtype = self._complex
                half = list(current.shape)
                half[axis] = shape[axis] // 2 + 1
                cuts: list[Any] = list(current.bounds)
                cuts[axis] = None
                current = mpa.Layout(tuple(half), comm=comm, bounds=cuts, halo=0)
        self._forward = steps
        self._backward = [
            ("move", step[1].reverse()) if step[0] == "move" else step
            for step in reversed(steps)
        ]
        self.moves = 2 * sum(step[0] == "move" for step in steps)
        self._modes(current, spacing, real_axis)
        volumes = np.asarray(volumes, dtype=float).reshape(-1)
        self._inverse_volumes = np.zeros(volumes.size)
        np.divide(1.0, volumes, out=self._inverse_volumes, where=volumes > 0.0)
        self._fixed = np.flatnonzero(~np.asarray(equation, dtype=bool).reshape(-1))
        self._scale = float(scale)
        self._source_arrays: tuple | None = None

    def _transform(
        self,
        data: np.ndarray,
        axis: int,
        kind: str,
        nodes: int,
        real: bool,
        inverse: bool,
    ) -> np.ndarray:
        """One axis's transform, or its inverse, on a local array that holds the axis whole."""
        workers = self.workers
        if kind == "periodic":
            if real:
                if inverse:
                    return np.asarray(
                        scipy.fft.irfft(data, n=nodes, axis=axis, workers=workers)
                    )
                return np.asarray(scipy.fft.rfft(data, axis=axis, workers=workers))
            transform = scipy.fft.ifft if inverse else scipy.fft.fft
            return np.asarray(
                transform(data, axis=axis, workers=workers, overwrite_x=True)
            )
        if kind == "dirichlet":
            inner = [slice(None)] * data.ndim
            inner[axis] = slice(1, -1)
            transform = scipy.fft.idst if inverse else scipy.fft.dst
            data[tuple(inner)] = transform(
                data[tuple(inner)], type=1, axis=axis, workers=workers
            )
            return data
        transform = scipy.fft.idct if inverse else scipy.fft.dct
        return np.asarray(
            transform(data, type=1, axis=axis, workers=workers, overwrite_x=True)
        )

    def _solve_lines(self, data: np.ndarray) -> np.ndarray:
        """Every mode of ``data`` (the last layout's block) solved along the line axis."""
        line = self.line
        moved = np.ascontiguousarray(np.moveaxis(data, line, 0))
        flat = moved.reshape(moved.shape[0], -1)
        if np.iscomplexobj(flat):
            flat = flat.view(self._real)
        flat[: self._rows.start] = 0.0  # the Dirichlet faces
        flat[self._rows.stop :] = 0.0
        rows = flat[self._rows]
        line_sweep(
            rows.reshape(-1),
            self._upper.reshape(-1),
            self._pivots.reshape(-1),
            self._off,
            rows.shape[1],
        )
        if self._parts > 1:
            gathered = self._gathered
            self._line_comm.Allgather(np.stack([rows[0], rows[-1]]), gathered)
            # the values beyond this rank's ends, per mode
            ends = np.einsum(
                "ijm,jm->im",
                self._ends_rows,
                gathered.reshape(-1, gathered.shape[-1]),
            )
            line_correct(
                rows.reshape(-1),
                self._left.reshape(-1),
                self._right.reshape(-1),
                ends[0] if self._before else self._zeros,
                ends[-1] if self._after else self._zeros,
            )
        return moved if line == 0 else np.moveaxis(moved, 0, line)

    def _run(self, data: np.ndarray, steps: list[tuple], inverse: bool) -> np.ndarray:
        """The moves and transforms of ``steps`` in order."""
        for step in steps:
            if step[0] == "move":
                with sp.region("patchwork.block_fft_move", tags=PROFILE_TAGS):
                    data = step[1].execute(np.ascontiguousarray(data))
            else:
                with sp.region("patchwork.block_fft_transform", tags=PROFILE_TAGS):
                    data = self._transform(data, *step[1:], inverse=inverse)
        return data

    def _solve_scaled(self, data: np.ndarray) -> np.ndarray:
        """The solution of the equation rows for ``data``, the right-hand side over the volumes."""
        data = data.astype(self._real, copy=False).reshape(self._block_shape)
        data = self._run(data, self._forward, inverse=False)
        with sp.region("patchwork.block_fft_lines", tags=PROFILE_TAGS):
            data = self._solve_lines(data)
        data = self._run(data, self._backward, inverse=True)
        return np.ascontiguousarray(data, dtype=float).reshape(-1)

    @sp.profile("patchwork.block_fft_solve", tags=PROFILE_TAGS)
    def solve_local(self, right_hand_side: np.ndarray) -> np.ndarray:
        """The solution of this rank's rows for their right-hand side. Collective."""
        rhs = np.asarray(right_hand_side, dtype=float).reshape(-1)
        solution = self._solve_scaled(rhs * self._inverse_volumes)
        solution[self._fixed] = rhs[self._fixed] / self._scale
        return solution

    @sp.profile("patchwork.block_fft_solve", tags=PROFILE_TAGS)
    def solve_source(self, source: np.ndarray, arrays: tuple) -> np.ndarray:
        """`solve_local` of the right-hand side ``load * source + constant``. Collective.

        ``source`` is a NumPy array of the block, of 32- or 64-bit floats. ``arrays``
        is ``(load, constant)``, with ``load`` zero on a prescribed row:
        their products with the inverse volumes are kept while ``arrays`` is the
        same tuple, and the right-hand side is never made.
        """
        if arrays is not self._source_arrays:
            load, constant = arrays
            self._source_load = load * self._inverse_volumes
            self._source_constant = constant * self._inverse_volumes
            self._fixed_values = constant[self._fixed] / self._scale
            self._source_arrays = arrays
        data = np.empty(self._source_load.size)
        solve_source(
            data, source.reshape(-1), self._source_load, self._source_constant, 0
        )
        solution = self._solve_scaled(data)
        solution[self._fixed] = self._fixed_values
        return solution


class BlockFFTBackend(Backend):
    """`BlockFFT` for `BlockPoisson`: a direct, distributed solve of a box without bodies.

    Only for `BlockPoisson` (its ``backend``): a `NodalPoisson` takes
    `FFTBackend`. ``workers`` is passed to `scipy.fft` (threads per
    transform); ``precision`` is ``"double"`` or ``"single"`` (`BlockFFT`: the
    transforms, the moves and the lines in 32-bit floats, about twice as fast,
    the potential exact to a few 1e-7 of its range). `BlockPoisson` raises where it does not apply (`refuses`).
    """

    name = "block-fft"
    device = False

    def __init__(self, workers: int | None = None, precision: str = "double") -> None:
        """Keep the options."""
        if precision not in PRECISIONS:
            raise ValueError(
                f"precision {precision!r}: expected one of {tuple(PRECISIONS)}"
            )
        self.workers = workers
        self.precision = precision

    def unsupported(self, system: LinearSystem) -> str | None:
        """Every `NodalPoisson` system: this backend solves a `BlockPoisson`."""
        return "BlockFFTBackend solves a BlockPoisson, not a NodalPoisson"

    def setup(self, system: LinearSystem) -> Any:  # pragma: no cover - refused
        """Not for a `NodalPoisson`."""
        raise ValueError(self.unsupported(system))

    @staticmethod
    def refuses(
        kinds: Sequence[str | None],
        *,
        geometry: str = "cartesian",
        bodies: int = 0,
        shape: Sequence[int] = (),
        size: int = 1,
        grid: Sequence[int] = (),
    ) -> str | None:
        """Why the block FFT does not apply to a grid, or None.

        ``kinds`` per axis (``None`` for different kinds of faces), the number
        of embedded ``bodies``, the nodes per axis ``shape``, the ranks
        ``size`` and how many of them the blocks have along each axis,
        ``grid``. An axis between Dirichlet faces is solved by lines: every rank
        along it needs a node between the faces. The pencils keep the blocks'
        cut of that axis where the other axes have nodes for the ranks beside
        it; else, or without ``grid``, a pencil may cut it over all ranks, which
        takes ``2 size`` nodes.
        A pencil may split the other axes over all ranks, so the product of
        every set of all but one axis must reach ``size``.
        """
        if bodies:
            return "the block FFT takes no embedded bodies"
        if geometry != "cartesian":
            return "the block FFT needs Cartesian coordinates"
        if any(kind not in KINDS for kind in kinds):
            return (
                "the block FFT needs the same kind of condition (Dirichlet or "
                "Neumann) on both faces of an axis that is not periodic"
            )
        if "dirichlet" not in kinds:
            return "the block FFT needs an axis between Dirichlet faces"
        for axis in range(len(shape)):
            others = [int(n) for a, n in enumerate(shape) if a != axis]
            if others and int(np.prod(others)) < size:
                return f"a pencil of axis {axis} has fewer nodes than the {size} ranks"
        lines = [a for a in range(len(shape)) if kinds[a] == "dirichlet"]
        if lines and not any(
            shape[a] >= 2 * size or (grid and _keeps_cut(kinds, shape, grid, a))
            for a in lines
        ):
            return f"every axis between Dirichlet faces has fewer than 2 x {size} nodes"
        return None

    def __repr__(self) -> str:
        """The backend with its options."""
        return (
            f"BlockFFTBackend(workers={self.workers!r}, precision={self.precision!r})"
        )
