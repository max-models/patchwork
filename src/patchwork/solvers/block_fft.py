r"""The FFT solve of a uniform grid split into blocks over the ranks.

`BlockPoisson` gives every rank the rows of its block. Where the grid is a box
without bodies, Cartesian, and every axis is periodic or has the same kind of
condition on both faces, the operator divided by the control volumes is the
difference Laplacian, which real transforms of the axes diagonalize (as in
`FFTSolver`): the sine transform (DST-I) between Dirichlet faces, the cosine
transform (DCT-I) between Neumann faces and the Hartley transform on a
periodic axis. The Hartley transform is real and diagonalizes the periodic
second difference since its eigenvalues are even in the wave number, so the
data stays real and of the grid's shape through the whole solve.

A transform needs its axis whole on a rank. `BlockFFT` moves the data from the
blocks to *pencils*, one per split axis: the layout with that axis unsplit and
the others split over all ranks, with one ``Alltoallv``
(`mpiarray.DistributedArray.redistribute`) per move. The axes the blocks do
not split are transformed in the blocks. The forward transforms go
block -> pencil of the first split axis -> ... -> pencil of the last, the
division by the eigenvalues happens there, and the inverse transforms come
back the same way: ``2 s`` moves for ``s`` split axes, each of a block's size.
Nothing is gathered and no array is larger than a block.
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
from patchwork.solvers.backends import Backend, LinearSystem

#: The kinds of an axis that `BlockFFT` transforms.
KINDS = ("periodic", "dirichlet", "neumann")


def _hartley(data: np.ndarray, axis: int, workers: int | None) -> np.ndarray:
    """The discrete Hartley transform along ``axis``: ``Re F - Im F`` of the DFT ``F``.

    From the real FFT ``r`` times ``1 + i``, whose real part is ``Re r - Im r``
    (the wave numbers up to ``n // 2``) and imaginary part ``Re r + Im r`` (those
    above, mirrored: ``H_{n-k}``). Its own inverse up to a factor ``n``.
    """
    n = data.shape[axis]
    half: Any = scipy.fft.rfft(data, axis=axis, workers=workers)
    half *= 1.0 + 1.0j
    out = np.empty(data.shape)
    head = [slice(None)] * data.ndim
    head[axis] = slice(0, half.shape[axis])
    out[tuple(head)] = half.real
    count = n - half.shape[axis]  # the wave numbers above n // 2
    if count:
        tail = [slice(None)] * data.ndim
        tail[axis] = slice(n - count, n)
        mirror = [slice(None)] * data.ndim
        mirror[axis] = slice(count, 0, -1)
        out[tuple(tail)] = half.imag[tuple(mirror)]
    return out


def _eigenvalues(kind: str, nodes: int, spacing: float) -> np.ndarray:
    """The eigenvalue of every node index of an axis; zero on a Dirichlet face's node.

    Between Dirichlet faces the ``nodes - 2`` inner nodes have the sine modes
    ``k = 1 .. cells - 1``, between Neumann faces all ``cells + 1`` nodes the
    cosine modes ``k = 0 .. cells``; on a periodic axis the ``n`` nodes (the
    copy of the first excluded) have ``sin^2(pi k / n)``.
    """
    index = np.arange(nodes)
    if kind == "periodic":
        return (4.0 / spacing**2) * np.sin(np.pi * index / nodes) ** 2
    cells = nodes - 1
    values = (4.0 / spacing**2) * np.sin(0.5 * np.pi * index / cells) ** 2
    if kind == "dirichlet":
        values[[0, -1]] = 0.0
    return values


@method(
    equations={
        "scaled": r"V^{-1} A\,\phi = V^{-1} b, \qquad V^{-1} A = -\sum_a \delta^2_a",
        "transforms": r"\text{DST-I (Dirichlet), DCT-I (Neumann), Hartley } \mathrm{cas}(2\pi k j / n) \text{ (periodic)}",
        "solve": r"\hat\phi_\mathbf{k} = \hat b_\mathbf{k} \big/ \textstyle\sum_a \lambda_{k_a}",
        "moves": r"2 s \text{ redistributions (one Alltoallv each) for } s \text{ split axes}",
    },
    assumptions=(
        "one uniform level, Cartesian, no bodies; both faces of a non-periodic axis of one kind",
        "a direct solve: the potential of the whole grid's operator to round-off",
        "every pencil layout fits: an axis split over the ranks of a pencil has at least as many nodes as ranks",
    ),
)
class BlockFFT:
    r"""The rows of a `BlockPoisson` solved by distributed transforms (see the module).

    Built by `BlockPoisson` with `BlockFFTBackend`. ``layout`` is the layout
    of the nodes, ``kinds`` and ``spacing`` per axis of the layout,
    ``volumes`` the control volume of every row of this rank (zero on a
    prescribed row), ``equation`` whether a row is an equation, and
    ``scale`` the diagonal of a prescribed row. Collective over
    ``layout.comm``.

    Attributes:
        moves: The redistributions of one solve.
        iterations: Always 0: a direct solve.
    """

    def __init__(
        self,
        layout: Any,
        kinds: Sequence[str],
        spacing: Sequence[float],
        volumes: np.ndarray,
        equation: np.ndarray,
        scale: float,
        workers: int | None = None,
    ) -> None:
        """Make the pencils and the inverse eigenvalues of the last one."""
        shape = tuple(int(n) for n in layout.shape)
        self.shape = shape
        self.kinds = tuple(kinds)
        self.workers = workers
        self.iterations = 0
        comm = layout.comm
        block = tuple(int(b - a) for a, b in layout.index_bounds)
        self._block_shape = block
        self._block = mpa.Layout(shape, comm=comm, bounds=layout.bounds, halo=0)
        split = [a for a in range(len(shape)) if layout.process_grid[a] > 1]
        local = [a for a in range(len(shape)) if a not in split]
        # (layout, the axes transformed there): the blocks' own axes first
        self._stages: list[tuple[mpa.Layout, list[int]]] = []
        if local or not split:
            self._stages.append((self._block, local))
        for axis in split:
            others = [a for a in range(len(shape)) if a != axis]
            pencil = mpa.Layout(shape, comm=comm, split=others, halo=0)
            self._stages.append((pencil, [axis]))
        self.moves = 2 * len(split)
        last = self._stages[-1][0]
        total = np.zeros(())
        dirichlet_end = np.zeros((), dtype=bool)
        for axis, (kind, h) in enumerate(zip(self.kinds, spacing, strict=True)):
            start, stop = last.index_bounds[axis]
            values = _eigenvalues(kind, shape[axis], float(h))[start:stop]
            end = np.zeros(stop - start, dtype=bool)
            if kind == "dirichlet":
                index = np.arange(start, stop)
                end = (index == 0) | (index == shape[axis] - 1)
            where: list[slice | None] = [None] * len(shape)
            where[axis] = slice(None)
            total = total + values[tuple(where)]
            dirichlet_end = dirichlet_end | end[tuple(where)]
        inverse = np.zeros(np.broadcast_shapes(total.shape, dirichlet_end.shape))
        total = np.broadcast_to(total, inverse.shape)
        np.divide(1.0, total, out=inverse, where=total > 0.0)
        inverse[np.broadcast_to(dirichlet_end, inverse.shape)] = 0.0
        self._inverse = inverse
        volumes = np.asarray(volumes, dtype=float).reshape(-1)
        self._inverse_volumes = np.zeros(volumes.size)
        np.divide(1.0, volumes, out=self._inverse_volumes, where=volumes > 0.0)
        self._equation = np.asarray(equation, dtype=bool).reshape(-1)
        self._scale = float(scale)

    def _transform(
        self, data: np.ndarray, axes: list[int], inverse: bool
    ) -> np.ndarray:
        """The transforms of ``axes`` on a local array that holds them whole."""
        workers = self.workers
        for axis in axes:
            kind = self.kinds[axis]
            if kind == "periodic":
                data = _hartley(data, axis, workers)
                if inverse:
                    data /= data.shape[axis]
                continue
            transform = (
                (scipy.fft.idst if inverse else scipy.fft.dst)
                if kind == "dirichlet"
                else (scipy.fft.idct if inverse else scipy.fft.dct)
            )
            if kind == "dirichlet":
                inner = [slice(None)] * data.ndim
                inner[axis] = slice(1, -1)
                data[tuple(inner)] = transform(
                    data[tuple(inner)], type=1, axis=axis, workers=workers
                )
            else:
                data = np.asarray(transform(data, type=1, axis=axis, workers=workers))
        return data

    @staticmethod
    def _move(
        data: np.ndarray, layout: mpa.Layout, target: mpa.Layout
    ) -> tuple[np.ndarray, mpa.Layout]:
        """This rank's part of the grid in ``target``, from its part in ``layout``."""
        if target == layout:
            return data, layout
        with sp.region("patchwork.block_fft_move", tags=PROFILE_TAGS):
            array = mpa.DistributedArray(layout, np.ascontiguousarray(data))
            moved = array.redistribute(target)
        return moved.local, target

    @sp.profile("patchwork.block_fft_solve", tags=PROFILE_TAGS)
    def solve_local(self, right_hand_side: np.ndarray) -> np.ndarray:
        """The solution of this rank's rows for their right-hand side. Collective."""
        rhs = np.asarray(right_hand_side, dtype=float).reshape(-1)
        data = (rhs * self._inverse_volumes).reshape(self._block_shape)
        stages = self._stages
        layout = self._block
        for target, axes in stages:
            data, layout = self._move(data, layout, target)
            data = self._transform(data, axes, inverse=False)
        data *= self._inverse
        for target, axes in reversed(stages):
            data, layout = self._move(data, layout, target)
            data = self._transform(data, axes, inverse=True)
        data, layout = self._move(data, layout, self._block)
        solution = data.reshape(-1)
        fixed = ~self._equation
        solution[fixed] = rhs[fixed] / self._scale
        return solution


class BlockFFTBackend(Backend):
    """`BlockFFT` for `BlockPoisson`: a direct, distributed solve of a box without bodies.

    Only for `BlockPoisson` (its ``backend``): a `NodalPoisson` takes
    `FFTBackend`. ``workers`` is passed to `scipy.fft` (threads per
    transform). `BlockPoisson` raises where it does not apply (`refuses`).
    """

    name = "block-fft"
    device = False

    def __init__(self, workers: int | None = None) -> None:
        """Keep the options."""
        self.workers = workers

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
    ) -> str | None:
        """Why the transforms do not apply to a grid, or None.

        ``kinds`` per axis (``None`` for different kinds of faces), the number
        of embedded ``bodies``, the nodes per axis ``shape`` and the ranks
        ``size``: a pencil splits the other axes over all ranks, so the
        product of every set of all but one axis must reach ``size``.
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
        for axis in range(len(shape)):
            others = [int(n) for a, n in enumerate(shape) if a != axis]
            if others and int(np.prod(others)) < size:
                return f"a pencil of axis {axis} has fewer nodes than the {size} ranks"
        return None

    def __repr__(self) -> str:
        """The backend with its options."""
        return f"BlockFFTBackend(workers={self.workers!r})"
