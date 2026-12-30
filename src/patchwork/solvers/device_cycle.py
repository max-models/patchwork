"""The Chebyshev V-cycle of `patchwork.solvers.multigrid.VCycle` on the GPU.

The operators, transfers and work vectors of every level are on the device, and the cycle is
a fixed list of kernel launches, bound once: a smoothing step is one launch
(``csr_chebyshev``), so are the residual, the restriction and the interpolation
(``csr_combine``). With a coarsest level small enough for its dense inverse, the product
with it is one row-parallel launch (``dense_apply``) and the whole cycle is one CUDA graph
(``cunumpy.cuda.capture_graph``). Else the launches of the way down and of the way up are
each one CUDA graph, with the coarsest solve between them: a host solve, and only its
vector copied.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np

from patchwork.kernels.csr_chebyshev import kernel as _chebyshev
from patchwork.kernels.csr_combine import kernel as _combine
from patchwork.kernels.dense_apply import BLOCK
from patchwork.kernels.dense_apply import kernel as _dense

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import scipy.sparse as sparse

#: The largest number of rows or stored entries that the kernels' indices hold.
LARGEST_INDEX = int(np.iinfo(np.int32).max)


def fits(matrices: Sequence[sparse.csr_matrix]) -> bool:
    """Whether 32-bit indices hold the rows, columns and entries of all ``matrices``."""
    return all(max(*np.shape(m), int(m.nnz)) <= LARGEST_INDEX for m in matrices)


def chebyshev_coefficients(
    lower: float, upper: float, steps: int
) -> list[tuple[float, float]]:
    """``(a, c)`` of each step ``d = a d + c D^-1 r`` on the interval ``[lower, upper]``."""
    theta, delta = 0.5 * (upper + lower), 0.5 * (upper - lower)
    sigma = theta / delta
    rho = 1.0 / sigma
    coefficients = [(0.0, 1.0 / theta)]
    for _ in range(steps - 1):
        rho_next = 1.0 / (2.0 * sigma - rho)
        coefficients.append((rho_next * rho, 2.0 * rho_next / delta))
        rho = rho_next
    return coefficients


def _csr(matrix: sparse.csr_matrix) -> tuple[Any, Any, Any]:
    """The row pointers, columns and values of ``matrix`` on the device."""
    return (
        xp.to_cupy(np.asarray(matrix.indptr, dtype=np.int32)),
        xp.to_cupy(np.asarray(matrix.indices, dtype=np.int32)),
        xp.to_cupy(np.asarray(matrix.data, dtype=np.float64)),
    )


class DeviceCycle:
    """One V-cycle from zero on the device, as a list of bound launches.

    ``levels`` are the smoothed levels (``matrix``, ``inverse_diagonal``, ``lower``,
    ``upper``, ``steps``), the finest first, ``interpolations`` from each level to the next
    finer one. ``coarsest`` is the dense inverse of the coarsest operator, or a function
    that solves on it for a host vector.
    """

    @staticmethod
    def _bind(kernel: Any, *arguments: Any) -> Any:
        """A launch with one thread per row of the last argument."""
        return kernel.cuda_kernel.bind(*arguments, n_threads=int(arguments[-1].size))

    def _down_step(self) -> None:
        """The way down on the finest right-hand side, into the coarsest one."""
        module = self._module
        for (scaled, right_hand_side, (d, x)), launches in zip(
            self._scaled, self._down, strict=True
        ):
            # the first step from zero needs no product
            module.multiply(scaled, right_hand_side, out=d)
            x[...] = d
            for launch in launches:
                launch.launch()

    def _up_step(self) -> None:
        """The way up from `_coarse`, into `_result`."""
        for launch in self._up:
            launch.launch()

    def _step(self) -> None:
        """The whole cycle, with the dense inverse on the coarsest level."""
        self._down_step()
        self._coarsest_launch.launch()
        self._up_step()

    def __init__(
        self,
        levels: Sequence[Any],
        interpolations: Sequence[sparse.csr_matrix],
        coarsest: np.ndarray | Callable[[np.ndarray], np.ndarray],
    ) -> None:
        """Copy the operators and bind the launches."""
        self._coarsest = (
            coarsest
            if callable(coarsest)
            else xp.to_cupy(np.ascontiguousarray(coarsest, dtype=np.float64))
        )
        module = xp.get_array_module(xp.to_cupy(np.zeros(1)))
        self._module = module
        size = int(np.shape(interpolations[-1])[1])
        self._right_hand_sides = [
            module.empty(int(np.shape(level.matrix)[0])) for level in levels
        ]
        self._right_hand_sides.append(module.empty(size))
        self._right_hand_sides[0].fill(0.0)  # read by the runs that build the graphs
        self._down: list[tuple[Any, ...]] = []
        up: list[list[Any]] = []
        below = coarse = module.empty(size)
        self._coarse = coarse
        self._operator: tuple[Any, Any, Any] | None = None
        self._scaled: list[tuple[Any, Any, Any]] = []
        # the iterate of a level after its smoothing steps, found from the coarsest up
        pending = []
        for depth, level in enumerate(levels):
            matrix = _csr(level.matrix)
            if depth == 0:
                self._operator = matrix
            b = self._right_hand_sides[depth]
            diagonal = xp.to_cupy(np.asarray(level.inverse_diagonal))
            d, x, other = (module.empty_like(b) for _ in range(3))
            steps = chebyshev_coefficients(level.lower, level.upper, level.steps)
            self._scaled.append((diagonal * steps[0][1], b, (d, x)))
            launches = []
            for a, c in steps[1:]:
                launches.append(
                    self._bind(_chebyshev, *matrix, diagonal, a, c, b, x, d, other)
                )
                x, other = other, x
            restriction = _csr(interpolations[depth].T.tocsr())
            target = self._right_hand_sides[depth + 1]
            # the residual goes into the spare iterate
            launches.append(self._bind(_combine, *matrix, 1.0, -1.0, b, x, other))
            launches.append(
                self._bind(_combine, *restriction, 0.0, 1.0, target, other, target)
            )
            self._down.append(tuple(launches))
            pending.append((matrix, diagonal, steps, b, d, x, other))
        for depth in reversed(range(len(levels))):
            matrix, diagonal, steps, b, d, x, other = pending[depth]
            prolongation = _csr(interpolations[depth])
            launches = [self._bind(_combine, *prolongation, 1.0, 1.0, x, below, x)]
            for a, c in steps:
                launches.append(
                    self._bind(_chebyshev, *matrix, diagonal, a, c, b, x, d, other)
                )
                x, other = other, x
            up.append(launches)
            below = x
        self._up = [launch for launches in up for launch in launches]
        self._result = below
        # One graph replay instead of a launch per kernel from Python. A host solve cannot
        # be captured: it lies between a graph of the way down and one of the way up.
        self._graph: Any = None
        self._graph_down: Any = None
        self._graph_up: Any = None
        if callable(self._coarsest):
            self._graph_down = xp.cuda.capture_graph(self._down_step)
            self._graph_up = xp.cuda.capture_graph(self._up_step)
        else:
            dense: Any = _dense.cuda_kernel
            self._coarsest_launch = dense.bind(
                self._coarsest,
                self._right_hand_sides[-1],
                coarse,
                n_threads=BLOCK * size,
            )
            self._graph = xp.cuda.capture_graph(self._step)

    def product(self, x: Any, out: Any) -> Any:
        """``out = A x`` with the finest operator."""
        assert self._operator is not None
        kernel: Any = _combine.cuda_kernel
        kernel(*self._operator, 0.0, 1.0, out, x, out, n_threads=int(out.size))
        return out

    def __call__(self, b: Any) -> Any:
        """The cycle applied to the device vector ``b``, a new vector."""
        self._right_hand_sides[0][...] = b
        if self._graph is not None:
            self._graph.launch()
        else:
            self._graph_down.launch()
            last = xp.to_numpy(self._right_hand_sides[-1])
            self._coarse[...] = xp.to_cupy(self._coarsest(last))
            self._graph_up.launch()
        return self._result.copy()
