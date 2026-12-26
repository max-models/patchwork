"""The current of charges moving along straight paths, on the cells of a line of sorted nodes.

The Pyccel version (CPU) of the ``deposit_paths_line_1d`` kernel;
``deposit_paths_line_1d_cuda.cu`` next to this file is the CUDA version (GPU) and
``deposit_paths_line_1d_numpy.py`` the NumPy version, with the same arguments. Loaded by
`patchwork.kernels.catalog`; this file is compiled with Pyccel there.

``edges`` ``(nodes, 1)`` holds the line integrals along the cells (``[i, 0]``, from node
``i`` to the next). Every charge goes from ``start`` to ``end`` (``(1, N)``, not wrapped
on a periodic line) and adds ``q`` times the part of each cell it passes: all of it for
the cells between the first and the last, and the difference of ``scatter_line_1d``'s
weights in those two, so the change of ``scatter_line_1d``'s charge is the divergence of
the current to round-off. On a bounded line the path is clamped to the line. Whole turns
around a periodic line go to every cell at once. A path with zero charge, zero length or
a non-finite end deposits nothing.

With OpenMP the paths are split over the threads as in ``deposit_paths_1d``.
"""

from typing import TypeVar

import numpy as np
from pyccel.stdlib.internal.openmp import omp_get_max_threads

from patchwork.kernels.line_cell_pyccel import (
    line_cell,
    line_fraction,
    line_position,
    line_turns,
)

# The markers' element type: float32 or float64 (the field and the arithmetic are float64).
S = TypeVar("S", "float32", "float64")

# Fewest paths worth the per-thread copies of the edges.
MIN_PARALLEL_PATHS = 20000


def _deposit_chunk_line(
    start: "S[:,:]",  # noqa: F821
    end: "S[:,:]",  # noqa: F821
    charges: "S[:]",  # noqa: F821
    buffer: "float[:,:]",
    slot: int,
    first: int,
    last: int,
    points: "float[:]",
    buckets: "int32[:]",
    inverse_bucket: float,
    periodic: int,
) -> None:
    """Deposit the paths ``first`` to ``last`` into ``buffer[slot]``."""
    num_cells = points.shape[0] - 1
    lower = points[0]
    upper = points[num_cells]
    for path in range(first, last):
        q = float(charges[path])
        a = float(start[0, path])
        b = float(end[0, path])
        if q == 0.0 or a == b:
            continue
        scaled_a = (a - lower) * inverse_bucket
        scaled_b = (b - lower) * inverse_bucket
        if not (
            scaled_a > -1.0e300
            and scaled_a < 1.0e300
            and scaled_b > -1.0e300
            and scaled_b < 1.0e300
        ):
            continue
        turns = line_turns(b, lower, upper, periodic) - line_turns(
            a, lower, upper, periodic
        )
        a = line_position(a, lower, upper, periodic)
        b = line_position(b, lower, upper, periodic)
        cell = line_cell(a, points, buckets, inverse_bucket)
        cell_b = line_cell(b, points, buckets, inverse_bucket)
        fraction_a = line_fraction(a, points[cell], points[cell + 1])
        fraction_b = line_fraction(b, points[cell_b], points[cell_b + 1])
        # whole turns apart from the path of fewer than num_cells crossings that is left
        crossed = cell_b - cell
        if turns > 0.0 and crossed < 0:
            turns -= 1.0
            crossed += num_cells
        elif turns < 0.0 and crossed > 0:
            turns += 1.0
            crossed -= num_cells
        if turns != 0.0:
            for i in range(num_cells):
                buffer[slot, i] += q * turns
        if crossed == 0:
            buffer[slot, cell] += q * (fraction_b - fraction_a)
        elif crossed > 0:
            buffer[slot, cell] += q * (1.0 - fraction_a)
            for _ in range(crossed - 1):
                cell += 1
                if cell == num_cells:
                    cell = 0
                buffer[slot, cell] += q
            buffer[slot, cell_b] += q * fraction_b
        else:
            buffer[slot, cell] -= q * fraction_a
            for _ in range(-crossed - 1):
                cell -= 1
                if cell < 0:
                    cell = num_cells - 1
                buffer[slot, cell] -= q
            buffer[slot, cell_b] -= q * (1.0 - fraction_b)


def deposit_paths_line_1d(
    start: "S[:,:]",  # noqa: F821
    end: "S[:,:]",  # noqa: F821
    charges: "S[:]",  # noqa: F821
    edges: "float[:,:]",
    points: "float[:]",
    buckets: "int32[:]",
    inverse_bucket: float,
    periodic: int,
) -> None:
    """Add the current of the paths from ``start`` to ``end`` (1, N) to ``edges`` (nodes, 1).

    The last four arguments are the ``geometry`` of a `patchwork.LineGrid`.
    """
    num_paths = charges.shape[0]
    num_threads = int(omp_get_max_threads())
    if num_paths < MIN_PARALLEL_PATHS or num_paths < edges.shape[0]:
        num_threads = 1
    # one copy of the edges per thread, the thread's slot passed with the whole
    # buffer: a slice ``buffer[thread]`` would be one view shared by the threads
    buffer = np.zeros((num_threads, edges.shape[0]))
    chunk = (num_paths + num_threads - 1) // num_threads
    # a loop over the shares: the team may be smaller than asked for
    # fmt: off
    #$ omp parallel for num_threads(num_threads) private(first, last) schedule(static)
    # fmt: on
    for thread in range(num_threads):
        first = min(thread * chunk, num_paths)
        last = min(first + chunk, num_paths)
        _deposit_chunk_line(
            start, end, charges, buffer, thread, first, last,
            points, buckets, inverse_bucket, periodic,
        )  # fmt: skip
    # fmt: off
    #$ omp parallel for private(thread)
    # fmt: on
    for i in range(edges.shape[0]):
        for thread in range(num_threads):
            edges[i, 0] += buffer[thread, i]
