"""Linear (cloud-in-cell) deposit of marker values onto a line of sorted nodes.

The Pyccel version (CPU) of the ``scatter_line_1d`` kernel; ``scatter_line_1d_cuda.cu``
next to this file is the CUDA version (GPU) and ``scatter_line_1d_numpy.py`` the NumPy
version, with the same arguments. Loaded by `patchwork.kernels.catalog`; this file is
compiled with Pyccel there.

``points``, ``buckets``, ``inverse_bucket`` and ``periodic`` are the
``geometry`` of a `patchwork.LineGrid`; ``field`` has one entry per node. With OpenMP the
markers are split over the threads as in ``scatter_linear_1d``.
"""

from typing import TypeVar

import numpy as np
from pyccel.stdlib.internal.openmp import omp_get_max_threads

from patchwork.kernels.line_cell_pyccel import line_cell, line_fraction, line_position

# The markers' element type: float32 or float64 (the field and the arithmetic are float64).
S = TypeVar("S", "float32", "float64")

# Fewest markers worth the per-thread copies of the field.
MIN_PARALLEL_MARKERS = 20000


def _scatter_chunk_line(
    positions: "S[:]",  # noqa: F821
    values: "S[:]",  # noqa: F821
    buffer: "float[:]",
    offset: int,
    first: int,
    last: int,
    points: "float[:]",
    buckets: "int32[:]",
    inverse_bucket: float,
    periodic: int,
) -> None:
    """Deposit the markers ``first`` to ``last`` into the nodes ``offset`` onward of ``buffer``."""
    num_cells = points.shape[0] - 1
    lower = points[0]
    upper = points[num_cells]
    for marker in range(first, last):
        # a zero-weight marker (a dead one left in storage) deposits nothing,
        # whatever its position
        value = float(values[marker])
        if value == 0.0:
            continue
        x = float(positions[marker])
        x = line_position(x, lower, upper, periodic)
        left = line_cell(x, points, buckets, inverse_bucket)
        fraction = line_fraction(x, points[left], points[left + 1])
        right = left + 1
        if periodic == 1 and right == num_cells:
            right = 0
        buffer[offset + left] += (1.0 - fraction) * value
        buffer[offset + right] += fraction * value


def scatter_line_1d(
    positions: "S[:]",  # noqa: F821
    values: "S[:]",  # noqa: F821
    field: "float[:]",
    points: "float[:]",
    buckets: "int32[:]",
    inverse_bucket: float,
    periodic: int,
) -> None:
    """Deposit scalar marker values onto the nodes of a line with linear weights.

    On a periodic line positions wrap into the period and the right neighbour of the
    last node is the first; on a bounded one a marker outside deposits on the end node.
    """
    num_markers = positions.shape[0]
    num_nodes = field.shape[0]
    num_threads = int(omp_get_max_threads())
    if (
        num_threads == 1
        or num_markers < MIN_PARALLEL_MARKERS
        or num_markers < num_nodes
    ):
        _scatter_chunk_line(
            positions, values, field, 0, 0, num_markers,
            points, buckets, inverse_bucket, periodic,
        )  # fmt: skip
    else:
        buffer = np.zeros(num_threads * num_nodes)
        chunk = (num_markers + num_threads - 1) // num_threads
        # a loop over the shares: the team may be smaller than asked for
        # fmt: off
        #$ omp parallel for num_threads(num_threads) private(first, last) schedule(static)
        # fmt: on
        for thread in range(num_threads):
            first = min(thread * chunk, num_markers)
            last = min(first + chunk, num_markers)
            _scatter_chunk_line(
                positions, values, buffer, thread * num_nodes, first, last,
                points, buckets, inverse_bucket, periodic,
            )  # fmt: skip
        # fmt: off
        #$ omp parallel for private(thread, total)
        # fmt: on
        for node in range(num_nodes):
            total = 0.0
            for thread in range(num_threads):
                total += buffer[thread * num_nodes + node]
            field[node] += total
