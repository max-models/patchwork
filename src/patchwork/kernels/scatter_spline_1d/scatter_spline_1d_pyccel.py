"""B-spline deposit of degree 0 to 3 of marker values onto a 1D grid, any number of components.

The Pyccel version (CPU) of the ``scatter_spline_1d`` kernel; ``scatter_spline_1d_cuda.cu`` next to
this file is the CUDA version (GPU), with the same arguments.  Both are loaded
by `patchwork.kernels.catalog`; this file is compiled with Pyccel there.

Each marker deposits onto the ``degree + 1`` nodes of its stencil along each axis
(``spline_cell_pyccel.spline_cell``). With OpenMP the markers are split over the
threads in contiguous chunks, each depositing into its own copy of the grid, and the
copies are summed into ``field`` in thread order: no atomic updates, and the result is
reproducible for a given number of threads. Few markers, or copies that would together
hold more than ``MAX_BUFFER_VALUES`` values, are deposited serially.

``positions`` is ``(1, N)``, ``values`` ``(components, N)`` and ``field``
``(nx, components)``; ``degree`` is 0 to 3.
"""

from typing import TypeVar

import numpy as np
from pyccel.stdlib.internal.openmp import omp_get_max_threads

from patchwork.kernels.spline_cell_pyccel import cubic_cell, spline_cell

# Fewest markers worth the per-thread grid copies.
MIN_PARALLEL_MARKERS = 20000
# Most values of all the per-thread grid copies together (128 MB).
MAX_BUFFER_VALUES = 16777216


# The markers' element type: float32 or float64 (the field and the arithmetic are float64).
S = TypeVar("S", "float32", "float64")


def _scatter_chunk_1d(
    positions: "S[:,:]",  # noqa: F821,
    values: "S[:,:]",  # noqa: F821,
    buffer: "float[:,:]",
    offset: int,
    first: int,
    last: int,
    lower_x: float,
    cell_size_x: float,
    num_x: int,
    periodic_x: int,
    degree: int,
) -> None:
    """Deposit the markers ``first`` to ``last`` into the x-rows ``offset`` onward of ``buffer``."""
    num_components = values.shape[0]
    inverse_x = 1.0 / cell_size_x
    node_x = np.zeros(4, dtype=int)
    weight_x = np.zeros(4)
    if degree == 3 and num_components == 1:
        # The common case (a single density row): the four taps written out and the
        # stencil inlined (`cubic_cell`), so the hot loop carries no node loop, no
        # component loop and no degree test; the clamped-knot axis keeps the helper.
        for marker in range(first, last):
            value = float(values[0, marker])
            if value == 0.0:
                continue
            if periodic_x == 2:
                spline_cell(
                    (float(positions[0, marker]) - lower_x) * inverse_x,
                    num_x,
                    periodic_x,
                    degree,
                    node_x,
                    weight_x,
                )
            else:
                cubic_cell(
                    (float(positions[0, marker]) - lower_x) * inverse_x,
                    num_x,
                    periodic_x,
                    node_x,
                    weight_x,
                )
            buffer[offset + node_x[0], 0] += weight_x[0] * value
            buffer[offset + node_x[1], 0] += weight_x[1] * value
            buffer[offset + node_x[2], 0] += weight_x[2] * value
            buffer[offset + node_x[3], 0] += weight_x[3] * value
        return
    size = degree + 1
    for marker in range(first, last):
        # a zero-weight marker (a dead one left in storage) deposits nothing,
        # whatever its position
        deposit = False
        for component in range(num_components):
            if float(values[component, marker]) != 0.0:
                deposit = True
        if not deposit:
            continue
        spline_cell(
            (float(positions[0, marker]) - lower_x) * inverse_x,
            num_x,
            periodic_x,
            degree,
            node_x,
            weight_x,
        )
        for a in range(size):
            row = offset + node_x[a]
            for component in range(num_components):
                buffer[row, component] += weight_x[a] * float(values[component, marker])


def scatter_spline_1d(
    positions: "S[:,:]",  # noqa: F821,
    values: "S[:,:]",  # noqa: F821,
    field: "float[:,:]",
    lower_x: float,
    cell_size_x: float,
    num_x: int,
    periodic_x: int,
    degree: int,
) -> None:
    """Deposit ``values`` (components, N) onto ``field`` (nx, components)."""
    num_markers = positions.shape[1]
    num_components = values.shape[0]
    num_threads = int(omp_get_max_threads())
    grid_values = field.shape[0] * num_components
    if (
        num_threads == 1
        or num_markers < MIN_PARALLEL_MARKERS
        or num_markers < grid_values
        or num_threads * grid_values > MAX_BUFFER_VALUES
    ):
        _scatter_chunk_1d(
            positions,
            values,
            field,
            0,
            0,
            num_markers,
            lower_x,
            cell_size_x,
            num_x,
            periodic_x,
            degree,
        )
    else:
        buffer = np.zeros((num_threads * field.shape[0], num_components))
        chunk = (num_markers + num_threads - 1) // num_threads
        # a loop over the shares: the team may be smaller than asked for
        # fmt: off
        #$ omp parallel for num_threads(num_threads) private(first, last) schedule(static)
        # fmt: on
        for thread in range(num_threads):
            first = min(thread * chunk, num_markers)
            last = min(first + chunk, num_markers)
            _scatter_chunk_1d(
                positions,
                values,
                buffer,
                thread * field.shape[0],
                first,
                last,
                lower_x,
                cell_size_x,
                num_x,
                periodic_x,
                degree,
            )
        # fmt: off
        #$ omp parallel for private(component, total, thread)
        # fmt: on
        for i in range(field.shape[0]):
            for component in range(num_components):
                total = 0.0
                for thread in range(num_threads):
                    total += buffer[thread * field.shape[0] + i, component]
                field[i, component] += total
