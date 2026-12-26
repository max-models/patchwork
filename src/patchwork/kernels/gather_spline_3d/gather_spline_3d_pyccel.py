"""B-spline interpolation of degree 0 to 3 of a 3D grid field at the markers.

The Pyccel version (CPU) of the ``gather_spline_3d`` kernel; ``gather_spline_3d_cuda.cu`` next to
this file is the CUDA version (GPU), with the same arguments.  Both are loaded
by `patchwork.kernels.catalog`; this file is compiled with Pyccel there.

The transpose of ``scatter_spline_3d``: each marker reads the ``degree + 1`` nodes of
its stencil along each axis (``spline_cell_pyccel.spline_cell``). With OpenMP the
markers are split over the threads in contiguous chunks.

``positions`` is ``(3, N)``, ``field`` ``(nx, ny, nz, components)`` and ``result``
``(components, N)``; ``degree`` is 0 to 3.
"""

from typing import TypeVar

import numpy as np
from pyccel.stdlib.internal.openmp import omp_get_max_threads

from patchwork.kernels.spline_cell_pyccel import spline_cell

# Fewest markers worth starting the threads for.
MIN_PARALLEL_MARKERS = 4096


# The markers' element type: float32 or float64 (the field and the arithmetic are float64).
S = TypeVar("S", "float32", "float64")


def _gather_chunk_3d(
    positions: "S[:,:]",  # noqa: F821,
    field: "float[:,:,:,:]",
    result: "S[:,:]",  # noqa: F821,
    first: int,
    last: int,
    lower_x: float,
    lower_y: float,
    lower_z: float,
    cell_size_x: float,
    cell_size_y: float,
    cell_size_z: float,
    num_x: int,
    num_y: int,
    num_z: int,
    periodic_x: int,
    periodic_y: int,
    periodic_z: int,
    degree: int,
) -> None:
    """Interpolate ``field`` at the markers ``first`` to ``last`` into ``result``."""
    num_components = field.shape[3]
    inverse_x = 1.0 / cell_size_x
    inverse_y = 1.0 / cell_size_y
    inverse_z = 1.0 / cell_size_z
    node_x = np.zeros(4, dtype=int)
    weight_x = np.zeros(4)
    node_y = np.zeros(4, dtype=int)
    weight_y = np.zeros(4)
    node_z = np.zeros(4, dtype=int)
    weight_z = np.zeros(4)
    size = degree + 1
    for marker in range(first, last):
        spline_cell(
            (float(positions[0, marker]) - lower_x) * inverse_x,
            num_x,
            periodic_x,
            degree,
            node_x,
            weight_x,
        )
        spline_cell(
            (float(positions[1, marker]) - lower_y) * inverse_y,
            num_y,
            periodic_y,
            degree,
            node_y,
            weight_y,
        )
        spline_cell(
            (float(positions[2, marker]) - lower_z) * inverse_z,
            num_z,
            periodic_z,
            degree,
            node_z,
            weight_z,
        )
        for component in range(num_components):
            total = 0.0
            for a in range(size):
                for b in range(size):
                    weight_ab = weight_x[a] * weight_y[b]
                    for e in range(size):
                        total += (
                            weight_ab
                            * weight_z[e]
                            * field[node_x[a], node_y[b], node_z[e], component]
                        )
            result[component, marker] = total


def gather_spline_3d(
    positions: "S[:,:]",  # noqa: F821,
    field: "float[:,:,:,:]",
    result: "S[:,:]",  # noqa: F821,
    lower_x: float,
    lower_y: float,
    lower_z: float,
    cell_size_x: float,
    cell_size_y: float,
    cell_size_z: float,
    num_x: int,
    num_y: int,
    num_z: int,
    periodic_x: int,
    periodic_y: int,
    periodic_z: int,
    degree: int,
) -> None:
    """Interpolate ``field`` (nx, ny, nz, components) at the markers into ``result`` (components, N)."""
    num_markers = positions.shape[1]
    num_threads = int(omp_get_max_threads())
    if num_threads == 1 or num_markers < MIN_PARALLEL_MARKERS:
        _gather_chunk_3d(
            positions,
            field,
            result,
            0,
            num_markers,
            lower_x,
            lower_y,
            lower_z,
            cell_size_x,
            cell_size_y,
            cell_size_z,
            num_x,
            num_y,
            num_z,
            periodic_x,
            periodic_y,
            periodic_z,
            degree,
        )
    else:
        chunk = (num_markers + num_threads - 1) // num_threads
        # a loop over the shares: the team may be smaller than asked for
        # fmt: off
        #$ omp parallel for num_threads(num_threads) private(first, last) schedule(static)
        # fmt: on
        for thread in range(num_threads):
            first = min(thread * chunk, num_markers)
            last = min(first + chunk, num_markers)
            _gather_chunk_3d(
                positions,
                field,
                result,
                first,
                last,
                lower_x,
                lower_y,
                lower_z,
                cell_size_x,
                cell_size_y,
                cell_size_z,
                num_x,
                num_y,
                num_z,
                periodic_x,
                periodic_y,
                periodic_z,
                degree,
            )
