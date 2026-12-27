"""The Metal version (Apple-silicon GPU, float32) of the ``scatter_rows_2d`` kernel.

``scatter_rows_2d_pyccel.py`` next to this file is the CPU version with the same
arguments. Made for float32 markers: the cell coordinates ``(x - lower) / cell_size``
are formed on the GPU in float32 from the positions as they are, without the float64
copy on the host of the other Metal scatters (`patchwork.kernels._metal_grid`). Each
threadgroup of 256 threads deposits a share of the markers into its own copy of the grid
in threadgroup memory and adds it to the device grid once, so the atomic additions of
many markers onto few nodes do not queue on the same addresses: up to `REPLICAS` copies
of it, the lanes spread over them, for markers crowded into few cells, and the 32 lanes of
a SIMD group take markers far apart, for markers sorted by cell; a grid of more than
`SHARED_NODES` nodes is deposited with atomics on the device grid directly. The float32
sum is added to ``field`` in float64. Its summation order, hence the last bits, differ
from the CPU's.
"""

from __future__ import annotations

import math

import numpy as np

from patchwork.fields._types import Array
from patchwork.kernels import KERNEL_PACKAGE
from patchwork.kernels._metal_grid import CELL_HEADER

__all__ = ["MIN_MARKERS", "SHARED_NODES", "scatter_rows_2d"]

#: The most nodes a threadgroup keeps its own copy of: 32 KiB of threadgroup memory.
SHARED_NODES = 8192

#: The fewest markers worth a launch: each costs about 0.35 ms (MLX dispatch and the
#: wait), against about 6 ns a marker for the C++ version on one core (2026-12-10,
#: Apple-silicon MacBook: 0.6 against 0.3 ms at 50k markers, 0.74 against 1.18 at 200k).
MIN_MARKERS = 150_000

#: Threads per threadgroup, and markers per threadgroup at least (fewer threadgroups
#: than markers / 256: each adds its whole grid to the device grid once).
THREADS = 256
MARKERS_PER_GROUP = 4096
MAX_GROUPS = 64

#: The most copies of the grid a threadgroup adds into (as many as fit in
#: `SHARED_NODES`): 196k markers in 32 cells of a 1105-node grid took 3.0 ms with one
#: copy, 0.61 ms with four (2026-12-10).
REPLICAS = 4

_SOURCE = """
    uint lid = thread_position_in_threadgroup.x;
    uint size = threads_per_threadgroup.x;
    uint stride = threadgroups_per_grid.x * size;
    uint n = values_shape[0];
    int num_x = grid[0], num_y = grid[1];
    uint nodes = (uint)(num_x * num_y);
    float lower_x = box[0], lower_y = box[1], inverse_x = box[2], inverse_y = box[3];
    // copies of the grid in threadgroup memory, each lane adding into one: markers
    // crowded into few cells share their additions out over them
    uint copies = SHARED ? metal::min((uint)REPLICAS, (uint)SHARED_NODES / nodes) : 1;
    if (SHARED) {
        for (uint k = lid; k < copies * nodes; k += size) {
            atomic_store_explicit(&local_grid[k], 0.0f, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint offset = (lid % copies) * nodes;
    // the 32 lanes of a SIMD group take markers stride / 32 apart: markers sorted by
    // cell would otherwise put a SIMD group's additions on the same nodes
    uint index = thread_position_in_grid.x;
    uint first = (index % 32) * (stride / 32) + index / 32;
    for (uint m = first; m < n; m += stride) {
        float single = (float)values[m];
        if (single == 0.0f) continue;
        int i0, i1, j0, j1;
        float fx, fy;
        patchwork_linear_cell(((float)px[m] - lower_x) * inverse_x, num_x, grid[2], i0, i1, fx);
        patchwork_linear_cell(((float)py[m] - lower_y) * inverse_y, num_y, grid[3], j0, j1, fy);
        float gx = 1.0f - fx, gy = 1.0f - fy;
        int corners[4] = {i0 * num_y + j0, i1 * num_y + j0, i0 * num_y + j1, i1 * num_y + j1};
        float weights[4] = {gx * gy * single, fx * gy * single, gx * fy * single,
                            fx * fy * single};
        for (int c = 0; c < 4; ++c) {
            if (SHARED) {
                atomic_fetch_add_explicit(&local_grid[offset + corners[c]], weights[c],
                                          memory_order_relaxed);
            } else {
                atomic_fetch_add_explicit(&delta[corners[c]], weights[c], memory_order_relaxed);
            }
        }
    }
    if (SHARED) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lid; k < nodes; k += size) {
            float sum = 0.0f;
            for (uint c = 0; c < copies; ++c) {
                sum += atomic_load_explicit(&local_grid[c * nodes + k], memory_order_relaxed);
            }
            if (sum != 0.0f) atomic_fetch_add_explicit(&delta[k], sum, memory_order_relaxed);
        }
    }
"""

# the threadgroup grid is declared before the body (a template constant sizes it)
_KERNEL = KERNEL_PACKAGE.metal_kernel(
    "patchwork_scatter_rows_2d",
    "    threadgroup atomic<float> local_grid[SHARED ? SHARED_NODES : 1];\n" + _SOURCE,
    ["px", "py", "values", "box", "grid"],
    ["delta"],
    header=CELL_HEADER,
    atomic_outputs=True,
    threadgroup=THREADS,
)


def scatter_rows_2d(
    px: Array,
    py: Array,
    values: Array,
    field: Array,
    lower_x: float,
    lower_y: float,
    cell_size_x: float,
    cell_size_y: float,
    num_x: int,
    num_y: int,
    periodic_x: int,
    periodic_y: int,
) -> None:
    """Add ``values`` at the positions ``(px, py)`` to the nodes of ``field`` on the GPU.

    ``field`` is the grid ``(nx, ny)`` flattened (float64), as in the Pyccel version;
    float32 rows go to the GPU as they are, float64 ones are rounded to float32.
    """
    n = values.shape[0]
    if not n:
        return
    nodes = int(num_x) * int(num_y)
    shared = nodes <= SHARED_NODES
    groups = min(max(math.ceil(n / MARKERS_PER_GROUP), 1), MAX_GROUPS)
    delta = np.zeros(nodes, dtype=np.float32)
    _KERNEL(
        px,
        py,
        values,
        np.array(
            [lower_x, lower_y, 1.0 / cell_size_x, 1.0 / cell_size_y], dtype=np.float32
        ),
        np.array([num_x, num_y, periodic_x, periodic_y], dtype=np.int32),
        out=delta,
        n_threads=groups * THREADS,
        template={"SHARED": shared, "SHARED_NODES": SHARED_NODES, "REPLICAS": REPLICAS},
    )
    field += delta
