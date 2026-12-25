"""The Metal version (Apple-silicon GPU, float32) of the ``gather_quadratic_3d`` kernel.

``gather_quadratic_3d_pyccel.py`` next to this file is the CPU version with the same
arguments. One thread per marker (``positions`` ``(3, N)``, ``result``
``(components, N)``); see `patchwork.kernels._metal_grid`.
"""

from __future__ import annotations

from patchwork.fields._types import Array
from patchwork.kernels import KERNEL_PACKAGE
from patchwork.kernels._metal_grid import QUADRATIC_HEADER, relative

_SOURCE = """
    uint marker = thread_position_in_grid.x;
    uint n = rel_shape[1];
    if (marker >= n) return;
    int ncomp = (int)field_shape[3];
    int ny = grid[1], nz = grid[2];
    int node_x[3];
    float weight_x[3];
    int node_y[3];
    float weight_y[3];
    int node_z[3];
    float weight_z[3];
    patchwork_quadratic_cell(rel[marker], grid[0], grid[3], node_x, weight_x);
    patchwork_quadratic_cell(rel[n + marker], grid[1], grid[4], node_y, weight_y);
    patchwork_quadratic_cell(rel[2 * n + marker], grid[2], grid[5], node_z, weight_z);
    for (int c = 0; c < ncomp; ++c) {
        float total = 0.0f;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                for (int e = 0; e < 3; ++e)
                    total += weight_x[a] * weight_y[b] * weight_z[e] * field[((node_x[a] * ny + node_y[b]) * nz + node_z[e]) * ncomp + c];
        result[c * n + marker] = total;
    }
"""

_KERNEL = KERNEL_PACKAGE.metal_kernel(
    "patchwork_gather_quadratic_3d",
    _SOURCE,
    inputs=["rel", "field", "grid"],
    outputs=["result"],
    header=QUADRATIC_HEADER,
)


def gather_quadratic_3d(
    positions: Array,
    field: Array,
    result: Array,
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
) -> None:
    """Interpolate ``field`` (nx, ny, nz, components) at the markers into ``result`` (components, N)."""
    if positions.shape[1] == 0:
        return
    rel = relative(
        positions, (lower_x, lower_y, lower_z), (cell_size_x, cell_size_y, cell_size_z)
    )
    grid = [
        int(num_x),
        int(num_y),
        int(num_z),
        int(periodic_x),
        int(periodic_y),
        int(periodic_z),
    ]
    _KERNEL(rel, field, grid, out=result, n_threads=rel.shape[1])
