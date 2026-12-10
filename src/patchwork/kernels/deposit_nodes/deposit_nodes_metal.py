"""The Metal version (Apple-silicon GPU, float32) of the ``deposit_nodes`` kernel.

``deposit_nodes_pyccel.py`` next to this file is the CPU version with the same arguments
(see its docstring) and ``deposit_nodes_cuda.cu`` the CUDA one, whose arithmetic this
follows in float32: made for float32 points, which go to the GPU as they are. Each
threadgroup of 256 threads deposits a share of the points into its own copy of the
charge in threadgroup memory and adds it to the device's once, so the atomic additions
of many points onto few nodes do not queue on the same addresses; a mesh of more than
`SHARED_NODES` nodes is deposited with atomics on the device's charge directly. The
float32 sum is added to ``charge`` in float64, its summation order (hence the last bits)
differing from the CPU's. ``found`` is the CPU's but for points within float32 rounding
of a lattice line, which may land in the cell on its other side.
"""

from __future__ import annotations

import math

import numpy as np

from patchwork.kernels import KERNEL_PACKAGE

__all__ = ["SHARED_NODES", "deposit_nodes"]

#: The most nodes a threadgroup keeps its own copy of: 32 KiB of threadgroup memory.
SHARED_NODES = 8192

#: Threads per threadgroup, points per threadgroup at least, and the most threadgroups
#: (each adds its whole copy of the charge to the device's once).
THREADS = 256
POINTS_PER_GROUP = 8192
MAX_GROUPS = 32

_SOURCE = """
    threadgroup atomic<float> local_charge[SHARED ? NODES : 1];
    uint lid = thread_position_in_threadgroup.x;
    uint stride = threadgroups_per_grid.x * threads_per_threadgroup.x;
    uint num_points = charges_shape[0];
    uint columns = points_shape[1];
    int num_x = (int)cells[0], num_y = (int)cells[1];
    int map_y = (int)leaf_map_shape[1];
    float origin_x = box[0], origin_y = box[1], inverse_x = box[2], inverse_y = box[3];
    if (SHARED) {
        for (uint k = lid; k < NODES; k += threads_per_threadgroup.x) {
            atomic_store_explicit(&local_charge[k], 0.0f, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint point = thread_position_in_grid.x; point < num_points; point += stride) {
        found[point] = -1;
        float position_x = ((float)points[point] - origin_x) * inverse_x;
        float position_y = ((float)points[columns + point] - origin_y) * inverse_y;
        // NaN (and infinite) positions deposit nothing
        if (!(position_x > -1.0e30f && position_x < 1.0e30f)) continue;
        if (!(position_y > -1.0e30f && position_y < 1.0e30f)) continue;
        int cell_x = (int)metal::floor(position_x);
        int cell_y = (int)metal::floor(position_y);
        float local_x = position_x, local_y = position_y;
        if (periodic[0] == 1) {
            if (!(position_x >= 0.0f && position_x < (float)num_x)) {
                local_x = position_x - (float)num_x * metal::floor(position_x / (float)num_x);
                cell_x = metal::min((int)metal::floor(local_x), num_x - 1);
            }
        } else {
            if (position_x < 0.0f || position_x > (float)num_x) continue;
            cell_x = metal::min(cell_x, num_x - 1);
        }
        if (periodic[1] == 1) {
            if (!(position_y >= 0.0f && position_y < (float)num_y)) {
                local_y = position_y - (float)num_y * metal::floor(position_y / (float)num_y);
                cell_y = metal::min((int)metal::floor(local_y), num_y - 1);
            }
        } else {
            if (position_y < 0.0f || position_y > (float)num_y) continue;
            cell_y = metal::min(cell_y, num_y - 1);
        }
        long leaf = leaf_map[cell_x * map_y + cell_y];
        if (leaf >= 0) {
            found[point] = cell_patch[leaf];
        } else {
            bool on_line_x = local_x == metal::floor(local_x) && cell_x > 0;
            bool on_line_y = local_y == metal::floor(local_y) && cell_y > 0;
            if (on_line_x) leaf = leaf_map[(cell_x - 1) * map_y + cell_y];
            if (leaf < 0 && on_line_y) leaf = leaf_map[cell_x * map_y + cell_y - 1];
            if (leaf < 0 && on_line_x && on_line_y) {
                leaf = leaf_map[(cell_x - 1) * map_y + cell_y - 1];
            }
            if (leaf < 0) continue;
        }
        float span = (float)cell_span[leaf];
        float fraction_x = (local_x - (float)cell_lower[2 * leaf]) / span;
        float fraction_y = (local_y - (float)cell_lower[2 * leaf + 1]) / span;
        float value = (float)charges[point];
        float lower_y = (1.0f - fraction_y) * value;
        float upper_y = fraction_y * value;
        long corners[4] = {cell_corners[4 * leaf], cell_corners[4 * leaf + 1],
                           cell_corners[4 * leaf + 2], cell_corners[4 * leaf + 3]};
        float weights[4] = {(1.0f - fraction_x) * lower_y, fraction_x * lower_y,
                            (1.0f - fraction_x) * upper_y, fraction_x * upper_y};
        for (int c = 0; c < 4; ++c) {
            if (SHARED) {
                atomic_fetch_add_explicit(&local_charge[corners[c]], weights[c],
                                          memory_order_relaxed);
            } else {
                atomic_fetch_add_explicit(&delta[corners[c]], weights[c],
                                          memory_order_relaxed);
            }
        }
    }
    if (SHARED) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lid; k < NODES; k += threads_per_threadgroup.x) {
            float sum = atomic_load_explicit(&local_charge[k], memory_order_relaxed);
            if (sum != 0.0f) atomic_fetch_add_explicit(&delta[k], sum, memory_order_relaxed);
        }
    }
"""

#: The deposit (float atomics into ``delta``) and, apart, the patches it finds: the
#: outputs of one MLX kernel are all atomic or none.
_DEPOSIT = KERNEL_PACKAGE.metal_kernel(
    "patchwork_deposit_nodes",
    _SOURCE.replace("found[point] = cell_patch[leaf];", "").replace(
        "found[point] = -1;", ""
    ),
    [
        "points",
        "charges",
        "box",
        "cells",
        "periodic",
        "leaf_map",
        "cell_corners",
        "cell_lower",
        "cell_span",
        "cell_patch",
    ],
    ["delta"],
    atomic_outputs=True,
    threadgroup=THREADS,
)


_FIND = KERNEL_PACKAGE.metal_kernel(
    "patchwork_find_patches",
    """
    uint point = thread_position_in_grid.x;
    if (point >= charges_shape[0]) return;
    uint columns = points_shape[1];
    int num_x = (int)cells[0], num_y = (int)cells[1];
    int map_y = (int)leaf_map_shape[1];
    found[point] = -1;
    float position_x = ((float)points[point] - box[0]) * box[2];
    float position_y = ((float)points[columns + point] - box[1]) * box[3];
    if (!(position_x > -1.0e30f && position_x < 1.0e30f)) return;
    if (!(position_y > -1.0e30f && position_y < 1.0e30f)) return;
    int cell_x = (int)metal::floor(position_x);
    int cell_y = (int)metal::floor(position_y);
    if (periodic[0] == 1) {
        if (!(position_x >= 0.0f && position_x < (float)num_x)) {
            float local_x = position_x - (float)num_x * metal::floor(position_x / (float)num_x);
            cell_x = metal::min((int)metal::floor(local_x), num_x - 1);
        }
    } else {
        if (position_x < 0.0f || position_x > (float)num_x) return;
        cell_x = metal::min(cell_x, num_x - 1);
    }
    if (periodic[1] == 1) {
        if (!(position_y >= 0.0f && position_y < (float)num_y)) {
            float local_y = position_y - (float)num_y * metal::floor(position_y / (float)num_y);
            cell_y = metal::min((int)metal::floor(local_y), num_y - 1);
        }
    } else {
        if (position_y < 0.0f || position_y > (float)num_y) return;
        cell_y = metal::min(cell_y, num_y - 1);
    }
    long leaf = leaf_map[cell_x * map_y + cell_y];
    if (leaf >= 0) found[point] = cell_patch[leaf];
    """,
    [
        "points",
        "charges",
        "box",
        "cells",
        "periodic",
        "leaf_map",
        "cell_corners",
        "cell_lower",
        "cell_span",
        "cell_patch",
    ],
    ["found"],
    init_value=None,
    threadgroup=THREADS,
)


def deposit_nodes(
    points: np.ndarray,
    charges: np.ndarray,
    origin: np.ndarray,
    spacing: np.ndarray,
    cells: np.ndarray,
    periodic: np.ndarray,
    leaf_map: np.ndarray,
    cell_corners: np.ndarray,
    cell_lower: np.ndarray,
    cell_span: np.ndarray,
    cell_patch: np.ndarray,
    found: np.ndarray,
    charge: np.ndarray,
) -> None:
    """Add the charges of the points to ``charge`` and find their patches on the GPU."""
    num_points = charges.shape[0]
    if not num_points:
        return
    nodes = charge.shape[0]
    shared = nodes <= SHARED_NODES
    groups = min(max(math.ceil(num_points / POINTS_PER_GROUP), 1), MAX_GROUPS)
    box = np.array(
        [origin[0], origin[1], 1.0 / spacing[0], 1.0 / spacing[1]], dtype=np.float32
    )
    maps = (cells, periodic, leaf_map, cell_corners, cell_lower, cell_span, cell_patch)
    delta = np.zeros(nodes, dtype=np.float32)
    _DEPOSIT(
        points,
        charges,
        box,
        *maps,
        out=delta,
        n_threads=groups * THREADS,
        template={"SHARED": shared, "NODES": nodes if shared else 1},
    )
    charge += delta
    _FIND(points, charges, box, *maps, out=found, n_threads=num_points)
