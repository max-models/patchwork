"""The Metal version (Apple-silicon GPU, float32) of the ``deposit_nodes`` kernel.

``deposit_nodes_pyccel.py`` next to this file is the CPU version with the same arguments
(see its docstring) and ``deposit_nodes_cuda.cu`` the CUDA one, whose arithmetic this
follows in float32: made for float32 points, which go to the GPU as they are. Each
threadgroup of 256 threads deposits a share of the points into its own copy of the
charge in threadgroup memory and adds it to the device's once, so the atomic additions
of many points onto few nodes do not queue on the same addresses: up to `REPLICAS`
copies of it, the lanes spread over them, for points crowded into few cells, and the 32
lanes of a SIMD group take points far apart, for points sorted by cell; a mesh of more than
`SHARED_NODES` nodes is deposited with atomics on the device's charge directly. The
float32 sum is added to ``charge`` in float64, its summation order (hence the last bits)
differing from the CPU's. ``found`` is the CPU's but for points within float32 rounding
of a lattice line, which may land in the cell on its other side.
"""

from __future__ import annotations

import math

import numpy as np

from patchwork.kernels import KERNEL_PACKAGE

__all__ = ["MIN_POINTS", "SHARED_NODES", "deposit_nodes"]

#: The most nodes a threadgroup keeps its own copy of: 32 KiB of threadgroup memory.
SHARED_NODES = 8192

#: The fewest points worth a launch: each costs about 0.4 ms (MLX dispatch and the
#: wait), against about 9 ns a point for the compiled CPU version (2026-12-10,
#: Apple-silicon MacBook: 0.78 against 0.44 ms at 50k points, 1.23 against 1.76 at 200k).
MIN_POINTS = 100_000

#: Threads per threadgroup, points per threadgroup at least, and the most threadgroups
#: (each adds its whole copy of the charge to the device's once).
THREADS = 256
POINTS_PER_GROUP = 4096
MAX_GROUPS = 64

#: The most copies of the charge a threadgroup adds into (as many as fit in
#: `SHARED_NODES`), for points crowded into few cells (2026-12-10: four took a deposit of
#: 196k markers in 32 cells from 3.0 to 0.61 ms in patchwork's scatter_rows_2d).
REPLICAS = 4

#: The rule for a point whose lattice cell is in a gap of the domain, in float32.
_HEADER = """
// the cell across the lattice plane a position is on, -1 if it is on none: within
// 8 eps (cells + |origin| / spacing) of it, from either side; far is the last term
inline int across_plane(float local, int cell, int cells, bool periodic, float far) {
    float near = metal::floor(local + 0.5f);
    if (!(metal::abs(local - near) <= 8.0f * 1.1920929e-7f * ((float)cells + far))) return -1;
    int other = cell >= (int)near ? (int)near - 1 : (int)near;
    if (other < 0) return periodic ? cells - 1 : -1;
    if (other > cells - 1) return periodic ? 0 : -1;
    return other;
}

// that plane as an end of the cell across it
inline float plane_of(float local, int cell, int across) {
    return metal::floor(local + 0.5f) <= (float)cell ? (float)across + 1.0f : (float)across;
}
"""

_SOURCE = """
    threadgroup atomic<float> local_charge[SHARED ? SHARED_NODES : 1];
    uint lid = thread_position_in_threadgroup.x;
    uint stride = threadgroups_per_grid.x * threads_per_threadgroup.x;
    uint num_points = charges_shape[0];
    uint nodes = (uint)num_nodes[0];
    uint columns = points_shape[1];
    int num_x = (int)cells[0], num_y = (int)cells[1];
    int map_y = (int)leaf_map_shape[1];
    float origin_x = box[0], origin_y = box[1], inverse_x = box[2], inverse_y = box[3];
    float far_x = metal::abs(origin_x) * inverse_x, far_y = metal::abs(origin_y) * inverse_y;
    // copies of the charge in threadgroup memory, each lane adding into one: points
    // crowded into few cells share their additions out over them
    uint copies = SHARED ? metal::min((uint)REPLICAS, (uint)SHARED_NODES / nodes) : 1;
    if (SHARED) {
        for (uint k = lid; k < copies * nodes; k += threads_per_threadgroup.x) {
            atomic_store_explicit(&local_charge[k], 0.0f, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint offset = (lid % copies) * nodes;
    // the 32 lanes of a SIMD group take points stride / 32 apart: points sorted by
    // cell would otherwise put a SIMD group's additions on the same nodes
    uint index = thread_position_in_grid.x;
    uint first = (index % 32) * (stride / 32) + index / 32;
    for (uint point = first; point < num_points; point += stride) {
        atomic_store_explicit(&found[point], -1, memory_order_relaxed);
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
                cell_x = metal::max(metal::min((int)metal::floor(local_x), num_x - 1), 0);
            }
        } else {
            if (position_x < 0.0f || position_x > (float)num_x) continue;
            cell_x = metal::min(cell_x, num_x - 1);
        }
        if (periodic[1] == 1) {
            if (!(position_y >= 0.0f && position_y < (float)num_y)) {
                local_y = position_y - (float)num_y * metal::floor(position_y / (float)num_y);
                cell_y = metal::max(metal::min((int)metal::floor(local_y), num_y - 1), 0);
            }
        } else {
            if (position_y < 0.0f || position_y > (float)num_y) continue;
            cell_y = metal::min(cell_y, num_y - 1);
        }
        int leaf = leaf_map[cell_x * map_y + cell_y];
        if (leaf >= 0) {
            atomic_store_explicit(&found[point], cell_patch[leaf], memory_order_relaxed);
        } else {
            // in a gap: on its wall, the cell across it, and the wall as its end
            int across_x = across_plane(local_x, cell_x, num_x, periodic[0] == 1, far_x);
            int across_y = across_plane(local_y, cell_y, num_y, periodic[1] == 1, far_y);
            bool cross_x = false, cross_y = false;
            if (across_x >= 0) {
                leaf = leaf_map[across_x * map_y + cell_y];
                cross_x = leaf >= 0;
            }
            if (leaf < 0 && across_y >= 0) {
                leaf = leaf_map[cell_x * map_y + across_y];
                cross_y = leaf >= 0;
            }
            if (leaf < 0 && across_x >= 0 && across_y >= 0) {
                leaf = leaf_map[across_x * map_y + across_y];
                cross_x = cross_y = true;
            }
            if (leaf < 0) continue;
            if (cross_x) local_x = plane_of(local_x, cell_x, across_x);
            if (cross_y) local_y = plane_of(local_y, cell_y, across_y);
        }
        float span = (float)cell_span[leaf];
        float fraction_x = (local_x - (float)cell_lower[2 * leaf]) / span;
        float fraction_y = (local_y - (float)cell_lower[2 * leaf + 1]) / span;
        float value = (float)charges[point];
        float lower_y = (1.0f - fraction_y) * value;
        float upper_y = fraction_y * value;
        int corners[4] = {cell_corners[4 * leaf], cell_corners[4 * leaf + 1],
                           cell_corners[4 * leaf + 2], cell_corners[4 * leaf + 3]};
        float weights[4] = {(1.0f - fraction_x) * lower_y, fraction_x * lower_y,
                            (1.0f - fraction_x) * upper_y, fraction_x * upper_y};
        for (int c = 0; c < 4; ++c) {
            if (SHARED) {
                atomic_fetch_add_explicit(&local_charge[offset + corners[c]], weights[c],
                                          memory_order_relaxed);
            } else {
                atomic_fetch_add_explicit(&delta[corners[c]], weights[c],
                                          memory_order_relaxed);
            }
        }
    }
    if (SHARED) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lid; k < nodes; k += threads_per_threadgroup.x) {
            float sum = 0.0f;
            for (uint c = 0; c < copies; ++c) {
                sum += atomic_load_explicit(&local_charge[c * nodes + k],
                                            memory_order_relaxed);
            }
            if (sum != 0.0f) atomic_fetch_add_explicit(&delta[k], sum, memory_order_relaxed);
        }
    }
"""

#: The deposit: float atomics into ``delta``, and the patches into ``found`` (int32: the
#: outputs of one MLX kernel are all atomic or none, and Metal has no 64-bit atomics).
_DEPOSIT = KERNEL_PACKAGE.metal_kernel(
    "patchwork_deposit_nodes",
    _SOURCE,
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
        "num_nodes",
    ],
    ["delta", "found"],
    header=_HEADER,
    atomic_outputs=True,
    threadgroup=THREADS,
)


#: The int32 copies of the last mesh's maps, with the int64 arrays they were made from.
_LAST_MAPS: list[tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]] = []


def _int32_maps(maps: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    """``maps`` as int32 (64-bit integers are slow on the GPU), made once per mesh.

    A mesh keeps its maps until it changes, so the copies of the last ones are kept and
    reused while the same arrays come with unchanged contents.
    """
    if _LAST_MAPS:
        source, converted = _LAST_MAPS[0]
        if all(
            a is b and np.array_equal(a, c)
            for a, b, c in zip(maps, source, converted, strict=True)
        ):
            return converted
    converted = tuple(np.asarray(m, dtype=np.int32) for m in maps)
    _LAST_MAPS[:] = [(maps, converted)]
    return converted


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
    maps = _int32_maps(
        (cells, periodic, leaf_map, cell_corners, cell_lower, cell_span, cell_patch)
    )
    delta = np.zeros(nodes, dtype=np.float32)
    patches = np.empty(num_points, dtype=np.int32)
    _DEPOSIT(
        points,
        charges,
        box,
        *maps,
        np.array([nodes], dtype=np.int32),
        out=(delta, patches),
        n_threads=groups * THREADS,
        template={"SHARED": shared, "SHARED_NODES": SHARED_NODES, "REPLICAS": REPLICAS},
    )
    charge += delta
    found[:] = patches
