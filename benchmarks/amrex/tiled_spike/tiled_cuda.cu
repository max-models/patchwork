// CUDA side of the 7.2 tiled-marker spike (no patchwork API).
//
// - counting-sort buckets by linear tile / finest cell / Morton tile
//   (histogram, CUB exclusive scan, atomic scatter; sorted arrays on device)
// - deposit to a flat unique-node buffer:
//     * one-thread-per-marker atomicAdd kernel (for any / unsorted order)
//     * one-block-per-tile kernel with a shared-memory node hash table (sorted
//       markers, private per-tile accumulation, one global atomic per unique
//       node in the tile)
// - gather one-thread-per-marker grid-stride kernel.
// Positions are component-major (ndim, n). The leaf lookup and gap walls are
// those of patchwork.kernels.deposit_nodes_cuda.cu.

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

struct DevLoc {
    bool valid;
    long long leaf;
    long long cell[3];
    double local[3];
};

__device__ inline long long lin3(const long long* cells, long long c0,
                                 long long c1, long long c2) {
    return (c0 * cells[1] + c1) * cells[2] + c2;
}

__device__ inline bool cell_of_marker_dev(
    int ndim, const long long* cells, const long long* periodic,
    const double* origin, const double* spacing, const double* points,
    long long n, long long p, long long* cell, double* local) {
    for (int a = 0; a < ndim; ++a) {
        double pos = (points[(long long)a * n + p] - origin[a]) / spacing[a];
        if (!(pos > -1.0e300 && pos < 1.0e300)) return false;
        long long num = cells[a];
        double loc = pos;
        long long c = (long long)floor(pos);
        if (periodic[a] == 1) {
            if (!(pos >= 0.0 && pos < (double)num)) {
                loc = pos - (double)num * floor(pos / (double)num);
                c = (long long)floor(loc);
                if (c > num - 1) c = num - 1;
                if (c < 0) c = 0;
            }
        } else {
            if (pos < 0.0 || pos > (double)num) return false;
            if (c > num - 1) c = num - 1;
            if (c < 0) c = 0;
        }
        cell[a] = c;
        local[a] = loc;
    }
    return true;
}

__device__ inline long long across_plane_dev(double local, long long cell,
                                             long long cells, long long periodic,
                                             double far) {
    double near = floor(local + 0.5);
    double tol = 8.0 * 2.220446049250313e-16 * ((double)cells + far);
    if (!(fabs(local - near) <= tol)) return -1;
    long long other = (long long)near;
    if (cell >= other) other -= 1;
    if (other < 0) return periodic == 1 ? cells - 1 : -1;
    if (other > cells - 1) return periodic == 1 ? 0 : -1;
    return other;
}

__device__ inline double plane_of_dev(double local, long long cell,
                                      long long across) {
    return floor(local + 0.5) <= (double)cell ? (double)across + 1.0
                                              : (double)across;
}

__device__ inline bool find_leaf_dev(
    int ndim, const long long* cells, const long long* periodic,
    const long long* origin_i, const long long* spacing_i,
    const double* origin, const double* spacing, const long long* leaf_map,
    const double* points, long long n, long long p, DevLoc& loc) {
    (void)origin_i; (void)spacing_i;
    loc.valid = false;
    loc.leaf = -1;
    if (!cell_of_marker_dev(ndim, cells, periodic, origin, spacing, points, n, p,
                            loc.cell, loc.local))
        return false;
    if (ndim == 2) {
        long long nx = cells[0], ny = cells[1];
        long long leaf = leaf_map[loc.cell[0] * ny + loc.cell[1]];
        if (leaf < 0) {
            long long ax = across_plane_dev(loc.local[0], loc.cell[0], nx,
                                            periodic[0], fabs(origin[0]) / spacing[0]);
            long long ay = across_plane_dev(loc.local[1], loc.cell[1], ny,
                                            periodic[1], fabs(origin[1]) / spacing[1]);
            bool cx = false, cy = false;
            if (ax >= 0) {
                leaf = leaf_map[ax * ny + loc.cell[1]];
                cx = leaf >= 0;
            }
            if (leaf < 0 && ay >= 0) {
                leaf = leaf_map[loc.cell[0] * ny + ay];
                cy = leaf >= 0;
            }
            if (leaf < 0 && ax >= 0 && ay >= 0) {
                leaf = leaf_map[ax * ny + ay];
                cx = cy = leaf >= 0;
            }
            if (leaf < 0) return false;
            if (cx) loc.local[0] = plane_of_dev(loc.local[0], loc.cell[0], ax);
            if (cy) loc.local[1] = plane_of_dev(loc.local[1], loc.cell[1], ay);
        }
        loc.leaf = leaf;
        loc.valid = true;
        return true;
    }
    long long leaf = leaf_map[lin3(cells, loc.cell[0], loc.cell[1], loc.cell[2])];
    if (leaf < 0) {
        long long across[3];
        for (int a = 0; a < 3; ++a)
            across[a] = across_plane_dev(loc.local[a], loc.cell[a], cells[a],
                                         periodic[a], fabs(origin[a]) / spacing[a]);
        const int crossings[7] = {1, 2, 4, 3, 5, 6, 7};
        for (int k = 0; k < 7 && leaf < 0; ++k) {
            long long crossed[3];
            bool possible = true;
            for (int a = 0; a < 3; ++a) {
                crossed[a] = ((crossings[k] >> a) & 1) ? across[a] : loc.cell[a];
                if (crossed[a] < 0) possible = false;
            }
            if (!possible) continue;
            leaf = leaf_map[lin3(cells, crossed[0], crossed[1], crossed[2])];
            if (leaf < 0) continue;
            for (int a = 0; a < 3; ++a)
                if ((crossings[k] >> a) & 1)
                    loc.local[a] = plane_of_dev(loc.local[a], loc.cell[a], across[a]);
        }
        if (leaf < 0) return false;
    }
    loc.leaf = leaf;
    loc.valid = true;
    return true;
}

__device__ inline unsigned long long spread2_dev(unsigned long long x) {
    unsigned long long r = 0;
    for (int i = 0; i < 32; ++i) r |= ((x >> i) & 1ULL) << (2 * i);
    return r;
}
__device__ inline unsigned long long spread3_dev(unsigned long long x) {
    unsigned long long r = 0;
    for (int i = 0; i < 21; ++i) r |= ((x >> i) & 1ULL) << (3 * i);
    return r;
}

__device__ inline long long bucket_key_dev(
    int ndim, const long long* cells, const long long* periodic,
    const double* origin, const double* spacing, const double* points,
    long long n, long long p, int mode, long long tile_size,
    long long nbuckets) {
    long long cell[3] = {0, 0, 0};
    double local[3] = {0.0, 0.0, 0.0};
    if (!cell_of_marker_dev(ndim, cells, periodic, origin, spacing, points, n, p,
                            cell, local))
        return 0;
    if (mode == 2)
        return lin3(cells, cell[0], cell[1], ndim == 2 ? 0 : cell[2]);
    long long ts = tile_size > 0 ? tile_size : 1;
    long long tx = cell[0] / ts, ty = cell[1] / ts;
    long long tz = ndim == 3 ? cell[2] / ts : 0;
    long long ntx = (cells[0] + ts - 1) / ts;
    long long nty = (cells[1] + ts - 1) / ts;
    if (mode == 3) {
        unsigned long long key =
            ndim == 2 ? (spread2_dev((unsigned long long)tx) |
                         (spread2_dev((unsigned long long)ty) << 1))
                      : (spread3_dev((unsigned long long)tx) |
                         (spread3_dev((unsigned long long)ty) << 1) |
                         (spread3_dev((unsigned long long)tz) << 2));
        if ((long long)key >= nbuckets) return 0;
        return (long long)key;
    }
    return tx + ntx * (ty + nty * tz);
}

__device__ inline void marker_weights_dev(int ndim, const DevLoc& loc,
                                          const long long* cell_lower,
                                          const long long* cell_span,
                                          const long long* cell_corners,
                                          double* frac, const long long*& corners,
                                          int& nc) {
    nc = 1 << ndim;
    double span = (double)cell_span[loc.leaf];
    for (int a = 0; a < ndim; ++a)
        frac[a] = (loc.local[a] - (double)cell_lower[loc.leaf * ndim + a]) / span;
    corners = cell_corners + loc.leaf * nc;
}

__device__ inline double corner_weight(int ndim, const double* frac, int k) {
    double w = 1.0;
    for (int a = 0; a < ndim; ++a)
        w *= ((k >> a) & 1) ? frac[a] : (1.0 - frac[a]);
    return w;
}

__global__ void histogram_kernel(
    int ndim, const long long* cells, const long long* periodic,
    const double* origin, const double* spacing, const double* points,
    long long n, int mode, long long tile_size, long long nbuckets,
    long long* keys, long long* counts) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        long long k = bucket_key_dev(ndim, cells, periodic, origin, spacing,
                                     points, n, i, mode, tile_size, nbuckets);
        if (k < 0 || k >= nbuckets) k = 0;
        keys[i] = k;
        atomicAdd(reinterpret_cast<unsigned long long*>(&counts[k]), 1ULL);
    }
}

__global__ void scatter_kernel(
    int ndim, const double* points, const double* charges, long long n,
    const long long* keys, long long* cursor, double* sorted_points,
    double* sorted_charges, long long* perm) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        long long k = keys[i];
        unsigned long long idx =
            atomicAdd(reinterpret_cast<unsigned long long*>(&cursor[k]), 1ULL);
        long long slot = (long long)idx;
        for (int a = 0; a < ndim; ++a)
            sorted_points[(long long)a * n + slot] = points[(long long)a * n + i];
        sorted_charges[slot] = charges[i];
        if (perm) perm[slot] = i;
    }
}

__global__ void deposit_atomic_kernel(
    int ndim, const long long* cells, const long long* periodic,
    const double* origin, const double* spacing, const long long* leaf_map,
    const long long* cell_corners, const long long* cell_lower,
    const long long* cell_span, const double* points, const double* charges,
    long long n, double* field) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        DevLoc loc;
        if (!find_leaf_dev(ndim, cells, periodic, nullptr, nullptr, origin,
                           spacing, leaf_map, points, n, i, loc))
            continue;
        double frac[3];
        const long long* corners;
        int nc;
        marker_weights_dev(ndim, loc, cell_lower, cell_span, cell_corners, frac,
                           corners, nc);
        double q = charges[i];
        for (int k = 0; k < nc; ++k)
            atomicAdd(&field[corners[k]], corner_weight(ndim, frac, k) * q);
    }
}

template <int HSIZE>
__global__ void deposit_tiled_kernel(
    int ndim, const long long* cells, const long long* periodic,
    const double* origin, const double* spacing, const long long* leaf_map,
    const long long* cell_corners, const long long* cell_lower,
    const long long* cell_span, const double* points, const double* charges,
    long long n, long long nbuckets, const long long* offsets, double* field) {
    __shared__ int keys[HSIZE];
    __shared__ double vals[HSIZE];
    int tid = threadIdx.x;
    for (int i = tid; i < HSIZE; i += blockDim.x) {
        keys[i] = -1;
        vals[i] = 0.0;
    }
    __syncthreads();
    long long b = blockIdx.x;
    if (b >= nbuckets) return;
    long long start = offsets[b];
    long long end = offsets[b + 1];
    for (long long i = start + tid; i < end; i += blockDim.x) {
        DevLoc loc;
        if (!find_leaf_dev(ndim, cells, periodic, nullptr, nullptr, origin,
                           spacing, leaf_map, points, n, i, loc))
            continue;
        double frac[3];
        const long long* corners;
        int nc;
        marker_weights_dev(ndim, loc, cell_lower, cell_span, cell_corners, frac,
                           corners, nc);
        double q = charges[i];
        for (int k = 0; k < nc; ++k) {
            int node = (int)corners[k];
            double w = corner_weight(ndim, frac, k) * q;
            unsigned int h = ((unsigned int)node * 2654435761u) & (HSIZE - 1);
            while (true) {
                int old = atomicCAS(&keys[h], -1, node);
                if (old == -1 || old == node) {
                    atomicAdd(&vals[h], w);
                    break;
                }
                h = (h + 1) & (HSIZE - 1);
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < HSIZE; i += blockDim.x)
        if (keys[i] >= 0) atomicAdd(&field[keys[i]], vals[i]);
}

__global__ void gather_kernel(
    int ndim, const long long* cells, const long long* periodic,
    const double* origin, const double* spacing, const long long* leaf_map,
    const long long* cell_corners, const long long* cell_lower,
    const long long* cell_span, const double* points, long long n,
    const double* field, double* result) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        DevLoc loc;
        if (!find_leaf_dev(ndim, cells, periodic, nullptr, nullptr, origin,
                           spacing, leaf_map, points, n, i, loc)) {
            result[i] = 0.0;
            continue;
        }
        double frac[3];
        const long long* corners;
        int nc;
        marker_weights_dev(ndim, loc, cell_lower, cell_span, cell_corners, frac,
                           corners, nc);
        double value = 0.0;
        for (int k = 0; k < nc; ++k)
            value += corner_weight(ndim, frac, k) * field[corners[k]];
        result[i] = value;
    }
}

long long* g_keys = nullptr;
long long* g_counts = nullptr;
long long* g_offsets = nullptr;
long long* g_cursor = nullptr;
long long g_cap_n = 0, g_cap_b = 0;
void* g_temp = nullptr;
size_t g_temp_cap = 0;

void ensure_n(long long n) {
    if (n <= g_cap_n) return;
    if (g_keys) cudaFree(g_keys);
    cudaMalloc(&g_keys, (size_t)n * sizeof(long long));
    g_cap_n = n;
}
void ensure_b(long long b) {
    if (b <= g_cap_b) return;
    if (g_counts) cudaFree(g_counts);
    if (g_offsets) cudaFree(g_offsets);
    if (g_cursor) cudaFree(g_cursor);
    cudaMalloc(&g_counts, (size_t)(b + 1) * sizeof(long long));
    cudaMalloc(&g_offsets, (size_t)(b + 1) * sizeof(long long));
    cudaMalloc(&g_cursor, (size_t)(b + 1) * sizeof(long long));
    if (g_counts) cudaMemset(g_counts, 0, (size_t)(b + 1) * sizeof(long long));
    if (g_offsets) cudaMemset(g_offsets, 0, (size_t)(b + 1) * sizeof(long long));
    if (g_cursor) cudaMemset(g_cursor, 0, (size_t)(b + 1) * sizeof(long long));
    g_cap_b = b;
}

inline int blocks_for(long long n) {
    long long blocks = (n + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 4096) blocks = 4096;
    return (int)blocks;
}

}  // namespace

extern "C" int tiled_gpu_build(
    int ndim, const long long* cells, const long long* periodic,
    const double* origin, const double* spacing, const long long* leaf_map,
    const long long* cell_lower, const long long* cell_span,
    const double* points, const double* charges, long long n, int mode,
    long long tile_size, long long nbuckets, double* sorted_points,
    double* sorted_charges, long long* perm) {
    (void)leaf_map; (void)cell_lower; (void)cell_span;
    ensure_n(n);
    ensure_b(nbuckets);
    cudaMemsetAsync(g_counts, 0, (size_t)(nbuckets + 1) * sizeof(long long));
    int blocks = blocks_for(n);
    histogram_kernel<<<blocks, 256>>>(ndim, cells, periodic, origin, spacing,
                                       points, n, mode, tile_size, nbuckets,
                                       g_keys, g_counts);
    size_t temp_bytes = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, temp_bytes, g_counts, g_offsets,
                                  (int)(nbuckets + 1));
    if (temp_bytes > g_temp_cap) {
        if (g_temp) cudaFree(g_temp);
        cudaMalloc(&g_temp, temp_bytes);
        g_temp_cap = temp_bytes;
    }
    cub::DeviceScan::ExclusiveSum(g_temp, temp_bytes, g_counts, g_offsets,
                                  (int)(nbuckets + 1));
    cudaMemcpyAsync(g_cursor, g_offsets, (size_t)nbuckets * sizeof(long long),
                    cudaMemcpyDeviceToDevice);
    scatter_kernel<<<blocks, 256>>>(ndim, points, charges, n, g_keys, g_cursor,
                                    sorted_points, sorted_charges, perm);
    return (int)cudaGetLastError();
}

extern "C" int tiled_gpu_get_buckets(long long* host_counts,
                                      long long* host_offsets,
                                      long long nbuckets) {
    if (host_counts)
        cudaMemcpy(host_counts, g_counts,
                   (size_t)nbuckets * sizeof(long long),
                   cudaMemcpyDeviceToHost);
    if (host_offsets)
        cudaMemcpy(host_offsets, g_offsets,
                   (size_t)(nbuckets + 1) * sizeof(long long),
                   cudaMemcpyDeviceToHost);
    return 0;
}

extern "C" int tiled_gpu_deposit(
    int ndim, const long long* cells, const long long* periodic,
    const double* origin, const double* spacing, const long long* leaf_map,
    const long long* cell_corners, const long long* cell_lower,
    const long long* cell_span, const double* points, const double* charges,
    long long n, double* field, long long nnodes, int reset, int tiled,
    long long nbuckets) {
    if (reset) cudaMemsetAsync(field, 0, (size_t)nnodes * sizeof(double));
    if (tiled && nbuckets > 0) {
        int hsize = 2048;
        int blocks = (int)std::min<long long>(nbuckets, 65535);
        if (blocks < 1) blocks = 1;
        if (hsize == 2048)
            deposit_tiled_kernel<2048><<<blocks, 256>>>(
                ndim, cells, periodic, origin, spacing, leaf_map, cell_corners,
                cell_lower, cell_span, points, charges, n, nbuckets, g_offsets,
                field);
        return (int)cudaGetLastError();
    }
    int blocks = blocks_for(n);
    deposit_atomic_kernel<<<blocks, 256>>>(
        ndim, cells, periodic, origin, spacing, leaf_map, cell_corners,
        cell_lower, cell_span, points, charges, n, field);
    return (int)cudaGetLastError();
}

extern "C" int tiled_gpu_gather(
    int ndim, const long long* cells, const long long* periodic,
    const double* origin, const double* spacing, const long long* leaf_map,
    const long long* cell_corners, const long long* cell_lower,
    const long long* cell_span, const double* points, long long n,
    const double* field, double* result) {
    int blocks = blocks_for(n);
    gather_kernel<<<blocks, 256>>>(ndim, cells, periodic, origin, spacing,
                                   leaf_map, cell_corners, cell_lower,
                                   cell_span, points, n, field, result);
    return (int)cudaGetLastError();
}

extern "C" int tiled_gpu_mem_usage(long long* bytes) {
    *bytes = g_cap_n * (long long)sizeof(long long) +
             3 * (g_cap_b + 1) * (long long)sizeof(long long) +
             (long long)g_temp_cap;
    return 0;
}
