// The CUDA version (GPU) of the scatter_linear_3d kernel; scatter_linear_3d_pyccel.py next to this
// file is the Pyccel version (CPU), with the same arguments.  Loaded by
// patchwork.kernels.catalog: one thread per marker.
//
// Trilinear deposit of values (components, N) at positions (3, N) onto field, with atomic
// adds.  field is the grid (nx, ny, nz, components) reshaped to
// (nx * ny * nz, components), as in gather_linear_3d: cell (i, j, k) is row
// (i * ny + j) * nz + k.
//
// The lanes of a warp that share a cell (markers stored in cell order, or just
// clustered, make that most of them) add their contributions with warp shuffles, and
// the first of them adds the sum to the field: one set of atomics per cell and warp
// instead of per marker.  A marker whose values are all zero deposits nothing and its
// position is not read (a dead marker may have any position).
//
// A template over the markers' element type Real (positions and values), deduced from
// the arguments; the field is double in both.  The double instance is the original
// arithmetic.  The float one computes the cells, weights, products and warp sums in
// float (GPUs without full float64 throughput run it many times faster).  When the
// float32 grid fits in 48 KiB of shared memory (PATCHWORK_SHARED_FLOAT_VALUES values),
// each block accumulates its grid in float there and adds the block totals to the
// double field once, so the double atomics run once per node and block instead of once
// per cell and warp; larger grids convert each warp sum to double for the atomic add.
// The caller (patchwork.fields.weighting, shared_mem=4 * field.size) allocates that memory.

#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "patchwork/kernels/linear_cell.cuh"

// Must match SHARED_FLOAT_VALUES in patchwork.fields.weighting.
#define PATCHWORK_SHARED_FLOAT_VALUES 12288

template <typename Real>
__global__ void scatter_linear_3d(
    Array2D<Real> positions,
    Array2D<Real> values,
    Array2D<double> field,
    double lower_x,
    double lower_y,
    double lower_z,
    double cell_size_x,
    double cell_size_y,
    double cell_size_z,
    int num_x,
    int num_y,
    int num_z,
    int periodic_x,
    int periodic_y,
    int periodic_z
) {
    // no early return: every lane of the warp takes part in the warp operations
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    const long long num_components = values.shape[0];
    const long long num_values = (long long)num_x * num_y * num_z * num_components;
    const bool shared = sizeof(Real) == sizeof(float) &&
                        num_values <= PATCHWORK_SHARED_FLOAT_VALUES;
    extern __shared__ float block_field[];
    if (shared) {
        for (long long k = threadIdx.x; k < num_values; k += blockDim.x)
            block_field[k] = 0.0f;
        __syncthreads();
    }
    bool alive = false;
    if (marker < positions.shape[1]) {
        for (long long c = 0; c < num_components; ++c) alive |= values(c, marker) != Real(0);
    }
    int i[2] = {0, 0}, j[2] = {0, 0}, k[2] = {0, 0};
    Real weight[8] = {Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0)};
    long long cell = -1;  // the same cell, the same eight nodes
    if (alive) {
        Real fx, fy, fz;
        patchwork_linear_cell((positions(0, marker) - Real(lower_x)) / Real(cell_size_x), num_x,
                             periodic_x, &i[0], &i[1], &fx);
        patchwork_linear_cell((positions(1, marker) - Real(lower_y)) / Real(cell_size_y), num_y,
                             periodic_y, &j[0], &j[1], &fy);
        patchwork_linear_cell((positions(2, marker) - Real(lower_z)) / Real(cell_size_z), num_z,
                             periodic_z, &k[0], &k[1], &fz);
        const Real wx[2] = {Real(1) - fx, fx};
        const Real wy[2] = {Real(1) - fy, fy};
        const Real wz[2] = {Real(1) - fz, fz};
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b)
                for (int d = 0; d < 2; ++d) weight[4 * a + 2 * b + d] = wx[a] * wy[b] * wz[d];
        cell = ((long long)i[0] * num_y + j[0]) * num_z + k[0];
    }
    const unsigned group = __match_any_sync(0xffffffffu, (unsigned long long)cell);
    const int lane = threadIdx.x & 31;
    const bool leader = (__ffs(group) - 1) == lane;
    for (long long c = 0; c < num_components; ++c) {
        const Real value = alive ? values(c, marker) : Real(0);
        Real own[8], sum[8];
        for (int n = 0; n < 8; ++n) own[n] = weight[n] * value;
        if (group == 0xffffffffu) {  // the whole warp in one cell: a butterfly sum (uniform)
            for (int n = 0; n < 8; ++n) sum[n] = own[n];
            for (int offset = 16; offset > 0; offset >>= 1)
                for (int n = 0; n < 8; ++n) sum[n] += __shfl_xor_sync(group, sum[n], offset);
        } else {
            for (int n = 0; n < 8; ++n) sum[n] = Real(0);
            for (unsigned rest = group; rest; rest &= rest - 1) {
                const int source = __ffs(rest) - 1;
                for (int n = 0; n < 8; ++n) sum[n] += __shfl_sync(group, own[n], source);
            }
        }
        if (leader && cell >= 0) {
            for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b)
                    for (int d = 0; d < 2; ++d) {
                        const long long row = ((long long)i[a] * num_y + j[b]) * num_z + k[d];
                        const Real total = sum[4 * a + 2 * b + d];
                        if (shared) {
                            cunumpy_atomic_add(
                                &block_field[row * num_components + c], total);
                        } else {
                            cunumpy_atomic_add(&field(row, c), (double)total);
                        }
                    }
        }
    }
    if (shared) {
        __syncthreads();
        for (long long k = threadIdx.x; k < num_values; k += blockDim.x) {
            const float value = block_field[k];
            if (value != 0.0f) {
                const long long c = k % num_components;
                const long long row = k / num_components;
                cunumpy_atomic_add(&field(row, c), (double)value);
            }
        }
    }
}
