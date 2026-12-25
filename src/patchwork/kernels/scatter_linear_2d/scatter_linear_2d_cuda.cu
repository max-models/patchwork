// The CUDA version (GPU) of the scatter_linear_2d kernel; scatter_linear_2d_pyccel.py next to this
// file is the Pyccel version (CPU), with the same arguments.  Loaded by
// patchwork.kernels.catalog: one thread per marker.
//
// Bilinear deposit of values (components, N) at positions (2, N) onto field
// (nx, ny, components), with atomic adds.
//
// Markers stored in cell order (or just clustered) put all 32 lanes of a warp in
// the same cell, and their atomic adds to the same four nodes then serialize.  The
// lanes of a warp that share a cell therefore add their contributions with warp
// shuffles, and the first of them adds the sum to the field: one set of atomics per
// cell and warp instead of per marker.  A marker whose values are all zero deposits
// nothing and its position is not read (a dead marker may have any position).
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
__global__ void scatter_linear_2d(
    Array2D<Real> positions,
    Array2D<Real> values,
    Array3D<double> field,
    double lower_x,
    double lower_y,
    double cell_size_x,
    double cell_size_y,
    int num_x,
    int num_y,
    int periodic_x,
    int periodic_y
) {
    // no early return: every lane of the warp takes part in the warp operations
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    const long long num_components = values.shape[0];
    const long long num_values = (long long)num_x * num_y * num_components;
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
    int i_left = 0, i_right = 0, j_left = 0, j_right = 0;
    Real w_ll = Real(0), w_lr = Real(0), w_ul = Real(0), w_ur = Real(0);
    long long cell = -1;  // the same cell, the same four nodes
    if (alive) {
        Real fx, fy;
        patchwork_linear_cell((positions(0, marker) - Real(lower_x)) / Real(cell_size_x), num_x,
                             periodic_x, &i_left, &i_right, &fx);
        patchwork_linear_cell((positions(1, marker) - Real(lower_y)) / Real(cell_size_y), num_y,
                             periodic_y, &j_left, &j_right, &fy);
        w_ll = (Real(1) - fx) * (Real(1) - fy);
        w_lr = fx * (Real(1) - fy);
        w_ul = (Real(1) - fx) * fy;
        w_ur = fx * fy;
        cell = (long long)i_left * num_y + j_left;
    }
    const unsigned group = __match_any_sync(0xffffffffu, (unsigned long long)cell);
    const int lane = threadIdx.x & 31;
    const bool leader = (__ffs(group) - 1) == lane;
    for (long long c = 0; c < num_components; ++c) {
        const Real value = alive ? values(c, marker) : Real(0);
        const Real own_ll = w_ll * value, own_lr = w_lr * value;
        const Real own_ul = w_ul * value, own_ur = w_ur * value;
        Real sum_ll = own_ll, sum_lr = own_lr, sum_ul = own_ul, sum_ur = own_ur;
        if (group == 0xffffffffu) {  // the whole warp in one cell: a butterfly sum (uniform)
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum_ll += __shfl_xor_sync(group, sum_ll, offset);
                sum_lr += __shfl_xor_sync(group, sum_lr, offset);
                sum_ul += __shfl_xor_sync(group, sum_ul, offset);
                sum_ur += __shfl_xor_sync(group, sum_ur, offset);
            }
        } else {
            sum_ll = sum_lr = sum_ul = sum_ur = Real(0);
            for (unsigned rest = group; rest; rest &= rest - 1) {
                const int source = __ffs(rest) - 1;
                sum_ll += __shfl_sync(group, own_ll, source);
                sum_lr += __shfl_sync(group, own_lr, source);
                sum_ul += __shfl_sync(group, own_ul, source);
                sum_ur += __shfl_sync(group, own_ur, source);
            }
        }
        if (leader && cell >= 0) {
            if (shared) {
                const long long c0 = c;
                const long long row_left = (long long)i_left * num_y;
                const long long row_right = (long long)i_right * num_y;
                cunumpy_atomic_add(
                    &block_field[(row_left + j_left) * num_components + c0], sum_ll);
                cunumpy_atomic_add(
                    &block_field[(row_right + j_left) * num_components + c0], sum_lr);
                cunumpy_atomic_add(
                    &block_field[(row_left + j_right) * num_components + c0], sum_ul);
                cunumpy_atomic_add(
                    &block_field[(row_right + j_right) * num_components + c0], sum_ur);
            } else {
                cunumpy_atomic_add(&field(i_left, j_left, c), (double)sum_ll);
                cunumpy_atomic_add(&field(i_right, j_left, c), (double)sum_lr);
                cunumpy_atomic_add(&field(i_left, j_right, c), (double)sum_ul);
                cunumpy_atomic_add(&field(i_right, j_right, c), (double)sum_ur);
            }
        }
    }
    if (shared) {
        __syncthreads();
        for (long long k = threadIdx.x; k < num_values; k += blockDim.x) {
            const float value = block_field[k];
            if (value != 0.0f) {
                const long long c = k % num_components;
                const long long node = k / num_components;
                const int i = node / num_y;
                const int j = node - (long long)i * num_y;
                cunumpy_atomic_add(&field(i, j, c), (double)value);
            }
        }
    }
}
