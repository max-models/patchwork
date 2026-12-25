// The CUDA version (GPU) of the scatter_linear_1d kernel; scatter_linear_1d_pyccel.py next to this
// file is the Pyccel version (CPU), with the same arguments.  Loaded by
// patchwork.kernels.catalog: threads visit markers in a grid-stride loop.
//
// Linear deposit onto a 1D grid; on a periodic axis the right neighbour of the
// last node is the first node, on a bounded one a marker outside the grid uses
// the edge cell.  Each block accumulates into a copy of the grid in shared memory
// (launch with shared_mem = 8 * num_gridpoints) and adds it to field once.
//
// A template over the markers' element type Real (positions and values), deduced from
// the arguments; the field is double in both.  The double instance is the original
// code.  The float one computes the cell and accumulates the block's grid in float
// (the block holds about a thousand markers: a relative error of about 1e-7), and
// adds it to the double field: float shared-memory atomics are several times faster.

#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "patchwork/kernels/linear_cell.cuh"

template <typename Real>
__global__ void scatter_linear_1d(
    Array1D<Real> positions,
    Array1D<Real> values,
    Array1D<double> field,
    double lower_x,
    double cell_size,
    int num_gridpoints,
    int periodic_x
) {
    const long long first = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    const long long stride = blockDim.x * (long long)gridDim.x;
    // the shared memory is declared double (8 bytes a node) and holds Real nodes
    extern __shared__ double block_memory[];
    Real* block_field = reinterpret_cast<Real*>(block_memory);
    for (int index = threadIdx.x; index < num_gridpoints; index += blockDim.x) {
        block_field[index] = Real(0);
    }
    __syncthreads();
    const Real lower = Real(lower_x), size = Real(cell_size);
    for (long long marker = first; marker < positions.shape[0]; marker += stride) {
        const Real value = values(marker);
        // Dead markers have zero weight. Do not read their positions, which
        // may be outside the domain (or non-finite), or issue zero atomics.
        if (value == Real(0)) continue;
        int left, right;
        Real fraction;
        patchwork_linear_cell((positions(marker) - lower) / size,
                             num_gridpoints, periodic_x, &left, &right, &fraction);
        cunumpy_atomic_add(&block_field[left], (Real(1) - fraction) * value);
        cunumpy_atomic_add(&block_field[right], fraction * value);
    }
    __syncthreads();
    for (int index = threadIdx.x; index < num_gridpoints; index += blockDim.x) {
        const double value = block_field[index];
        if (value != 0.0) cunumpy_atomic_add(&field(index), value);
    }
}
