// B-spline deposit of degree 0 to 3 of marker values into the blocks of many patches.
//
// The CUDA version of the scatter_blocks kernel, with the arguments of
// scatter_blocks_pyccel.py (see its docstring): one thread per marker, the stencil of
// each axis from patchwork's spline_cell (bounded axes), the values added with atomics
// (equal to the host versions to rounding, not in the order of the markers).

#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "cunumpy/index.cuh"
#include "patchwork/kernels/spline_cell.cuh"

extern "C" __global__ void scatter_blocks(
    Array2D<double> rel,
    Array2D<long long> count,
    Array2D<long long> stride,
    Array1D<long long> base,
    Array1D<double> values,
    int degree,
    Array1D<double> buffer
) {
    long long num_markers = rel.shape[1];
    CUNUMPY_THREAD_1D(i, num_markers);
    const double value = values(i);
    if (value == 0.0) return;
    const int ndim = (int)rel.shape[0];
    int node[3][PATCHWORK_SPLINE_MAX_NODES];
    double weight[3][PATCHWORK_SPLINE_MAX_NODES];
    int size[3] = {1, 1, 1};
    for (int a = 0; a < 3; ++a) {
        node[a][0] = 0;
        weight[a][0] = 1.0;
    }
    for (int a = 0; a < ndim; ++a) {
        size[a] = degree + 1;
        patchwork_spline_cell(rel(a, i), (int)count(a, i), 0, degree, node[a], weight[a]);
    }
    for (int p = 0; p < size[0]; ++p) {
        long long at_x = base(i) + node[0][p] * stride(0, i);
        double w_x = weight[0][p] * value;
        for (int q = 0; q < size[1]; ++q) {
            long long at_y = at_x;
            double w_y = w_x;
            if (ndim > 1) {
                at_y = at_x + node[1][q] * stride(1, i);
                w_y = w_x * weight[1][q];
            }
            for (int r = 0; r < size[2]; ++r) {
                long long at = at_y;
                double w = w_y;
                if (ndim > 2) {
                    at = at_y + node[2][r] * stride(2, i);
                    w = w_y * weight[2][r];
                }
                cunumpy_atomic_add(&buffer(at), w);
            }
        }
    }
}
