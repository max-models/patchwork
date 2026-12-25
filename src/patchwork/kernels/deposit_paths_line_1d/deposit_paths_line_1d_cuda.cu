// The CUDA version (GPU) of the deposit_paths_line_1d kernel; deposit_paths_line_1d_pyccel.py next to
// this file is the Pyccel version (CPU), with the same arguments. Loaded by
// patchwork.kernels.catalog: one thread per path, atomic adds.
//
// The current of charges (N,) moving from start to end (1, N), added to edges (nodes, 1):
// all of the charge for the cells between the first and the last one, the difference of
// scatter_line_1d's weights in those two.
//
// The last four arguments are the geometry of a patchwork.LineGrid. The cell and the
// fraction are computed in double (see line_cell.cuh), the weights in Real.

#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "patchwork/kernels/line_cell.cuh"

template <typename Real>
__global__ void deposit_paths_line_1d(
    Array2D<Real> start,
    Array2D<Real> end,
    Array1D<Real> charges,
    Array2D<double> edges,
    Array1D<double> points,
    Array1D<int> buckets,
    double inverse_bucket,
    int periodic
) {
    const long long path = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (path >= charges.shape[0]) return;
    const Real q = charges(path);
    const double a = start(0, path), b = end(0, path);
    if (q == Real(0) || a == b) return;
    const double scaled_a = (a - points(0)) * inverse_bucket;
    const double scaled_b = (b - points(0)) * inverse_bucket;
    if (!(scaled_a > -1.0e300 && scaled_a < 1.0e300 && scaled_b > -1.0e300
          && scaled_b < 1.0e300)) return;
    const int num_cells = (int)points.shape[0] - 1;
    int cell, cell_b;
    double fraction_a, fraction_b, turns_a, turns_b;
    patchwork_line_cell(a, points, buckets, inverse_bucket, periodic, &cell, &fraction_a,
                       &turns_a);
    patchwork_line_cell(b, points, buckets, inverse_bucket, periodic, &cell_b, &fraction_b,
                       &turns_b);
    // whole turns apart from the path of fewer than num_cells crossings that is left
    double turns = turns_b - turns_a;
    int crossed = cell_b - cell;
    if (turns > 0.0 && crossed < 0) {
        turns -= 1.0;
        crossed += num_cells;
    } else if (turns < 0.0 && crossed > 0) {
        turns += 1.0;
        crossed -= num_cells;
    }
    if (turns != 0.0) {
        for (int i = 0; i < num_cells; ++i) cunumpy_atomic_add(&edges(i, 0), (double)q * turns);
    }
    const Real fa = Real(fraction_a), fb = Real(fraction_b);
    if (crossed == 0) {
        cunumpy_atomic_add(&edges(cell, 0), (double)(q * Real(fraction_b - fraction_a)));
    } else if (crossed > 0) {
        cunumpy_atomic_add(&edges(cell, 0), (double)(q * (Real(1) - fa)));
        for (int i = 1; i < crossed; ++i) {
            if (++cell == num_cells) cell = 0;
            cunumpy_atomic_add(&edges(cell, 0), (double)q);
        }
        cunumpy_atomic_add(&edges(cell_b, 0), (double)(q * fb));
    } else {
        cunumpy_atomic_add(&edges(cell, 0), (double)(-q * fa));
        for (int i = 1; i < -crossed; ++i) {
            if (--cell < 0) cell = num_cells - 1;
            cunumpy_atomic_add(&edges(cell, 0), (double)-q);
        }
        cunumpy_atomic_add(&edges(cell_b, 0), (double)(-q * (Real(1) - fb)));
    }
}
