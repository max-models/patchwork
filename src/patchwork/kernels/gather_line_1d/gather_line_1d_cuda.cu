// The CUDA version (GPU) of the gather_line_1d kernel; gather_line_1d_pyccel.py next to
// this file is the Pyccel version (CPU), with the same arguments. Loaded by
// patchwork.kernels.catalog: one thread per marker.
//
// Linear interpolation of field (nodes, components) at positions (1, N) into result
// (components, N).
//
// The last four arguments are the geometry of a patchwork.LineGrid. The cell and the
// fraction are computed in double (see line_cell.cuh), the weights in Real.

#include "cunumpy/array_view.cuh"
#include "patchwork/kernels/line_cell.cuh"

template <typename Real>
__global__ void gather_line_1d(
    Array2D<Real> positions,
    Array2D<double> field,
    Array2D<Real> result,
    Array1D<double> points,
    Array1D<int> buckets,
    double inverse_bucket,
    int periodic
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= positions.shape[1]) return;
    int left;
    double fraction, turns;
    patchwork_line_cell((double)positions(0, marker), points, buckets, inverse_bucket, periodic,
                       &left, &fraction, &turns);
    const int right = (periodic && left + 2 == points.shape[0]) ? 0 : left + 1;
    const Real weight = Real(fraction);
    for (long long c = 0; c < field.shape[1]; ++c) {
        result(c, marker) =
            (Real(1) - weight) * Real(field(left, c)) + weight * Real(field(right, c));
    }
}
