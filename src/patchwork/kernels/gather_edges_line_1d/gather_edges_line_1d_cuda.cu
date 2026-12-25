// The CUDA version (GPU) of the gather_edges_line_1d kernel; gather_edges_line_1d_pyccel.py next to
// this file is the Pyccel version (CPU), with the same arguments. Loaded by
// patchwork.kernels.catalog: one thread per marker.
//
// The edge field of edges (nodes, 1) at positions (1, N) into result (1, N).
//
// The last four arguments are the geometry of a patchwork.LineGrid. The cell and the
// fraction are computed in double (see line_cell.cuh), the weights in Real.

#include "cunumpy/array_view.cuh"
#include "patchwork/kernels/line_cell.cuh"

template <typename Real>
__global__ void gather_edges_line_1d(
    Array2D<Real> positions,
    Array2D<double> edges,
    Array2D<Real> result,
    Array1D<double> points,
    Array1D<int> buckets,
    double inverse_bucket,
    int periodic
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= positions.shape[1]) return;
    int cell;
    double fraction, turns;
    patchwork_line_cell((double)positions(0, marker), points, buckets, inverse_bucket, periodic,
                       &cell, &fraction, &turns);
    // the fraction is NaN for a NaN position, and so is the field there
    result(0, marker) = fraction != fraction
        ? Real(fraction)
        : Real(edges(cell, 0)) / Real(points(cell + 1) - points(cell));
}
