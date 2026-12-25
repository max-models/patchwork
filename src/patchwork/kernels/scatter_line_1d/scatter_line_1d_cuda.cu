// The CUDA version (GPU) of the scatter_line_1d kernel; scatter_line_1d_pyccel.py next to
// this file is the Pyccel version (CPU), with the same arguments. Loaded by
// patchwork.kernels.catalog: one thread per marker, atomic adds.
//
// Linear deposit of values (N,) at positions (N,) onto field, one entry per node.
//
// The last four arguments are the geometry of a patchwork.LineGrid. The cell and the
// fraction are computed in double (see line_cell.cuh), the weights in Real.

#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "patchwork/kernels/line_cell.cuh"

template <typename Real>
__global__ void scatter_line_1d(
    Array1D<Real> positions,
    Array1D<Real> values,
    Array1D<double> field,
    Array1D<double> points,
    Array1D<int> buckets,
    double inverse_bucket,
    int periodic
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= positions.shape[0]) return;
    const Real value = values(marker);
    // dead markers have zero weight: skip them without reading their positions
    if (value == Real(0)) return;
    int left;
    double fraction, turns;
    patchwork_line_cell((double)positions(marker), points, buckets, inverse_bucket, periodic,
                       &left, &fraction, &turns);
    const int right = (periodic && left + 2 == points.shape[0]) ? 0 : left + 1;
    const Real weight = Real(fraction);
    cunumpy_atomic_add(&field(left), (double)((Real(1) - weight) * value));
    cunumpy_atomic_add(&field(right), (double)(weight * value));
}
