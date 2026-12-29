// The CUDA version (GPU) of the scatter_field_lines kernel: one thread per marker, with atomic adds.
//
// scatter_field_lines_numpy.py next to this file documents the arguments. The float instance computes
// in float.

#include "cunumpy/array_view.cuh"
#include "patchwork/kernels/field_line_markers.cuh"

template <typename Real>
__global__ void scatter_field_lines(
    Array2D<Real> positions,
    Array1D<Real> values,
    Array3D<double> field,
    Array2D<double> twist,
    double lower,
    double size_s,
    double size_angle,
    double size_plane,
    int degree
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= positions.shape[1]) return;
    const Real value = values(marker);
    if (value == Real(0)) return;
    patchwork_line_scatter(
        &field(0, 0, 0), (int)field.shape[0], (int)field.shape[1], (int)field.shape[2],
        &twist(0, 0), lower, size_s, size_angle, size_plane, degree,
        positions(0, marker), positions(1, marker), positions(2, marker), value);
}
