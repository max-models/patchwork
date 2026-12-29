// The CUDA version (GPU) of the gather_line_gradient kernel: one thread per marker.
//
// gather_line_gradient_numpy.py next to this file documents the arguments. The float instance computes
// in float.

#include "cunumpy/array_view.cuh"
#include "patchwork/kernels/field_line_markers.cuh"

template <typename Real>
__global__ void gather_line_gradient(
    Array2D<Real> positions,
    Array3D<double> field,
    Array2D<Real> result,
    Array2D<double> twist,
    double lower,
    double size_s,
    double size_angle,
    double size_plane,
    int degree
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= positions.shape[1]) return;
    Real slope[3];
    patchwork_line_gradient(
        &field(0, 0, 0), (int)field.shape[0], (int)field.shape[1], (int)field.shape[2],
        &twist(0, 0), lower, size_s, size_angle, size_plane, degree,
        positions(0, marker), positions(1, marker), positions(2, marker), slope);
    for (int c = 0; c < 3; ++c) result(c, marker) = slope[c];
}
