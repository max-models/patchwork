// The CUDA version (GPU) of the scatter_field_lines kernel: one thread per marker, with atomic adds.
//
// scatter_field_lines_numpy.py next to this file documents the arguments. The float instance computes
// in float.

#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "patchwork/kernels/field_line_cell.cuh"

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
    const int planes = (int)field.shape[0], surfaces = (int)field.shape[1];
    const int angles = (int)field.shape[2];
    PatchworkFieldLinePoint<Real> point;
    patchwork_field_line_point(positions(0, marker), positions(1, marker), positions(2, marker),
                               &twist(0, 0), planes, surfaces, angles, lower, size_s,
                               size_angle, size_plane, &point);
    int node_s[PATCHWORK_SPLINE_MAX_NODES], node[PATCHWORK_SPLINE_MAX_NODES];
    Real weight_s[PATCHWORK_SPLINE_MAX_NODES], weight[PATCHWORK_SPLINE_MAX_NODES];
    patchwork_spline_cell(point.rel_s, surfaces, 0, degree, node_s, weight_s);
    for (int side = 0; side < 2; ++side) {
        patchwork_spline_cell(point.rel_angle[side], angles, 1, degree, node, weight);
        for (int a = 0; a <= degree; ++a) {
            const Real part = point.share[side] * value * weight_s[a];
            for (int b = 0; b <= degree; ++b)
                cunumpy_atomic_add(&field(point.plane[side], node_s[a], node[b]),
                                   (double)(part * weight[b]));
        }
    }
}
