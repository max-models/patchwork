// The CUDA version (GPU) of the gather_line_gradient kernel: one thread per marker.
//
// gather_line_gradient_numpy.py next to this file documents the arguments. The float instance computes
// in float.

#include "cunumpy/array_view.cuh"
#include "patchwork/kernels/field_line_cell.cuh"
#include "patchwork/kernels/spline_edges.cuh"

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
    const int planes = (int)field.shape[0], surfaces = (int)field.shape[1];
    const int angles = (int)field.shape[2];
    PatchworkFieldLinePoint<Real> point;
    patchwork_field_line_point(positions(0, marker), positions(1, marker), positions(2, marker),
                               &twist(0, 0), planes, surfaces, angles, lower, size_s,
                               size_angle, size_plane, &point);
    int node_s[PATCHWORK_SPLINE_MAX_NODES], node[PATCHWORK_SPLINE_MAX_NODES];
    Real weight_s[PATCHWORK_SPLINE_MAX_NODES], weight[PATCHWORK_SPLINE_MAX_NODES];
    patchwork_spline_cell(point.rel_s, surfaces, 0, degree, node_s, weight_s);
    int edge_s[PATCHWORK_SPLINE_MAX_NODES], edge[PATCHWORK_SPLINE_MAX_NODES];
    int exists_s[PATCHWORK_SPLINE_MAX_NODES], exists[PATCHWORK_SPLINE_MAX_NODES];
    Real slope_s[PATCHWORK_SPLINE_MAX_NODES], slope[PATCHWORK_SPLINE_MAX_NODES];
    patchwork_along_stencil(point.rel_s, surfaces, 0, degree, edge_s, slope_s, exists_s);
    Real in_s = Real(0), in_angle = Real(0), across = Real(0);
    // differences of the double field first: they keep their digits in float
    for (int a = 0; a <= degree; ++a) {
        int other[PATCHWORK_SPLINE_MAX_NODES];
        Real there[PATCHWORK_SPLINE_MAX_NODES];
        patchwork_spline_cell(point.rel_angle[0], angles, 1, degree, node, weight);
        patchwork_spline_cell(point.rel_angle[1], angles, 1, degree, other, there);
        const double middle = field(point.plane[0], node_s[a], node[0]);
        for (int b = 0; b <= degree; ++b)
            across += weight_s[a]
                    * (there[b] * Real(field(point.plane[1], node_s[a], other[b]) - middle)
                       - weight[b] * Real(field(point.plane[0], node_s[a], node[b]) - middle));
    }
    for (int side = 0; side < 2; ++side) {
        const int plane = point.plane[side];
        patchwork_spline_cell(point.rel_angle[side], angles, 1, degree, node, weight);
        patchwork_along_stencil(point.rel_angle[side], angles, 1, degree, edge, slope, exists);
        Real along_s = Real(0), along_angle = Real(0);
        for (int a = 0; a <= degree; ++a)
            for (int b = 0; b < degree; ++b) {
                const int after = edge[b] + 1 == angles ? 0 : edge[b] + 1;
                along_angle += weight_s[a] * slope[b]
                             * Real(field(plane, node_s[a], after)
                                    - field(plane, node_s[a], edge[b]));
            }
        for (int a = 0; a < degree; ++a) {
            if (!exists_s[a]) continue;
            for (int b = 0; b <= degree; ++b)
                along_s += slope_s[a] * weight[b]
                         * Real(field(plane, edge_s[a] + 1, node[b])
                                - field(plane, edge_s[a], node[b]));
        }
        along_angle /= Real(size_angle);
        in_angle += point.share[side] * along_angle;
        in_s += point.share[side]
              * (along_s / Real(size_s) - point.shear * point.distance[side] * along_angle);
    }
    result(0, marker) = in_s;
    result(1, marker) = in_angle;
    result(2, marker) = across / Real(size_plane) - point.pitch * in_angle;
}
