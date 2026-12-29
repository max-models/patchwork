// patchwork/kernels/field_line_markers.cuh: the gradient at one point on a field line, and the
// deposit of one charge there, for the CUDA kernels.
//
// The CUDA version of field_line_markers.hpp. Templated on Real: the float instances of the
// kernels compute in float, on the double field.

#ifndef PATCHWORK_KERNELS_FIELD_LINE_MARKERS_CUH
#define PATCHWORK_KERNELS_FIELD_LINE_MARKERS_CUH

#include "cunumpy/atomic.cuh"
#include "patchwork/kernels/field_line_cell.cuh"
#include "patchwork/kernels/spline_edges.cuh"

// The values on the nodes of all planes, field(plane, surface, angle).
struct PatchworkLineField {
    double* values;
    int surfaces, angles;

    __device__ __forceinline__ double& operator()(int plane, int surface, int node) const {
        return values[((long long)plane * surfaces + surface) * angles + node];
    }
};

// d/ds, d/dtheta and d/dphi of `field` (planes, surfaces, angles) at (s, angle, turn).
template <typename Real>
__device__ __forceinline__ void patchwork_line_gradient(
    double* values, int planes, int surfaces, int angles, const double* twist, double lower,
    double size_s, double size_angle, double size_plane, int degree, Real s, Real angle, Real turn,
    Real* gradient
) {
    const PatchworkLineField field = {values, surfaces, angles};
    PatchworkFieldLinePoint<Real> point;
    patchwork_field_line_point(s, angle, turn, twist, planes, surfaces, angles, lower, size_s,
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
    gradient[0] = in_s;
    gradient[1] = in_angle;
    gradient[2] = across / Real(size_plane) - point.pitch * in_angle;
}

// Adds `value` at (s, angle, turn) to the nodes of `field`, atomically.
template <typename Real>
__device__ __forceinline__ void patchwork_line_scatter(
    double* values, int planes, int surfaces, int angles, const double* twist, double lower,
    double size_s, double size_angle, double size_plane, int degree, Real s, Real angle, Real turn,
    Real value
) {
    const PatchworkLineField field = {values, surfaces, angles};
    PatchworkFieldLinePoint<Real> point;
    patchwork_field_line_point(s, angle, turn, twist, planes, surfaces, angles, lower, size_s,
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

#endif  // PATCHWORK_KERNELS_FIELD_LINE_MARKERS_CUH
