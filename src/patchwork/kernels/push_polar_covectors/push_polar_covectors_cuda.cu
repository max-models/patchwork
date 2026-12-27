// The CUDA version (GPU) of the push_polar_covectors kernel: one thread per marker.
// push_polar_covectors_numpy.py next to this file documents the arguments. The float
// instance computes in float.

#include "cunumpy/array_view.cuh"
#include "patchwork/kernels/spline_cell.cuh"
#include "patchwork/kernels/spline_edges.cuh"

template <typename Real>
__global__ void push_polar_covectors(
    Array2D<Real> positions,
    Array2D<Real> covectors,
    Array2D<Real> result,
    Array2D<double> circle,
    double cell_size,
    int degree,
    double minor_radius,
    double elongation,
    double triangularity,
    double major_radius,
    int toroidal
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= positions.shape[1]) return;
    const int num = (int)circle.shape[1];
    const Real s = positions(0, marker);
    const Real rel = positions(1, marker) / Real(cell_size);
    int node[4], exists[4];
    Real weight[4];
    patchwork_spline_cell(rel, num, 1, degree, node, weight);
    Real vc = Real(0), vs = Real(0), dc = Real(0), ds = Real(0);
    for (int a = 0; a <= degree; ++a) {
        vc += weight[a] * Real(circle(0, node[a]));
        vs += weight[a] * Real(circle(1, node[a]));
    }
    patchwork_along_stencil(rel, num, 1, degree, node, weight, exists);
    for (int a = 0; a < degree; ++a) {
        const int after = node[a] + 1 == num ? 0 : node[a] + 1;
        dc += weight[a] * Real(circle(0, after) - circle(0, node[a]));
        ds += weight[a] * Real(circle(1, after) - circle(1, node[a]));
    }
    dc /= Real(cell_size);
    ds /= Real(cell_size);
    const Real along_s = covectors(0, marker);
    const Real along_angle = covectors(1, marker) / s;
    const Real inverse = Real(1) / (vc * ds - vs * dc);
    const Real in_p = (ds * along_s - vs * along_angle) * inverse;
    const Real in_q = (vc * along_angle - dc * along_s) * inverse;
    const Real p = s * vc, q = s * vs;
    const Real shape = Real(triangularity);
    const Real in_radius = in_p / Real(minor_radius);
    const Real in_height =
        (in_q + Real(2) * shape * q * in_p) / Real(elongation * minor_radius);
    if (positions.shape[0] == 3 && toroidal == 1) {
        const Real radius = Real(major_radius) + Real(minor_radius) * (p - shape * q * q);
        const Real turn = covectors(2, marker) / radius;
        const Real angle = positions(2, marker);
        const Real cosine = cos(angle), sine = sin(angle);
        result(0, marker) = in_radius * cosine - turn * sine;
        result(1, marker) = -in_radius * sine - turn * cosine;
        result(2, marker) = in_height;
        return;
    }
    if (positions.shape[0] == 3) result(2, marker) = covectors(2, marker);
    result(0, marker) = in_radius;
    result(1, marker) = in_height;
}
