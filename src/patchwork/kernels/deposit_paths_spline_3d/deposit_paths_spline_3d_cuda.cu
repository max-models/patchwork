// The CUDA version (GPU) of the deposit_paths_spline_3d kernel; deposit_paths_spline_3d_pyccel.py
// next to this file is the Pyccel version (CPU), with the same arguments.  Loaded by
// patchwork.kernels.catalog: one thread per path, atomic adds.
//
// The current of charges (N,) moving from start to end (3, N) on the spline edge
// functions of degree 1 to 3, every piece between knot planes and walls integrated
// exactly by Gauss-Legendre quadrature.

#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "patchwork/kernels/spline_cell.cuh"
#include "patchwork/kernels/spline_edges.cuh"

template <typename Real>
__global__ void deposit_paths_spline_3d(
    Array2D<Real> start,
    Array2D<Real> end,
    Array1D<Real> charges,
    Array4D<double> edges,
    double lower_x,
    double lower_y,
    double lower_z,
    double cell_size_x,
    double cell_size_y,
    double cell_size_z,
    int num_x,
    int num_y,
    int num_z,
    int periodic_x,
    int periodic_y,
    int periodic_z,
    int degree
) {
    const long long path = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (path >= start.shape[1]) return;
    const Real q = charges(path);
    if (q == Real(0.0)) return;
    const int num[3] = {num_x, num_y, num_z};
    const int periodic[3] = {periodic_x, periodic_y, periodic_z};
    const Real lower[3] = {Real(lower_x), Real(lower_y), Real(lower_z)};
    const Real cell[3] = {Real(cell_size_x), Real(cell_size_y), Real(cell_size_z)};
    Real r0[3], r1[3], a0[3], a1[3], p0[3], step[3];
    Real cuts[PATCHWORK_SPLINE_MAX_CUTS], point[5], weight[5];
    int edge_x[4]; Real along_x[4]; int exists_x[4];
    int node_x[4]; Real across_x[4];
    int edge_y[4]; Real along_y[4]; int exists_y[4];
    int node_y[4]; Real across_y[4];
    int edge_z[4]; Real along_z[4]; int exists_z[4];
    int node_z[4]; Real across_z[4];
    Real extent = Real(0.0);
    for (int d = 0; d < 3; ++d) {
        if (!(start(d, path) - start(d, path) == Real(0.0))) return;  // not finite
        if (!(end(d, path) - end(d, path) == Real(0.0))) return;
        r0[d] = (start(d, path) - lower[d]) / cell[d];
        r1[d] = (end(d, path) - lower[d]) / cell[d];
        const Real span = r1[d] > r0[d] ? r1[d] - r0[d] : r0[d] - r1[d];
        if (span > extent) extent = span;
    }
    const Real shift = degree % 2 == 0 ? Real(0.5) : Real(0.0);
    const int num_points = (degree - 1 + 2 * degree) / 2 + 1;
    patchwork_gauss_rule(num_points, point, weight);
    const int num_stretches = (int)(extent / Real(4.0)) + 1;
    for (int stretch = 0; stretch < num_stretches; ++stretch) {
        for (int d = 0; d < 3; ++d) {
            a0[d] = r0[d] + (r1[d] - r0[d]) * stretch / num_stretches;
            a1[d] = r0[d] + (r1[d] - r0[d]) * (stretch + 1) / num_stretches;
        }
        const int num_cuts = patchwork_path_cuts(a0, a1, 3, shift, num, periodic, cuts);
        for (int piece = 0; piece < num_cuts - 1; ++piece) {
            const Real t0 = cuts[piece], t1 = cuts[piece + 1];
            if (t1 <= t0) continue;
            for (int d = 0; d < 3; ++d) {
                Real begin = a0[d] + t0 * (a1[d] - a0[d]);
                Real finish = a0[d] + t1 * (a1[d] - a0[d]);
                if (periodic[d] != 1) {
                    if (begin < Real(0.0)) begin = Real(0.0);
                    if (begin > num[d] - 1) begin = num[d] - 1;
                    if (finish < Real(0.0)) finish = Real(0.0);
                    if (finish > num[d] - 1) finish = num[d] - 1;
                }
                p0[d] = begin;
                step[d] = finish - begin;
            }
            for (int g = 0; g < num_points; ++g) {
                const Real rel_x = p0[0] + point[g] * step[0];
                const Real rel_y = p0[1] + point[g] * step[1];
                const Real rel_z = p0[2] + point[g] * step[2];
                {
                const Real amount = q * weight[g] * step[0];
                if (amount != Real(0.0)) {
                    patchwork_along_stencil(rel_x, num_x, periodic_x, degree, edge_x, along_x, exists_x);
                    patchwork_spline_cell(rel_y, num_y, periodic_y, degree, node_y, across_y);
                    patchwork_spline_cell(rel_z, num_z, periodic_z, degree, node_z, across_z);
                    for (int a = 0; a < degree; ++a)
                        if (exists_x[a])
                            for (int b = 0; b < degree + 1; ++b)
                                for (int e = 0; e < degree + 1; ++e)
                                    cunumpy_atomic_add(&edges(edge_x[a], node_y[b], node_z[e], 0), (double)(amount * along_x[a] * across_y[b] * across_z[e]) );
                }
                }
                {
                const Real amount = q * weight[g] * step[1];
                if (amount != Real(0.0)) {
                    patchwork_spline_cell(rel_x, num_x, periodic_x, degree, node_x, across_x);
                    patchwork_along_stencil(rel_y, num_y, periodic_y, degree, edge_y, along_y, exists_y);
                    patchwork_spline_cell(rel_z, num_z, periodic_z, degree, node_z, across_z);
                    for (int a = 0; a < degree + 1; ++a)
                        for (int b = 0; b < degree; ++b)
                            if (exists_y[b])
                                for (int e = 0; e < degree + 1; ++e)
                                    cunumpy_atomic_add(&edges(node_x[a], edge_y[b], node_z[e], 1), (double)(amount * across_x[a] * along_y[b] * across_z[e]) );
                }
                }
                {
                const Real amount = q * weight[g] * step[2];
                if (amount != Real(0.0)) {
                    patchwork_spline_cell(rel_x, num_x, periodic_x, degree, node_x, across_x);
                    patchwork_spline_cell(rel_y, num_y, periodic_y, degree, node_y, across_y);
                    patchwork_along_stencil(rel_z, num_z, periodic_z, degree, edge_z, along_z, exists_z);
                    for (int a = 0; a < degree + 1; ++a)
                        for (int b = 0; b < degree + 1; ++b)
                            for (int e = 0; e < degree; ++e)
                                if (exists_z[e])
                                    cunumpy_atomic_add(&edges(node_x[a], node_y[b], edge_z[e], 2), (double)(amount * across_x[a] * across_y[b] * along_z[e]) );
                }
                }
            }
        }
    }
}
