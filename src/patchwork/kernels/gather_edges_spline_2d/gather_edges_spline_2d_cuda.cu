// The CUDA version (GPU) of the gather_edges_spline_2d kernel; gather_edges_spline_2d_pyccel.py
// next to this file is the Pyccel version (CPU), with the same arguments.  Loaded by
// patchwork.kernels.catalog: one thread per marker.
//
// The field of an edge field (*num, 2) at positions (2, N) into result (2, N),
// with the spline edge functions of degree 1 to 3.

#include "cunumpy/array_view.cuh"
#include "patchwork/kernels/spline_cell.cuh"
#include "patchwork/kernels/spline_edges.cuh"

template <typename Real>
__global__ void gather_edges_spline_2d(
    Array2D<Real> positions,
    Array3D<double> edges,
    Array2D<Real> result,
    double lower_x,
    double lower_y,
    double cell_size_x,
    double cell_size_y,
    int num_x,
    int num_y,
    int periodic_x,
    int periodic_y,
    int degree
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= positions.shape[1]) return;
    int edge_x[4]; Real along_x[4]; int exists_x[4];
    int node_x[4]; Real across_x[4];
    int edge_y[4]; Real along_y[4]; int exists_y[4];
    int node_y[4]; Real across_y[4];
    Real rel_x = (positions(0, marker) - Real(lower_x)) / Real(cell_size_x);
    if (periodic_x != 1) { if (rel_x < Real(0.0)) rel_x = Real(0.0); if (rel_x > num_x - 1) rel_x = num_x - 1; }
    Real rel_y = (positions(1, marker) - Real(lower_y)) / Real(cell_size_y);
    if (periodic_y != 1) { if (rel_y < Real(0.0)) rel_y = Real(0.0); if (rel_y > num_y - 1) rel_y = num_y - 1; }
    patchwork_along_stencil(rel_x, num_x, periodic_x, degree, edge_x, along_x, exists_x);
    patchwork_spline_cell(rel_y, num_y, periodic_y, degree, node_y, across_y);
    {
    Real total = Real(0.0);
    for (int a = 0; a < degree; ++a)
        if (exists_x[a])
            for (int b = 0; b < degree + 1; ++b)
                total += along_x[a] * across_y[b] * Real(edges(edge_x[a], node_y[b], 0));
    result(0, marker) = total / Real(cell_size_x);
    }
    patchwork_spline_cell(rel_x, num_x, periodic_x, degree, node_x, across_x);
    patchwork_along_stencil(rel_y, num_y, periodic_y, degree, edge_y, along_y, exists_y);
    {
    Real total = Real(0.0);
    for (int a = 0; a < degree + 1; ++a)
        for (int b = 0; b < degree; ++b)
            if (exists_y[b])
                total += across_x[a] * along_y[b] * Real(edges(node_x[a], edge_y[b], 1));
    result(1, marker) = total / Real(cell_size_y);
    }
}
