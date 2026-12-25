// The CUDA version (GPU) of the gather_spline_3d kernel; gather_spline_3d_pyccel.py
// next to this file is the Pyccel version (CPU), with the same arguments.  Loaded by
// patchwork.kernels.catalog: one thread per marker.
//
// B-spline interpolation of degree 0 to 3 of field (nx, ny, nz, components) at the
// markers into result (components, N); positions are (3, N).

#include "cunumpy/array_view.cuh"
#include "patchwork/kernels/spline_cell.cuh"

template <typename Real>
__global__ void gather_spline_3d(
    Array2D<Real> positions,
    Array4D<double> field,
    Array2D<Real> result,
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
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= positions.shape[1]) return;
    int node_x[PATCHWORK_SPLINE_MAX_NODES];
    Real weight_x[PATCHWORK_SPLINE_MAX_NODES];
    int node_y[PATCHWORK_SPLINE_MAX_NODES];
    Real weight_y[PATCHWORK_SPLINE_MAX_NODES];
    int node_z[PATCHWORK_SPLINE_MAX_NODES];
    Real weight_z[PATCHWORK_SPLINE_MAX_NODES];
    patchwork_spline_cell((positions(0, marker) - Real(lower_x)) / Real(cell_size_x),
                         num_x, periodic_x, degree, node_x, weight_x);
    patchwork_spline_cell((positions(1, marker) - Real(lower_y)) / Real(cell_size_y),
                         num_y, periodic_y, degree, node_y, weight_y);
    patchwork_spline_cell((positions(2, marker) - Real(lower_z)) / Real(cell_size_z),
                         num_z, periodic_z, degree, node_z, weight_z);
    const int size = degree + 1;
    for (long long c = 0; c < field.shape[3]; ++c) {
        Real total = Real(0.0);
        for (int a = 0; a < size; ++a)
            for (int b = 0; b < size; ++b)
                for (int e = 0; e < size; ++e)
                    total += weight_x[a] * weight_y[b] * weight_z[e] * Real(field(node_x[a], node_y[b], node_z[e], c));
        result(c, marker) = total;
    }
}
