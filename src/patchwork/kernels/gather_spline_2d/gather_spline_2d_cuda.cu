// The CUDA version (GPU) of the gather_spline_2d kernel; gather_spline_2d_pyccel.py
// next to this file is the Pyccel version (CPU), with the same arguments.  Loaded by
// patchwork.kernels.catalog: one thread per marker.
//
// B-spline interpolation of degree 0 to 3 of field (nx, ny, components) at the
// markers into result (components, N); positions are (2, N).

#include "cunumpy/array_view.cuh"
#include "patchwork/kernels/spline_cell.cuh"

template <typename Real>
__global__ void gather_spline_2d(
    Array2D<Real> positions,
    Array3D<double> field,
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
    int node_x[PATCHWORK_SPLINE_MAX_NODES];
    Real weight_x[PATCHWORK_SPLINE_MAX_NODES];
    int node_y[PATCHWORK_SPLINE_MAX_NODES];
    Real weight_y[PATCHWORK_SPLINE_MAX_NODES];
    patchwork_spline_cell((positions(0, marker) - Real(lower_x)) / Real(cell_size_x),
                         num_x, periodic_x, degree, node_x, weight_x);
    patchwork_spline_cell((positions(1, marker) - Real(lower_y)) / Real(cell_size_y),
                         num_y, periodic_y, degree, node_y, weight_y);
    const int size = degree + 1;
    for (long long c = 0; c < field.shape[2]; ++c) {
        Real total = Real(0.0);
        for (int a = 0; a < size; ++a)
            for (int b = 0; b < size; ++b)
                total += weight_x[a] * weight_y[b] * Real(field(node_x[a], node_y[b], c));
        result(c, marker) = total;
    }
}
