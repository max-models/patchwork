// The CUDA version (GPU) of the scatter_spline_3d kernel; scatter_spline_3d_pyccel.py
// next to this file is the Pyccel version (CPU), with the same arguments.  Loaded by
// patchwork.kernels.catalog: one thread per marker.
//
// B-spline deposit of degree 0 to 3 of values (components, N) at positions (3, N)
// onto field (nx, ny, nz, components), with atomic adds.

#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "patchwork/kernels/spline_cell.cuh"

template <typename Real>
__global__ void scatter_spline_3d(
    Array2D<Real> positions,
    Array2D<Real> values,
    Array4D<double> field,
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
    // Dead markers have zero weight. Do not read their positions, which may be
    // outside the domain (or non-finite), or issue zero atomics.
    bool deposit = false;
    for (long long c = 0; c < values.shape[0]; ++c) {
        if (values(c, marker) != Real(0.0)) deposit = true;
    }
    if (!deposit) return;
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
    for (long long c = 0; c < values.shape[0]; ++c) {
        const Real value = values(c, marker);
        for (int a = 0; a < size; ++a)
            for (int b = 0; b < size; ++b)
                for (int e = 0; e < size; ++e)
                    cunumpy_atomic_add(&field(node_x[a], node_y[b], node_z[e], c), (double)(weight_x[a] * weight_y[b] * weight_z[e] * value) );
    }
}
