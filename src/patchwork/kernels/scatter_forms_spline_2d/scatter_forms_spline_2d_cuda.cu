// The CUDA version (GPU) of the scatter_forms_spline_2d kernel; scatter_forms_spline_2d_pyccel.py
// next to this file is the Pyccel version (CPU), with the same arguments.  Loaded by
// patchwork.kernels.catalog: one thread per marker.
//
// The scatter of a k-form of B-spline degree 1 to 3 (spline_forms.py): B_p along the
// axes a component is not staggered on, B_(p-1) shifted by half a cell along the others.

#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "patchwork/kernels/spline_cell.cuh"
#include "patchwork/kernels/spline_edges.cuh"

template <typename Real>
__global__ void scatter_forms_spline_2d(
    Array2D<Real> positions,
    Array2D<Real> values,
    Array3D<double> field,
    double lower_x,
    double lower_y,
    double cell_size_x,
    double cell_size_y,
    int num_x,
    int num_y,
    int periodic_x,
    int periodic_y,
    int degree,
    int form
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= positions.shape[1]) return;
    bool deposit = false;
    for (long long c = 0; c < values.shape[0]; ++c)
        if (values(c, marker) != Real(0.0)) deposit = true;
    if (!deposit) return;
    Real rel_x = (positions(0, marker) - Real(lower_x)) / Real(cell_size_x);
    if (periodic_x != 1) { if (rel_x < Real(0.0)) rel_x = Real(0.0); if (rel_x > num_x - 1) rel_x = num_x - 1; }
    int index_x[4]; Real weight_x[4]; int exists_x[4]; int size_x;
    Real rel_y = (positions(1, marker) - Real(lower_y)) / Real(cell_size_y);
    if (periodic_y != 1) { if (rel_y < Real(0.0)) rel_y = Real(0.0); if (rel_y > num_y - 1) rel_y = num_y - 1; }
    int index_y[4]; Real weight_y[4]; int exists_y[4]; int size_y;
    for (long long c = 0; c < values.shape[0]; ++c) {
        if (patchwork_staggered(form, 2, (int)c, 0)) {
            patchwork_along_stencil(rel_x, num_x, periodic_x, degree, index_x, weight_x, exists_x);
            size_x = degree;
        } else {
            patchwork_spline_cell(rel_x, num_x, periodic_x, degree, index_x, weight_x);
            for (int i = 0; i <= degree; ++i) exists_x[i] = 1;
            size_x = degree + 1;
        }
        if (patchwork_staggered(form, 2, (int)c, 1)) {
            patchwork_along_stencil(rel_y, num_y, periodic_y, degree, index_y, weight_y, exists_y);
            size_y = degree;
        } else {
            patchwork_spline_cell(rel_y, num_y, periodic_y, degree, index_y, weight_y);
            for (int i = 0; i <= degree; ++i) exists_y[i] = 1;
            size_y = degree + 1;
        }
        const Real value = values(c, marker);
        for (int a = 0; a < size_x; ++a)
            if (exists_x[a])
                for (int b = 0; b < size_y; ++b)
                    if (exists_y[b])
                        cunumpy_atomic_add(&field(index_x[a], index_y[b], c), (double)(weight_x[a] * weight_y[b] * value) );
    }
}
