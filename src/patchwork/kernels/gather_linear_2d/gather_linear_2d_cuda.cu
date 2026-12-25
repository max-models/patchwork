// The CUDA version (GPU) of the gather_linear_2d kernel; gather_linear_2d_pyccel.py next to this
// file is the Pyccel version (CPU), with the same arguments.  Loaded by
// patchwork.kernels.catalog: one thread per marker.
//
// Bilinear interpolation of field (nx, ny, components) at the markers into
// result (components, N); positions are (2, N).
//
// A template over the markers' element type Real (positions and result), deduced from
// the arguments; the field is double in both.  The double instance is the original
// arithmetic.  The float one reads the field's nodes as float and computes the cell,
// the weights and the sum in float (GPUs without full float64 throughput run it many
// times faster).

#include "cunumpy/array_view.cuh"
#include "patchwork/kernels/linear_cell.cuh"

template <typename Real>
__global__ void gather_linear_2d(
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
    int periodic_y
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= positions.shape[1]) return;
    int i_left, i_right, j_left, j_right;
    Real fx, fy;
    patchwork_linear_cell((positions(0, marker) - Real(lower_x)) / Real(cell_size_x), num_x,
                       periodic_x, &i_left, &i_right, &fx);
    patchwork_linear_cell((positions(1, marker) - Real(lower_y)) / Real(cell_size_y), num_y,
                       periodic_y, &j_left, &j_right, &fy);
    const Real w_ll = (Real(1) - fx) * (Real(1) - fy);
    const Real w_lr = fx * (Real(1) - fy);
    const Real w_ul = (Real(1) - fx) * fy;
    const Real w_ur = fx * fy;
    for (long long c = 0; c < field.shape[2]; ++c) {
        result(c, marker) = w_ll * Real(field(i_left, j_left, c))
                          + w_lr * Real(field(i_right, j_left, c))
                          + w_ul * Real(field(i_left, j_right, c))
                          + w_ur * Real(field(i_right, j_right, c));
    }
}
