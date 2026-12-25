// The CUDA version (GPU) of the gather_linear_1d kernel; gather_linear_1d_pyccel.py next to this
// file is the Pyccel version (CPU), with the same arguments.  Loaded by
// patchwork.kernels.catalog: one thread per marker.
//
// Linear interpolation of field (nx, components) at the markers into result
// (components, N); positions are (1, N).
//
// A template over the markers' element type Real (positions and result), deduced from
// the arguments; the field is double in both.  The double instance is the original
// arithmetic.  The float one reads the field's nodes as float and computes the cell,
// the weights and the sum in float (GPUs without full float64 throughput run it many
// times faster).

#include "cunumpy/array_view.cuh"
#include "patchwork/kernels/linear_cell.cuh"

template <typename Real>
__global__ void gather_linear_1d(
    Array2D<Real> positions,
    Array2D<double> field,
    Array2D<Real> result,
    double lower_x,
    double cell_size_x,
    int num_x,
    int periodic_x
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= positions.shape[1]) return;
    int i_left, i_right;
    Real fx;
    patchwork_linear_cell((positions(0, marker) - Real(lower_x)) / Real(cell_size_x), num_x,
                       periodic_x, &i_left, &i_right, &fx);
    for (long long c = 0; c < field.shape[1]; ++c) {
        result(c, marker) = (Real(1) - fx) * Real(field(i_left, c)) + fx * Real(field(i_right, c));
    }
}
