// The CUDA version (GPU) of the map_table_inverse_jacobian kernel.

#include <cunumpy/array_view.cuh>

#include "patchwork/maps/table.hpp"

extern "C" __global__ void map_table_inverse_jacobian(
    Array1D<double> table,
    Array2D<double> positions,
    Array2D<double> inverse,
    long long nx,
    long long ny,
    double lower_x,
    double lower_y,
    double inverse_hx,
    double inverse_hy,
    long long periodic_x,
    long long periodic_y
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= positions.shape[1]) return;
    long long cell_x, cell_y;
    double s, t;
    patchwork_table::cell_position<double>(
        positions(0, marker), lower_x, inverse_hx, nx, (int)periodic_x, &cell_x, &s);
    patchwork_table::cell_position<double>(
        positions(1, marker), lower_y, inverse_hy, ny, (int)periodic_y, &cell_y, &t);
    double value[2], jac[4], inv[4];
    patchwork_table::eval<double>(
        &table(0) + 32 * (cell_x * ny + cell_y), s, t, inverse_hx, inverse_hy, value, jac);
    patchwork_table::inverse_jacobian<double>(jac, inv);
    for (int k = 0; k < 4; ++k) inverse(k, marker) = inv[k];
}
