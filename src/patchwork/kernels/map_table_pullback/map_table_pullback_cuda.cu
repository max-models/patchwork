// The CUDA version (GPU) of the map_table_pullback kernel; one thread per marker.

#include <cunumpy/array_view.cuh>

#include "patchwork/maps/table.hpp"

extern "C" __global__ void map_table_pullback(
    Array1D<double> table,
    Array2D<double> positions,
    Array2D<double> vectors,
    Array2D<double> result,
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
    double jac[4], out_x, out_y;
    patchwork_table::eval_jacobian<double>(
        &table(0) + 32 * (cell_x * ny + cell_y), s, t, inverse_hx, inverse_hy, jac);
    patchwork_table::pull<double>(
        jac, vectors(0, marker), vectors(1, marker), &out_x, &out_y);
    result(0, marker) = out_x;
    result(1, marker) = out_y;
}
