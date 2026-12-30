// The CUDA version (GPU) of the map_table_inverse kernel; one thread per marker.

#include <cunumpy/array_view.cuh>

#include "patchwork/maps/table.hpp"

extern "C" __global__ void map_table_inverse(
    Array1D<double> table,
    Array1D<double> guess,
    Array2D<double> positions,
    Array2D<double> logical,
    Array1D<int> failed,
    long long nx,
    long long ny,
    double lower_x,
    double lower_y,
    double inverse_hx,
    double inverse_hy,
    double lookup_lower_x,
    double lookup_lower_y,
    double lookup_inverse_x,
    double lookup_inverse_y,
    long long lookup_size,
    long long periodic_x,
    long long periodic_y,
    long long max_steps,
    long long into_box,
    double upper_x,
    double upper_y
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= positions.shape[1]) return;
    double out_x, out_y;
    const bool ok = patchwork_table::invert<double>(
        &table(0), nx, ny, lower_x, lower_y, inverse_hx, inverse_hy,
        &guess(0), lookup_size,
        lookup_lower_x, lookup_lower_y, lookup_inverse_x, lookup_inverse_y,
        max_steps, (int)periodic_x, (int)periodic_y,
        positions(0, marker), positions(1, marker), &out_x, &out_y);
    bool inverted = ok;
    if (into_box)
        inverted = patchwork_table::into_box(
            ok, lower_x, lower_y, upper_x, upper_y, &out_x, &out_y);
    logical(0, marker) = out_x;
    logical(1, marker) = out_y;
    failed(marker) = inverted ? 0 : 1;
}
