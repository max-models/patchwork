// The CUDA version (GPU) of the map_table_correct kernel; one thread per point.

#include <cunumpy/array_view.cuh>

#include "patchwork/maps/table.hpp"

extern "C" __global__ void map_table_correct(
    Array1D<double> table,
    Array2D<double> positions,
    Array2D<double> mapped,
    Array2D<double> logical,
    Array1D<int> again,
    Array1D<double> kinks,
    long long nx, long long ny, double lower_x, double lower_y, double upper_x,
    double upper_y, double inverse_hx, double inverse_hy, long long periodic_x,
    long long periodic_y, long long faces_x, long long faces_y, long long kinks_x,
    long long kinks_y, long long singular_corners, double largest_step, double face_margin,
    double kink_margin, double corner_margin
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= positions.shape[1] || again(marker)) return;
    const patchwork_table::Checks checks{
        {lower_x, lower_y}, {upper_x, upper_y}, {double(faces_x), double(faces_y)},
        {periodic_x != 0, periodic_y != 0}, {&kinks(0), &kinks(0) + kinks_x},
        {kinks_x, kinks_y}, singular_corners != 0,
        largest_step, face_margin, kink_margin, corner_margin};
    double point[2] = {logical(0, marker), logical(1, marker)};
    again(marker) = patchwork_table::correct(
        &table(0), nx, ny, inverse_hx, inverse_hy, checks,
        mapped(0, marker) - positions(0, marker),
        mapped(1, marker) - positions(1, marker), point) ? 0 : 1;
    logical(0, marker) = point[0];
    logical(1, marker) = point[1];
}
