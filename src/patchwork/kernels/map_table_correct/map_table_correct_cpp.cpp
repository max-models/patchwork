// The C++ version (CPU) of the map_table_correct kernel.

#include <cstdint>

#include "patchwork/maps/table.hpp"

extern "C" void map_table_correct(
    double* table, const int64_t* /*table_shape*/,
    double* positions, const int64_t* positions_shape,
    double* mapped, const int64_t* /*mapped_shape*/,
    double* logical, const int64_t* /*logical_shape*/,
    int32_t* again, const int64_t* /*again_shape*/,
    double* kinks, const int64_t* /*kinks_shape*/,
    int64_t nx, int64_t ny, double lower_x, double lower_y, double upper_x, double upper_y,
    double inverse_hx, double inverse_hy, int64_t periodic_x, int64_t periodic_y,
    int64_t faces_x, int64_t faces_y, int64_t kinks_x, int64_t kinks_y,
    int64_t singular_corners, double largest_step, double face_margin, double kink_margin,
    double corner_margin) {
    const int64_t count = positions_shape[1];
    const patchwork_table::Checks checks{
        {lower_x, lower_y}, {upper_x, upper_y}, {double(faces_x), double(faces_y)},
        {periodic_x != 0, periodic_y != 0}, {kinks, kinks + kinks_x},
        {kinks_x, kinks_y}, singular_corners != 0,
        largest_step, face_margin, kink_margin, corner_margin};
#pragma omp parallel for schedule(static) if (count >= 4096)
    for (int64_t marker = 0; marker < count; ++marker) {
        if (again[marker]) continue;
        double point[2] = {logical[marker], logical[count + marker]};
        again[marker] = patchwork_table::correct(
            table, nx, ny, inverse_hx, inverse_hy, checks,
            mapped[marker] - positions[marker],
            mapped[count + marker] - positions[count + marker], point) ? 0 : 1;
        logical[marker] = point[0];
        logical[count + marker] = point[1];
    }
}
