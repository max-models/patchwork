// The C++ version (CPU) of the map_table_inverse kernel.

#include <cstdint>

#include "patchwork/maps/table.hpp"

extern "C" void map_table_inverse(
    double* table, const int64_t* /*table_shape*/,
    double* guess, const int64_t* /*guess_shape*/,
    double* positions, const int64_t* positions_shape,
    double* logical, const int64_t* /*logical_shape*/,
    int32_t* failed, const int64_t* /*failed_shape*/,
    int64_t nx, int64_t ny,
    double lower_x, double lower_y, double inverse_hx, double inverse_hy,
    double lookup_lower_x, double lookup_lower_y,
    double lookup_inverse_x, double lookup_inverse_y,
    int64_t lookup_size, int64_t periodic_x, int64_t periodic_y,
    int64_t max_steps, int64_t into_box, double upper_x, double upper_y) {
    const int64_t count = positions_shape[1];
#pragma omp parallel for schedule(static) if (count >= 4096)
    for (int64_t marker = 0; marker < count; ++marker) {
        double out_x, out_y;
        const bool ok = patchwork_table::invert<double>(
            table, nx, ny, lower_x, lower_y, inverse_hx, inverse_hy,
            guess, lookup_size,
            lookup_lower_x, lookup_lower_y, lookup_inverse_x, lookup_inverse_y,
            max_steps, int(periodic_x), int(periodic_y),
            positions[marker], positions[count + marker], &out_x, &out_y);
        bool inverted = ok;
        if (into_box)
            inverted = patchwork_table::into_box(
                ok, lower_x, lower_y, upper_x, upper_y, &out_x, &out_y);
        logical[marker] = out_x;
        logical[count + marker] = out_y;
        failed[marker] = inverted ? 0 : 1;
    }
}
