// The C++ version (CPU) of the map_table_geometry kernel.

#include <cstdint>

#include "patchwork/maps/table.hpp"

extern "C" void map_table_geometry(
    double* table, const int64_t* /*table_shape*/,
    double* positions, const int64_t* positions_shape,
    double* geometry, const int64_t* /*geometry_shape*/,
    int64_t nx, int64_t ny,
    double lower_x, double lower_y, double inverse_hx, double inverse_hy,
    int64_t periodic_x, int64_t periodic_y) {
    const int64_t count = positions_shape[1];
#pragma omp parallel for schedule(static) if (count >= 4096)
    for (int64_t marker = 0; marker < count; ++marker) {
        long long cell_x, cell_y;
        double s, t;
        patchwork_table::cell_position<double>(
            positions[marker], lower_x, inverse_hx, nx, int(periodic_x), &cell_x, &s);
        patchwork_table::cell_position<double>(
            positions[count + marker], lower_y, inverse_hy, ny, int(periodic_y),
            &cell_y, &t);
        double out[11];
        patchwork_table::geometry<double>(
            table + 32 * (cell_x * ny + cell_y), s, t, inverse_hx, inverse_hy, out);
        for (int k = 0; k < 11; ++k) geometry[k * count + marker] = out[k];
    }
}
