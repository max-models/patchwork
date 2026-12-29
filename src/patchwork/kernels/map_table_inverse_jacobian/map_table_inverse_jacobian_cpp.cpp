// The C++ version (CPU) of the map_table_inverse_jacobian kernel.

#include <cstdint>

#include "patchwork/maps/table.hpp"

extern "C" void map_table_inverse_jacobian(
    double* table, const int64_t* /*table_shape*/,
    double* positions, const int64_t* positions_shape,
    double* inverse, const int64_t* /*inverse_shape*/,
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
        double value[2], jac[4], inv[4];
        patchwork_table::eval<double>(
            table + 32 * (cell_x * ny + cell_y), s, t, inverse_hx, inverse_hy,
            value, jac);
        patchwork_table::inverse_jacobian<double>(jac, inv);
        for (int k = 0; k < 4; ++k) inverse[k * count + marker] = inv[k];
    }
}
