// The C++ version (CPU) of the torus_points kernel.

#include <cstdint>

#include "patchwork/maps/torus.hpp"

extern "C" void torus_points(
    double* points, const int64_t* points_shape,
    double* values, const int64_t* /*values_shape*/,
    int64_t to_plane) {
    const int64_t n = points_shape[1];
#pragma omp parallel for schedule(static) if (n >= 4096)
    for (int64_t i = 0; i < n; ++i) {
        if (to_plane) {
            patchwork_torus::unbend(points[i], points[n + i], &values[i], &values[2 * n + i]);
            values[n + i] = points[2 * n + i];
        } else {
            patchwork_torus::bend(points[i], points[2 * n + i], &values[i], &values[n + i]);
            values[2 * n + i] = points[n + i];
        }
    }
}
