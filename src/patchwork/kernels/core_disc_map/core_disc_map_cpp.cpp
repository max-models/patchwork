// The C++ version (CPU) of the core_disc_map kernel: point and Jacobian of the core disc.

#include <cstdint>

#include "patchwork/maps/core_disc.hpp"

extern "C" void core_disc_map(
    double* positions, const int64_t* positions_shape,
    double* values, const int64_t* /*values_shape*/,
    double* jacobian, const int64_t* /*jacobian_shape*/,
    double core, double half_side, double radius) {
    const int64_t count = positions_shape[1];
    const patchwork_core_disc::Geometry geometry(core, half_side, radius);
#pragma omp parallel for schedule(static) if (count >= 4096)
    for (int64_t marker = 0; marker < count; ++marker) {
        double value[2], jac[4];
        patchwork_core_disc::evaluate(
            geometry, positions[marker], positions[count + marker],
            &value[0], &value[1], jac);
        values[marker] = value[0];
        values[count + marker] = value[1];
        for (int k = 0; k < 4; ++k) jacobian[k * count + marker] = jac[k];
    }
}
