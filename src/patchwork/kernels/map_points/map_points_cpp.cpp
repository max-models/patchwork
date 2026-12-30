// The C++ version (CPU) of the map_points kernel: the physical points of a built-in map.

#include <cstdint>

#include "patchwork/maps/formulas.hpp"

extern "C" void map_points(
    double* positions, const int64_t* positions_shape,
    double* values, const int64_t* /*values_shape*/,
    double* parameters, const int64_t* /*parameters_shape*/,
    int64_t kind, int64_t shaped) {
    const int64_t count = positions_shape[1];
    const patchwork_formulas::Formula formula(int(kind), shaped != 0, parameters);
#pragma omp parallel for schedule(static) if (count >= 4096)
    for (int64_t marker = 0; marker < count; ++marker)
        formula.point(positions[marker], positions[count + marker],
                      &values[marker], &values[count + marker]);
}
