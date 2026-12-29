// The C++ version (CPU) of the gather_line_gradient kernel.
//
// gather_line_gradient_numpy.py next to this file documents the arguments. The arithmetic is double,
// the markers float32 or float64.

#include "patchwork/kernels/field_line_markers.hpp"
#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void gather_line_gradient(
    S* positions, const int64_t* positions_shape,
    double* field, const int64_t* field_shape,
    S* result, const int64_t* /*result_shape*/,
    double* twist, const int64_t* /*twist_shape*/,
    double lower, double size_s, double size_angle, double size_plane, int64_t degree) {
    using namespace patchwork_grid;
    const FieldLineGrid grid(field_shape, twist, lower, size_s, size_angle, size_plane);
    const i64 markers = positions_shape[1];
    with_degree(degree, [&](auto chosen) {
        constexpr int DEGREE = decltype(chosen)::value;
#pragma omp parallel for schedule(static) if (markers >= MIN_PARALLEL_GATHER)
        for (i64 marker = 0; marker < markers; ++marker) {
            const FieldLinePoint point(grid, positions[marker], positions[markers + marker],
                                       positions[2 * markers + marker]);
            double slope[3];
            line_gradient<DEGREE>(grid, field, point, slope);
            for (int c = 0; c < 3; ++c) result[c * markers + marker] = (S)slope[c];
        }
    });
}
