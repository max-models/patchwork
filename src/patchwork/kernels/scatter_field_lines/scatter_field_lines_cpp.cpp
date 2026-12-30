// The C++ version (CPU) of the scatter_field_lines kernel.
//
// scatter_field_lines_numpy.py next to this file documents the arguments. The arithmetic is double,
// the markers float32 or float64.

#include "patchwork/kernels/field_line_markers.hpp"
#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void scatter_field_lines(
    S* positions, const int64_t* positions_shape,
    S* values, const int64_t* /*values_shape*/,
    double* field, const int64_t* field_shape,
    double* twist, const int64_t* /*twist_shape*/,
    double lower, double size_s, double size_angle, double size_plane, int64_t degree) {
    using namespace patchwork_grid;
    const FieldLineGrid grid(field_shape, twist, lower, size_s, size_angle, size_plane);
    const i64 markers = positions_shape[1];
    with_degree(degree, [&](auto chosen) {
        constexpr int DEGREE = decltype(chosen)::value;
        const i64 size = grid.planes * grid.surfaces * grid.angles;
        const auto chunk = [&](i64 first, i64 last, double* buffer) {
          for (i64 marker = first; marker < last; ++marker) {
            if (values[marker] == S(0)) continue;
            const FieldLinePoint point(grid, positions[marker], positions[markers + marker],
                                       positions[2 * markers + marker]);
            line_scatter<DEGREE>(grid, point, (double)values[marker], buffer);
          }
        };
        // a private grid per thread where the markers' stencil work pays for it
        const i64 stencil = 2 * (DEGREE + 1) * (DEGREE + 1);
        const double work = (double)markers * (double)(stencil + 64);
        if (max_threads() * size > MAX_BUFFER_VALUES)
            chunk(0, markers, field);
        else
            scatter_private(markers, size, field, size, chunk, work);
    });
}
