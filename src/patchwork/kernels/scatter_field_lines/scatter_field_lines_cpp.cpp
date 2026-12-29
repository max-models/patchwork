// The C++ version (CPU) of the scatter_field_lines kernel.
//
// scatter_field_lines_numpy.py next to this file documents the arguments. The arithmetic is double,
// the markers float32 or float64.

#include "patchwork/kernels/field_line_cell.hpp"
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
        using Rule = Spline<DEGREE>;
        const i64 size = grid.planes * grid.surfaces * grid.angles;
        const auto chunk = [&](i64 first, i64 last, double* buffer) {
          for (i64 marker = first; marker < last; ++marker) {
            if (values[marker] == S(0)) continue;
            const FieldLinePoint point(grid, positions[marker], positions[markers + marker],
                                       positions[2 * markers + marker]);
            i64 node_s[Rule::size], node[Rule::size];
            double weight_s[Rule::size], weight[Rule::size];
            Rule::fill(point.rel_s, grid.surfaces, 0, node_s, weight_s);
            for (int side = 0; side < 2; ++side) {
                Rule::fill(point.rel_angle[side], grid.angles, 1, node, weight);
                const double value = point.share[side] * (double)values[marker];
                double* plane = buffer + point.plane[side] * grid.surfaces * grid.angles;
                for (int a = 0; a < Rule::size; ++a) {
                    double* row = plane + node_s[a] * grid.angles;
                    const double part = value * weight_s[a];
                    for (int b = 0; b < Rule::size; ++b) row[node[b]] += part * weight[b];
                }
            }
          }
        };
        // a private grid per thread, only where it is small next to the markers
        if (max_threads() * size > MAX_BUFFER_VALUES)
            chunk(0, markers, field);
        else
            scatter_private(markers, size, field, size, chunk);
    });
}
