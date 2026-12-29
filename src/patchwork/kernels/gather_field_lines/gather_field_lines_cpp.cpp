// The C++ version (CPU) of the gather_field_lines kernel.
//
// gather_field_lines_numpy.py next to this file documents the arguments. The arithmetic is double,
// the markers float32 or float64.

#include "patchwork/kernels/field_line_cell.hpp"
#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void gather_field_lines(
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
        using Rule = Spline<DEGREE>;
#pragma omp parallel for schedule(static) if (markers >= MIN_PARALLEL_GATHER)
        for (i64 marker = 0; marker < markers; ++marker) {
            const FieldLinePoint point(grid, positions[marker], positions[markers + marker],
                                       positions[2 * markers + marker]);
            i64 node_s[Rule::size], node[Rule::size];
            double weight_s[Rule::size], weight[Rule::size];
            Rule::fill(point.rel_s, grid.surfaces, 0, node_s, weight_s);
            double total = 0.0;
            for (int side = 0; side < 2; ++side) {
                Rule::fill(point.rel_angle[side], grid.angles, 1, node, weight);
                const double* plane = field + point.plane[side] * grid.surfaces * grid.angles;
                for (int a = 0; a < Rule::size; ++a) {
                    const double* row = plane + node_s[a] * grid.angles;
                    double line = 0.0;
                    for (int b = 0; b < Rule::size; ++b) line += weight[b] * row[node[b]];
                    total += point.share[side] * weight_s[a] * line;
                }
            }
            result[marker] = (S)total;
        }
    });
}
