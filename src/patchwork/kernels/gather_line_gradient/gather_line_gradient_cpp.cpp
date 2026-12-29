// The C++ version (CPU) of the gather_line_gradient kernel.
//
// gather_line_gradient_numpy.py next to this file documents the arguments. The arithmetic is double,
// the markers float32 or float64.

#include "patchwork/kernels/field_line_cell.hpp"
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
        using Rule = Spline<DEGREE>;
#pragma omp parallel for schedule(static) if (markers >= MIN_PARALLEL_GATHER)
        for (i64 marker = 0; marker < markers; ++marker) {
            const FieldLinePoint point(grid, positions[marker], positions[markers + marker],
                                       positions[2 * markers + marker]);
            i64 node_s[Rule::size], node[Rule::size];
            double weight_s[Rule::size], weight[Rule::size];
            Rule::fill(point.rel_s, grid.surfaces, 0, node_s, weight_s);
            i64 edge_s[Rule::size], edge[Rule::size];
            double slope_s[Rule::size], slope[Rule::size];
            const int count_s =
                along_cell<DEGREE>(point.rel_s, grid.surfaces, 0, edge_s, slope_s);
            double in_s = 0.0, in_angle = 0.0, value[2];
            for (int side = 0; side < 2; ++side) {
                Rule::fill(point.rel_angle[side], grid.angles, 1, node, weight);
                const int count =
                    along_cell<DEGREE>(point.rel_angle[side], grid.angles, 1, edge, slope);
                const double* plane = field + point.plane[side] * grid.surfaces * grid.angles;
                double total = 0.0, along_s = 0.0, along_angle = 0.0;
                for (int a = 0; a < Rule::size; ++a) {
                    const double* row = plane + node_s[a] * grid.angles;
                    double line = 0.0, rise = 0.0;
                    for (int b = 0; b < Rule::size; ++b) line += weight[b] * row[node[b]];
                    for (int b = 0; b < count; ++b) {
                        const i64 after = edge[b] + 1 == grid.angles ? 0 : edge[b] + 1;
                        rise += slope[b] * (row[after] - row[edge[b]]);
                    }
                    total += weight_s[a] * line;
                    along_angle += weight_s[a] * rise;
                }
                for (int a = 0; a < count_s; ++a) {
                    const double* row = plane + edge_s[a] * grid.angles;
                    const double* next = row + grid.angles;
                    double rise = 0.0;
                    for (int b = 0; b < Rule::size; ++b)
                        rise += weight[b] * (next[node[b]] - row[node[b]]);
                    along_s += slope_s[a] * rise;
                }
                along_angle /= size_angle;
                value[side] = total;
                in_angle += point.share[side] * along_angle;
                in_s += point.share[side]
                      * (along_s / size_s - point.shear * point.distance[side] * along_angle);
            }
            result[marker] = (S)in_s;
            result[markers + marker] = (S)in_angle;
            result[2 * markers + marker] =
                (S)((value[1] - value[0]) / size_plane - point.pitch * in_angle);
        }
    });
}
