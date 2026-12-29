// The gradient at one point on a field line, and the deposit of one charge there.
//
// The C++ kernels gather_line_gradient and scatter_field_lines run them once per marker, and
// packages with several points per marker (picnic's Larmor circles) in kernels of their own;
// .cuh for CUDA.

#ifndef PATCHWORK_KERNELS_FIELD_LINE_MARKERS_HPP
#define PATCHWORK_KERNELS_FIELD_LINE_MARKERS_HPP

#include "patchwork/kernels/field_line_cell.hpp"

namespace patchwork_grid {

// d/ds, d/dtheta and d/dphi of `field` (planes, surfaces, angles) at `point`.
template <int DEGREE>
inline void line_gradient(const FieldLineGrid& grid, const double* field,
                          const FieldLinePoint& point, double* gradient) {
    using Rule = Spline<DEGREE>;
    const double size_s = grid.cell_size[0], size_angle = grid.cell_size[1];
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
    gradient[0] = in_s;
    gradient[1] = in_angle;
    gradient[2] = (value[1] - value[0]) / grid.cell_size[2] - point.pitch * in_angle;
}

// Adds `charge` at `point` to the nodes of `field`.
template <int DEGREE>
inline void line_scatter(const FieldLineGrid& grid, const FieldLinePoint& point, double charge,
                         double* field) {
    using Rule = Spline<DEGREE>;
    i64 node_s[Rule::size], node[Rule::size];
    double weight_s[Rule::size], weight[Rule::size];
    Rule::fill(point.rel_s, grid.surfaces, 0, node_s, weight_s);
    for (int side = 0; side < 2; ++side) {
        Rule::fill(point.rel_angle[side], grid.angles, 1, node, weight);
        const double value = point.share[side] * charge;
        double* plane = field + point.plane[side] * grid.surfaces * grid.angles;
        for (int a = 0; a < Rule::size; ++a) {
            double* row = plane + node_s[a] * grid.angles;
            const double part = value * weight_s[a];
            for (int b = 0; b < Rule::size; ++b) row[node[b]] += part * weight[b];
        }
    }
}

}  // namespace patchwork_grid

#endif  // PATCHWORK_KERNELS_FIELD_LINE_MARKERS_HPP
