// Interpolate a node field at points on a 2D patch hierarchy (cloud-in-cell).
//
// The C++ version of the ``gather_nodes`` kernel; the Pyccel and NumPy versions
// next to this file have the same arguments and results (see
// ``gather_nodes_pyccel.py``). The leaf lookup and weights are those of
// ``deposit_nodes_cpp.cpp``, read instead of accumulated.

#include <cmath>
#include <cstdint>

namespace {

using i64 = int64_t;

inline i64 across(double local, i64 cell, i64 cells, int64_t periodic,
                  double origin, double spacing) {
    const double near = std::floor(local + 0.5);
    const double tolerance =
        8.0 * 2.220446049250313e-16 * (cells + std::abs(origin) / spacing);
    if (!(std::abs(local - near) <= tolerance)) return -1;
    i64 other = (i64)near;
    if (cell >= other) other -= 1;
    if (other < 0)
        other = periodic == 1 ? cells - 1 : -1;
    else if (other > cells - 1)
        other = periodic == 1 ? 0 : -1;
    return other;
}

}  // namespace

extern "C" void gather_nodes(
    double* points, const int64_t* points_shape,
    double* origin, const int64_t* origin_shape,
    double* spacing, const int64_t* spacing_shape,
    int64_t* cells, const int64_t* cells_shape,
    int64_t* periodic, const int64_t* periodic_shape,
    int64_t* leaf_map, const int64_t* leaf_map_shape,
    int64_t* cell_corners, const int64_t* cell_corners_shape,
    int64_t* cell_lower, const int64_t* cell_lower_shape,
    int64_t* cell_span, const int64_t* cell_span_shape,
    double* grid, const int64_t* grid_shape,
    double* result, const int64_t* result_shape) {
    (void)origin_shape; (void)spacing_shape; (void)cells_shape; (void)periodic_shape;
    (void)leaf_map_shape; (void)cell_corners_shape; (void)cell_lower_shape;
    (void)cell_span_shape; (void)grid_shape; (void)result_shape;
    const i64 n = result_shape[0], stride = points_shape[1];
    const i64 num_x = cells[0], num_y = cells[1];
    const double nx = (double)num_x, ny = (double)num_y;
    const double inverse_x = 1.0 / spacing[0], inverse_y = 1.0 / spacing[1];
    const double origin_x = origin[0], origin_y = origin[1];
    const int periodic_x = periodic[0] == 1, periodic_y = periodic[1] == 1;
    const double* __restrict__ px = points;
    const double* __restrict__ py = points + stride;
    for (i64 p = 0; p < n; ++p) {
        result[p] = 0.0;
        const double position_x = (px[p] - origin_x) * inverse_x;
        const double position_y = (py[p] - origin_y) * inverse_y;
        if (!(position_x > -1.0e300 && position_x < 1.0e300)) continue;
        if (!(position_y > -1.0e300 && position_y < 1.0e300)) continue;
        double local_x = position_x, local_y = position_y;
        i64 cell_x, cell_y;
        if (periodic_x) {
            if (!(position_x >= 0.0 && position_x < nx))
                local_x = position_x - nx * std::floor(position_x / nx);
            cell_x = (i64)std::floor(local_x);
        } else {
            if (position_x < 0.0 || position_x > nx) continue;
            cell_x = (i64)position_x;
        }
        if (cell_x > num_x - 1) cell_x = num_x - 1;
        if (cell_x < 0) cell_x = 0;
        if (periodic_y) {
            if (!(position_y >= 0.0 && position_y < ny))
                local_y = position_y - ny * std::floor(position_y / ny);
            cell_y = (i64)std::floor(local_y);
        } else {
            if (position_y < 0.0 || position_y > ny) continue;
            cell_y = (i64)position_y;
        }
        if (cell_y > num_y - 1) cell_y = num_y - 1;
        if (cell_y < 0) cell_y = 0;
        i64 leaf = leaf_map[cell_x * num_y + cell_y];
        if (leaf < 0) {
            const i64 ax = across(local_x, cell_x, num_x, periodic_x, origin_x, spacing[0]);
            const i64 ay = across(local_y, cell_y, num_y, periodic_y, origin_y, spacing[1]);
            double plane_x = (double)ax;
            if (std::floor(local_x + 0.5) <= cell_x) plane_x = (double)ax + 1.0;
            double plane_y = (double)ay;
            if (std::floor(local_y + 0.5) <= cell_y) plane_y = (double)ay + 1.0;
            if (ax >= 0) {
                leaf = leaf_map[ax * num_y + cell_y];
                if (leaf >= 0) local_x = plane_x;
            }
            if (leaf < 0 && ay >= 0) {
                leaf = leaf_map[cell_x * num_y + ay];
                if (leaf >= 0) local_y = plane_y;
            }
            if (leaf < 0 && ax >= 0 && ay >= 0) {
                leaf = leaf_map[ax * num_y + ay];
                local_x = plane_x;
                local_y = plane_y;
            }
            if (leaf < 0) continue;
        }
        const double span = (double)cell_span[leaf];
        const double fx = (local_x - (double)cell_lower[2 * leaf]) / span;
        const double fy = (local_y - (double)cell_lower[2 * leaf + 1]) / span;
        const i64* corners = cell_corners + 4 * leaf;
        result[p] = (1.0 - fx) * (1.0 - fy) * grid[corners[0]]
                  + fx * (1.0 - fy) * grid[corners[1]]
                  + (1.0 - fx) * fy * grid[corners[2]]
                  + fx * fy * grid[corners[3]];
    }
}
