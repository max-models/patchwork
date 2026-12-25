// The 2D cloud-in-cell deposit without the per-point patch output, for the
// single-rank fast path of AMRHierarchy.deposit.
#include <cmath>
#include <cstdint>
#include <cstdlib>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace {

using i64 = int64_t;

inline i64 across_plane(double local, i64 cell, i64 cells, int periodic,
                        double far) {
    const double near = std::floor(local + 0.5);
    if (!(std::fabs(local - near) <= 8.0 * 2.220446049250313e-16 * ((double)cells + far)))
        return -1;
    i64 other = (i64)near;
    if (cell >= other) other -= 1;
    if (other < 0) return periodic ? cells - 1 : -1;
    if (other > cells - 1) return periodic ? 0 : -1;
    return other;
}

inline double plane_of(double local, i64 cell, i64 across) {
    return std::floor(local + 0.5) <= (double)cell ? (double)across + 1.0 : (double)across;
}

void deposit(i64 first, i64 last, const double* __restrict px, const double* __restrict py,
             const double* __restrict charges, const double* __restrict origin,
             const double* __restrict spacing, const i64* __restrict cells,
             const i64* __restrict periodic, const i64* __restrict leaf_map,
             const i64* __restrict cell_corners, const i64* __restrict cell_lower,
             const double* __restrict cell_inv_span, double* __restrict grid) {
    const i64 num_x = cells[0], num_y = cells[1];
    const double nx = (double)num_x, ny = (double)num_y;
    const double inverse_x = 1.0 / spacing[0], inverse_y = 1.0 / spacing[1];
    const double origin_x = origin[0], origin_y = origin[1];
    const double far_x = std::fabs(origin_x) / spacing[0];
    const double far_y = std::fabs(origin_y) / spacing[1];
    const int periodic_x = periodic[0] == 1, periodic_y = periodic[1] == 1;
    for (i64 p = first; p < last; ++p) {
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
        if (periodic_y) {
            if (!(position_y >= 0.0 && position_y < ny))
                local_y = position_y - ny * std::floor(position_y / ny);
            cell_y = (i64)std::floor(local_y);
        } else {
            if (position_y < 0.0 || position_y > ny) continue;
            cell_y = (i64)position_y;
        }
        if (cell_y > num_y - 1) cell_y = num_y - 1;
        i64 leaf = leaf_map[cell_x * num_y + cell_y];
        if (leaf < 0) {
            const i64 across_x = across_plane(local_x, cell_x, num_x, periodic_x, far_x);
            const i64 across_y = across_plane(local_y, cell_y, num_y, periodic_y, far_y);
            int cross_x = 0, cross_y = 0;
            if (across_x >= 0) {
                leaf = leaf_map[across_x * num_y + cell_y];
                cross_x = leaf >= 0;
            }
            if (leaf < 0 && across_y >= 0) {
                leaf = leaf_map[cell_x * num_y + across_y];
                cross_y = leaf >= 0;
            }
            if (leaf < 0 && across_x >= 0 && across_y >= 0) {
                leaf = leaf_map[across_x * num_y + across_y];
                cross_x = cross_y = 1;
            }
            if (leaf < 0) continue;
            if (cross_x) local_x = plane_of(local_x, cell_x, across_x);
            if (cross_y) local_y = plane_of(local_y, cell_y, across_y);
        }
        const double inv_span = cell_inv_span[leaf];
        const double fraction_x = (local_x - (double)cell_lower[2 * leaf]) * inv_span;
        const double fraction_y = (local_y - (double)cell_lower[2 * leaf + 1]) * inv_span;
        const double value = charges[p];
        const double lower_y = (1.0 - fraction_y) * value;
        const double upper_y = fraction_y * value;
        const i64* corners = cell_corners + 4 * leaf;
        grid[corners[0]] += (1.0 - fraction_x) * lower_y;
        grid[corners[1]] += fraction_x * lower_y;
        grid[corners[2]] += (1.0 - fraction_x) * upper_y;
        grid[corners[3]] += fraction_x * upper_y;
    }
}

}  // namespace

extern "C" void deposit_nodes_fast(
    double* points, const int64_t* points_shape,
    double* charges, const int64_t* charges_shape,
    double* origin, const int64_t* origin_shape,
    double* spacing, const int64_t* spacing_shape,
    int64_t* cells, const int64_t* cells_shape,
    int64_t* periodic, const int64_t* periodic_shape,
    int64_t* leaf_map, const int64_t* leaf_map_shape,
    int64_t* cell_corners, const int64_t* cell_corners_shape,
    int64_t* cell_lower, const int64_t* cell_lower_shape,
    double* cell_span, const int64_t* cell_span_shape,
    double* charge, const int64_t* charge_shape) {
    (void)origin_shape; (void)spacing_shape; (void)cells_shape; (void)periodic_shape;
    (void)leaf_map_shape; (void)cell_corners_shape; (void)cell_lower_shape;
    (void)cell_span_shape;
    const i64 n = charges_shape[0], stride = points_shape[1];
    deposit(0, n, points, points + stride, charges, origin, spacing, cells,
            periodic, leaf_map, cell_corners, cell_lower, cell_span, charge);
}
