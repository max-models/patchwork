// Interpolate a node field at points on a 3D patch hierarchy (cloud-in-cell).
//
// The C++ version of ``gather_nodes_3d``; the Pyccel and NumPy versions next to
// this file have the same arguments and results.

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

extern "C" void gather_nodes_3d(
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
    const i64 nx = cells[0], ny = cells[1], nz = cells[2];
    const double fx_n = (double)nx, fy_n = (double)ny, fz_n = (double)nz;
    const double ix = 1.0 / spacing[0], iy = 1.0 / spacing[1], iz = 1.0 / spacing[2];
    const int px = periodic[0] == 1, py = periodic[1] == 1, pz = periodic[2] == 1;
    const double ox = origin[0], oy = origin[1], oz = origin[2];
    const i64 nyz = ny * nz;
    for (i64 p = 0; p < n; ++p) {
        result[p] = 0.0;
        const double posx = (points[p] - ox) * ix;
        const double posy = (points[stride + p] - oy) * iy;
        const double posz = (points[2 * stride + p] - oz) * iz;
        if (!(posx > -1.0e300 && posx < 1.0e300)) continue;
        if (!(posy > -1.0e300 && posy < 1.0e300)) continue;
        if (!(posz > -1.0e300 && posz < 1.0e300)) continue;
        double lx = posx, ly = posy, lz = posz;
        i64 cx, cy, cz;
        if (px) {
            if (!(posx >= 0.0 && posx < fx_n)) lx = posx - fx_n * std::floor(posx / fx_n);
            cx = (i64)std::floor(lx);
        } else {
            if (posx < 0.0 || posx > fx_n) continue;
            cx = (i64)posx;
        }
        if (cx > nx - 1) cx = nx - 1;
        if (cx < 0) cx = 0;
        if (py) {
            if (!(posy >= 0.0 && posy < fy_n)) ly = posy - fy_n * std::floor(posy / fy_n);
            cy = (i64)std::floor(ly);
        } else {
            if (posy < 0.0 || posy > fy_n) continue;
            cy = (i64)posy;
        }
        if (cy > ny - 1) cy = ny - 1;
        if (cy < 0) cy = 0;
        if (pz) {
            if (!(posz >= 0.0 && posz < fz_n)) lz = posz - fz_n * std::floor(posz / fz_n);
            cz = (i64)std::floor(lz);
        } else {
            if (posz < 0.0 || posz > fz_n) continue;
            cz = (i64)posz;
        }
        if (cz > nz - 1) cz = nz - 1;
        if (cz < 0) cz = 0;
        i64 leaf = leaf_map[(cx * ny + cy) * nz + cz];
        if (leaf < 0) {
            const i64 cells3[3] = {cx, cy, cz};
            const i64 across3[3] = {across(lx, cx, nx, px, ox, spacing[0]),
                                    across(ly, cy, ny, py, oy, spacing[1]),
                                    across(lz, cz, nz, pz, oz, spacing[2])};
            const int bits_list[7] = {1, 2, 4, 3, 5, 6, 7};
            for (int b = 0; b < 7 && leaf < 0; ++b) {
                const int bits = bits_list[b];
                i64 crossed[3];
                bool possible = true;
                for (int axis = 0; axis < 3; ++axis) {
                    crossed[axis] = cells3[axis];
                    if ((bits >> axis) & 1) {
                        crossed[axis] = across3[axis];
                        if (across3[axis] < 0) possible = false;
                    }
                }
                if (possible)
                    leaf = leaf_map[(crossed[0] * ny + crossed[1]) * nz + crossed[2]];
                if (leaf >= 0) {
                    double* local3[3] = {&lx, &ly, &lz};
                    for (int axis = 0; axis < 3; ++axis)
                        if ((bits >> axis) & 1) {
                            if (std::floor(*local3[axis] + 0.5) <= cells3[axis])
                                *local3[axis] = (double)across3[axis] + 1.0;
                            else
                                *local3[axis] = (double)across3[axis];
                        }
                }
            }
            if (leaf < 0) continue;
        }
        const double span = (double)cell_span[leaf];
        const double fx = (lx - (double)cell_lower[3 * leaf]) / span;
        const double fy = (ly - (double)cell_lower[3 * leaf + 1]) / span;
        const double fz = (lz - (double)cell_lower[3 * leaf + 2]) / span;
        const double gx = 1.0 - fx, gy = 1.0 - fy, gz = 1.0 - fz;
        const i64* c = cell_corners + 8 * leaf;
        result[p] = gx * gy * gz * grid[c[0]] + fx * gy * gz * grid[c[1]]
                  + gx * fy * gz * grid[c[2]] + fx * fy * gz * grid[c[3]]
                  + gx * gy * fz * grid[c[4]] + fx * gy * fz * grid[c[5]]
                  + gx * fy * fz * grid[c[6]] + fx * fy * fz * grid[c[7]];
    }
    (void)nyz;
}
