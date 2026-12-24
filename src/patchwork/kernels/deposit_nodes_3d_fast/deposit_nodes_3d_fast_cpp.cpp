// The 3D cloud-in-cell deposit without the per-point patch output, for the
// single-rank fast path of AMRHierarchy.deposit.
#include <cmath>
#include <cstdint>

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

void deposit3d(i64 first, i64 last, const double* __restrict px,
               const double* __restrict py, const double* __restrict pz,
               const double* __restrict charges, const double* __restrict origin,
               const double* __restrict spacing, const i64* __restrict cells,
               const i64* __restrict periodic, const i64* __restrict leaf_map,
               const i64* __restrict cell_corners, const i64* __restrict cell_lower,
               const double* __restrict cell_inv_span, double* __restrict grid) {
    const i64 nx = cells[0], ny = cells[1], nz = cells[2];
    const double fxn = (double)nx, fyn = (double)ny, fzn = (double)nz;
    const double ix = 1.0 / spacing[0], iy = 1.0 / spacing[1], iz = 1.0 / spacing[2];
    const double ox = origin[0], oy = origin[1], oz = origin[2];
    const double farx = std::fabs(ox) / spacing[0];
    const double fary = std::fabs(oy) / spacing[1];
    const double farz = std::fabs(oz) / spacing[2];
    const int px_ = periodic[0] == 1, py_ = periodic[1] == 1, pz_ = periodic[2] == 1;
    const i64 nyz = ny * nz;
    for (i64 p = first; p < last; ++p) {
        const double posx = (px[p] - ox) * ix;
        const double posy = (py[p] - oy) * iy;
        const double posz = (pz[p] - oz) * iz;
        if (!(posx > -1.0e300 && posx < 1.0e300)) continue;
        if (!(posy > -1.0e300 && posy < 1.0e300)) continue;
        if (!(posz > -1.0e300 && posz < 1.0e300)) continue;
        double lx = posx, ly = posy, lz = posz;
        i64 cx, cy, cz;
        if (px_) {
            if (!(posx >= 0.0 && posx < fxn)) lx = posx - fxn * std::floor(posx / fxn);
            cx = (i64)std::floor(lx);
        } else {
            if (posx < 0.0 || posx > fxn) continue;
            cx = (i64)posx;
        }
        if (cx > nx - 1) cx = nx - 1;
        if (py_) {
            if (!(posy >= 0.0 && posy < fyn)) ly = posy - fyn * std::floor(posy / fyn);
            cy = (i64)std::floor(ly);
        } else {
            if (posy < 0.0 || posy > fyn) continue;
            cy = (i64)posy;
        }
        if (cy > ny - 1) cy = ny - 1;
        if (pz_) {
            if (!(posz >= 0.0 && posz < fzn)) lz = posz - fzn * std::floor(posz / fzn);
            cz = (i64)std::floor(lz);
        } else {
            if (posz < 0.0 || posz > fzn) continue;
            cz = (i64)posz;
        }
        if (cz > nz - 1) cz = nz - 1;
        i64 leaf = leaf_map[(cx * ny + cy) * nz + cz];
        if (leaf < 0) {
            const i64 cells3[3] = {cx, cy, cz};
            const i64 across3[3] = {
                across_plane(lx, cx, nx, px_, farx),
                across_plane(ly, cy, ny, py_, fary),
                across_plane(lz, cz, nz, pz_, farz)};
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
        const double inv_span = cell_inv_span[leaf];
        const double fx = (lx - (double)cell_lower[3 * leaf]) * inv_span;
        const double fy = (ly - (double)cell_lower[3 * leaf + 1]) * inv_span;
        const double fz = (lz - (double)cell_lower[3 * leaf + 2]) * inv_span;
        const double gx = 1.0 - fx, gy = 1.0 - fy, gz = 1.0 - fz;
        const double value = charges[p];
        const i64* c = cell_corners + 8 * leaf;
        grid[c[0]] += gx * gy * gz * value;
        grid[c[1]] += fx * gy * gz * value;
        grid[c[2]] += gx * fy * gz * value;
        grid[c[3]] += fx * fy * gz * value;
        grid[c[4]] += gx * gy * fz * value;
        grid[c[5]] += fx * gy * fz * value;
        grid[c[6]] += gx * fy * fz * value;
        grid[c[7]] += fx * fy * fz * value;
    }
}

}  // namespace

extern "C" void deposit_nodes_3d_fast(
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
    deposit3d(0, n, points, points + stride, points + 2 * stride, charges, origin,
              spacing, cells, periodic, leaf_map, cell_corners, cell_lower, cell_span,
              charge);
}
