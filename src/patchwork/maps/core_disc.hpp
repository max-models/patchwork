// The closed-form core-disc map: point and Jacobian of one logical point.
//
// The logical square [0, 1]^2 is u = 2 xi - 1, v = 2 eta - 1 in [-1, 1]. The core
// |u|, |v| <= c is the square [-a, a]^2 by a scaling; the frame around it is a
// Coons patch of four edges per quadrant (the right block, rotated by a quarter
// turn). `evaluate` writes the physical point (x, y) and the 2 x 2 Jacobian
// (J_00, J_01, J_10, J_11, row-major, physical row, logical column). The
// formulas are the ones of `CoreDiscMap._in_plane`, shared by its NumPy, C++
// and CUDA versions.

#ifndef PATCHWORK_MAPS_CORE_DISC_HPP
#define PATCHWORK_MAPS_CORE_DISC_HPP

#if defined(__CUDACC__)
#define PATCHWORK_CORE_DISC_HD __device__ __forceinline__
#else
#include <cmath>
#define PATCHWORK_CORE_DISC_HD inline
#endif

namespace patchwork_core_disc {

struct Geometry {
    double core;
    double half_side;
    double radius;
    double quarter;
    double theta;
    double k;
    double scale;
    double c00x, c00y, c10x, c10y, c01x, c01y, c11x, c11y;
    double inverse_c, inverse_one_minus_c, inverse_one_plus_c;

    PATCHWORK_CORE_DISC_HD Geometry(double core, double half_side, double radius)
        : core(core), half_side(half_side), radius(radius) {
        const double pi = 3.14159265358979323846;
        quarter = 0.25 * pi;
        theta = quarter * core;
        k = radius / sqrt(2.0);
        scale = half_side / core;
        c00x = half_side;
        c00y = -half_side;
        c10x = k;
        c10y = -k;
        c01x = k;
        c01y = k;
        c11x = radius * cos(theta);
        c11y = radius * sin(theta);
        inverse_c = 1.0 / core;
        inverse_one_minus_c = 1.0 / (1.0 - core);
        inverse_one_plus_c = 1.0 / (1.0 + core);
    }
};

// The right block: the point and its derivatives along u and v.
PATCHWORK_CORE_DISC_HD void right(
    const Geometry& g, double u, double v, double* x, double* y,
    double* fu_x, double* fu_y, double* fv_x, double* fv_y) {
    const double c = g.core, a = g.half_side, big = g.radius;
    const double s = (u - c) * g.inverse_one_minus_c;
    const double t = (v + c) * g.inverse_one_plus_c;
    const double weight = v > c ? (v - c) * g.inverse_one_minus_c : 0.0;
    const bool below = v <= c;
    const double left_x = below ? a : a + weight * (g.k - a);
    const double left_y = below ? a * v * g.inverse_c : a + weight * (g.k - a);
    const double left_dx = below ? 0.0 : (g.k - a) * g.inverse_one_minus_c;
    const double left_dy = below ? a * g.inverse_c : (g.k - a) * g.inverse_one_minus_c;
    const double wb = (u - c) * g.inverse_one_minus_c;
    const double bottom_x = a + wb * (g.k - a);
    const double bottom_y = -a + wb * (a - g.k);
    const double bottom_dx = (g.k - a) * g.inverse_one_minus_c;
    const double bottom_dy = (a - g.k) * g.inverse_one_minus_c;
    const double phi_r = -g.quarter + (g.theta + g.quarter) * (v + c) * g.inverse_one_plus_c;
    const double right_x = big * cos(phi_r);
    const double right_y = big * sin(phi_r);
    const double rate_r = (g.theta + g.quarter) * g.inverse_one_plus_c;
    const double right_dx = -right_y * rate_r;
    const double right_dy = right_x * rate_r;
    const double phi_t = g.quarter - g.quarter * (u - c);
    const double top_x = big * cos(phi_t);
    const double top_y = big * sin(phi_t);
    const double top_dx = top_y * g.quarter;
    const double top_dy = -top_x * g.quarter;
    const double one_s = 1.0 - s, one_t = 1.0 - t;
    const double bilinear_x = one_s * one_t * g.c00x + s * one_t * g.c10x
                            + one_s * t * g.c01x + s * t * g.c11x;
    const double bilinear_y = one_s * one_t * g.c00y + s * one_t * g.c10y
                            + one_s * t * g.c01y + s * t * g.c11y;
    const double sx = -one_t * g.c00x + one_t * g.c10x - t * g.c01x + t * g.c11x;
    const double sy = -one_t * g.c00y + one_t * g.c10y - t * g.c01y + t * g.c11y;
    const double tx = -one_s * g.c00x - s * g.c10x + one_s * g.c01x + s * g.c11x;
    const double ty = -one_s * g.c00y - s * g.c10y + one_s * g.c01y + s * g.c11y;
    *x = one_s * left_x + s * right_x + one_t * bottom_x + t * top_x - bilinear_x;
    *y = one_s * left_y + s * right_y + one_t * bottom_y + t * top_y - bilinear_y;
    *fu_x = (right_x - left_x - sx) * g.inverse_one_minus_c
          + one_t * bottom_dx + t * top_dx;
    *fu_y = (right_y - left_y - sy) * g.inverse_one_minus_c
          + one_t * bottom_dy + t * top_dy;
    *fv_x = one_s * left_dx + s * right_dx
          + (top_x - bottom_x - tx) * g.inverse_one_plus_c;
    *fv_y = one_s * left_dy + s * right_dy
          + (top_y - bottom_y - ty) * g.inverse_one_plus_c;
}

PATCHWORK_CORE_DISC_HD void evaluate(
    const Geometry& g, double xi, double eta,
    double* value_x, double* value_y, double* jacobian) {
    const double u = 2.0 * xi - 1.0;
    const double v = 2.0 * eta - 1.0;
    const double c = g.core;
    const double tolerance = 1.0e-12;
    const double abs_u = u < 0.0 ? -u : u;
    const double abs_v = v < 0.0 ? -v : v;
    if (abs_u <= c && abs_v <= c) {
        // the Cartesian core
        *value_x = g.scale * u;
        *value_y = g.scale * v;
        const double two_scale = 2.0 * g.scale;
        jacobian[0] = two_scale;
        jacobian[1] = 0.0;
        jacobian[2] = 0.0;
        jacobian[3] = two_scale;
        return;
    }
    // the four quadrants, the first one that holds the point
    for (int quarter = 0; quarter < 4; ++quarter) {
        const double cq = quarter == 0 ? 1.0 : (quarter == 2 ? -1.0 : 0.0);
        const double sq = quarter == 1 ? -1.0 : (quarter == 3 ? 1.0 : 0.0);
        const double ur = cq * u - sq * v;
        const double vr = sq * u + cq * v;
        if (!(ur >= c - tolerance && ur <= 1.0 + tolerance &&
              vr >= -c - tolerance && vr <= 1.0 + tolerance)) continue;
        double px, py, fux, fuy, fvx, fvy;
        right(g, ur, vr, &px, &py, &fux, &fuy, &fvx, &fvy);
        const double back_c = cq, back_s = -sq;
        *value_x = back_c * px - back_s * py;
        *value_y = back_s * px + back_c * py;
        // J = 2 * rotate * right * forward, right = [[fux, fvx], [fuy, fvy]]
        const double r00 = fux, r01 = fvx, r10 = fuy, r11 = fvy;
        const double forward00 = cq, forward01 = -sq, forward10 = sq, forward11 = cq;
        const double a00 = r00 * forward00 + r01 * forward10;
        const double a01 = r00 * forward01 + r01 * forward11;
        const double a10 = r10 * forward00 + r11 * forward10;
        const double a11 = r10 * forward01 + r11 * forward11;
        jacobian[0] = 2.0 * (back_c * a00 - back_s * a10);
        jacobian[1] = 2.0 * (back_c * a01 - back_s * a11);
        jacobian[2] = 2.0 * (back_s * a00 + back_c * a10);
        jacobian[3] = 2.0 * (back_s * a01 + back_c * a11);
        return;
    }
    // outside every block (a non-finite point): zeros, as the NumPy version gives
    *value_x = 0.0;
    *value_y = 0.0;
    jacobian[0] = jacobian[1] = jacobian[2] = jacobian[3] = 0.0;
}

}  // namespace patchwork_core_disc

#endif
