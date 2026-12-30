// Tensor-product cubic B-spline map: point and Jacobian of one logical point.
//
// The first logical axis is a clamped cubic B-spline whose four basis
// functions on each knot span are precomputed as cubic polynomials in the
// normalised span coordinate. `x_spans` holds 18 doubles per span:
// `[left, inverse_h, c0..c3 of basis 0, c0..c3 of basis 1, ...]`, with the
// polynomial `c0 + c1 r + c2 r^2 + c3 r^3` and `r = (x - left) / h`. The
// second axis is a uniform periodic cubic B-spline with `n` cells and
// `ny = n + 3` coefficients, and knots `(j - 3) h`; its four weights are the
// universal cardinal cubic B-spline weights. `coefficients` holds
// `nx * ny * 2` doubles in C order, `coefficients[(i * ny + j) * 2 + axis]`,
// matching the array of `scipy.interpolate.NdBSpline` for the same knots.
//
// `lookup` maps a uniform bin over `[lower_x, upper_x]` to the first span
// containing its left edge; the span is advanced if a bin holds several.
// Points beyond `[lower_x, upper_x]` evaluate at the end label and scale the
// point about `(center_x, center_y)`, as `FluxSurfaceMap.physical` does.
// `evaluate` writes the physical point (x, y) and the 2 x 2 Jacobian
// `[J_00, J_01, J_10, J_11]` (row-major, physical row, logical column). It is
// shared by the NumPy, C++ and CUDA versions of `kernels/spline_map_eval`.

#ifndef PATCHWORK_MAPS_SPLINE_HPP
#define PATCHWORK_MAPS_SPLINE_HPP

typedef long long patchwork_spline_int;

#if defined(__CUDACC__)
#define PATCHWORK_SPLINE_HD __device__ __forceinline__
#else
#include <cmath>
#define PATCHWORK_SPLINE_HD inline
#endif

namespace patchwork_spline {

struct Spline {
    const double* coefficients;
    const double* x_spans;
    const patchwork_spline_int* lookup;
    long long nx;
    long long ny;
    long long nspans;
    long long bins;
    double lower_x;
    double upper_x;
    double inverse_bin;
    double angle_inverse_h;
    double period;
    double inverse_period;
    double center_x;
    double center_y;
};

template <bool NeedJacobian>
PATCHWORK_SPLINE_HD void evaluate(
    const Spline& spline, double x, double y, double* value, double* jacobian) {
    if (!(x > -1.0e300 && x < 1.0e300 && y > -1.0e300 && y < 1.0e300)) {
        const double bad = (x - x) + (y - y);
        value[0] = value[1] = bad;
        if constexpr (NeedJacobian) {
            jacobian[0] = jacobian[1] = jacobian[2] = jacobian[3] = bad;
        }
        return;
    }
    // The periodic angle: wrapped only when it is outside the period.
    if (y < 0.0 || y >= spline.period) {
        y = y - spline.period * floor(y * spline.inverse_period);
        if (y >= spline.period) y = 0.0;
        if (y < 0.0) y += spline.period;
    }
    const long long num_angle = spline.ny - 3;
    long long first_angle = (long long)(y * spline.angle_inverse_h);
    if (first_angle < 0) first_angle = 0;
    if (first_angle >= num_angle) first_angle = num_angle - 1;
    const double ry = y * spline.angle_inverse_h - (double)first_angle;
    const double ey = 1.0 - ry;
    const double ry2 = ry * ry;
    const double ey2 = ey * ey;
    const double one_sixth = 1.0 / 6.0;
    const double wy[4] = {
        one_sixth * ey2 * ey,
        one_sixth * (3.0 * ry2 * ry - 6.0 * ry2 + 4.0),
        one_sixth * (3.0 * ey2 * ey - 6.0 * ey2 + 4.0),
        one_sixth * ry2 * ry,
    };
    double dwy[4];
    if constexpr (NeedJacobian) {
        dwy[0] = -0.5 * ey2 * spline.angle_inverse_h;
        dwy[1] = (1.5 * ry2 - 2.0 * ry) * spline.angle_inverse_h;
        dwy[2] = (2.0 * ey - 1.5 * ey2) * spline.angle_inverse_h;
        dwy[3] = 0.5 * ry2 * spline.angle_inverse_h;
    }
    // The first coordinate: clamped to its domain, and scaled beyond it.
    double held = x;
    if (held < spline.lower_x) held = spline.lower_x;
    if (held > spline.upper_x) held = spline.upper_x;
    long long span_index;
    if (held <= spline.lower_x) {
        span_index = 0;
    } else if (held >= spline.upper_x) {
        span_index = spline.nspans - 1;
    } else {
        long long bin = (long long)((held - spline.lower_x) * spline.inverse_bin);
        if (bin < 0) bin = 0;
        if (bin >= spline.bins) bin = spline.bins - 1;
        span_index = spline.lookup[bin];
        if (span_index < 0) span_index = 0;
        if (span_index >= spline.nspans) span_index = spline.nspans - 1;
        while (span_index + 1 < spline.nspans
               && spline.x_spans[18 * (span_index + 1)] <= held) {
            ++span_index;
        }
    }
    const double* span = spline.x_spans + 18 * span_index;
    const double inverse_h = span[1];
    const double rx = (held - span[0]) * inverse_h;
    double wx[4], dwx[4];
    for (int i = 0; i < 4; ++i) {
        const double* c = span + 2 + 4 * i;
        wx[i] = ((c[3] * rx + c[2]) * rx + c[1]) * rx + c[0];
        if constexpr (NeedJacobian) {
            dwx[i] = ((3.0 * c[3] * rx + 2.0 * c[2]) * rx + c[1]) * inverse_h;
        }
    }
    const long long ix0 = span_index;
    const long long iy0 = first_angle;
    double value_x = 0.0, value_y = 0.0;
    double along_x = 0.0, along_y = 0.0;
    double along_y_x = 0.0, along_y_y = 0.0;
    for (int i = 0; i < 4; ++i) {
        const double* row = spline.coefficients + ((ix0 + i) * spline.ny + iy0) * 2;
        double sum_x = 0.0, sum_y = 0.0;
        double slope_x = 0.0, slope_y = 0.0;
        for (int j = 0; j < 4; ++j) {
            const double c0 = row[2 * j], c1 = row[2 * j + 1];
            sum_x += wy[j] * c0;
            sum_y += wy[j] * c1;
            if constexpr (NeedJacobian) {
                slope_x += dwy[j] * c0;
                slope_y += dwy[j] * c1;
            }
        }
        value_x += wx[i] * sum_x;
        value_y += wx[i] * sum_y;
        if constexpr (NeedJacobian) {
            along_x += dwx[i] * sum_x;
            along_y += dwx[i] * sum_y;
            along_y_x += wx[i] * slope_x;
            along_y_y += wx[i] * slope_y;
        }
    }
    if (x != held) {
        const double factor = x / held;
        value_x = spline.center_x + (value_x - spline.center_x) * factor;
        value_y = spline.center_y + (value_y - spline.center_y) * factor;
    }
    value[0] = value_x;
    value[1] = value_y;
    if constexpr (NeedJacobian) {
        jacobian[0] = along_x;
        jacobian[1] = along_y_x;
        jacobian[2] = along_y;
        jacobian[3] = along_y_y;
    }
}

}  // namespace patchwork_spline

#endif
