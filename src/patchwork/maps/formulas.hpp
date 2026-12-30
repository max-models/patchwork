// The formulas of the built-in 2D maps: the physical point of one logical point.
//
// `Formula` holds the kind of the map and its parameters; `point` gives F. To add a
// formula, add its number to `Kind`, a function here, one in the NumPy version
// (`kernels/map_points/map_points_numpy.py`) and the method `_formula` of the map.
// A point that is not finite gives NaN, but for the core disc, which gives zeros.
// The first four parameters are the shaping of `Shaped` (major radius, minor radius,
// elongation, triangularity), used if `shaped` is set; those of the kind follow.

#ifndef PATCHWORK_MAPS_FORMULAS_HPP
#define PATCHWORK_MAPS_FORMULAS_HPP

#if !defined(__CUDACC__)
#include <cmath>
#endif

#include "patchwork/maps/core_disc.hpp"

#if defined(__CUDACC__)
#define PATCHWORK_FORMULA_HD __device__ __forceinline__
#else
#define PATCHWORK_FORMULA_HD inline
#endif

namespace patchwork_formulas {

// the order of `KINDS` in `kernels/map_points`
enum Kind { ANNULUS = 0, COLELLA = 1, CORE_DISC = 2, SQUARE_RING = 3, MILLER = 4, POLAR_DISC = 5 };

constexpr double PI = 3.14159265358979323846;

PATCHWORK_FORMULA_HD bool finite(double x) { return x - x == 0.0; }

PATCHWORK_FORMULA_HD void annulus(double r, double angle, double* x, double* y) {
    *x = r * cos(angle);
    *y = r * sin(angle);
}

// p: amplitude, length along x, length along y
PATCHWORK_FORMULA_HD void colella(const double* p, double xi, double eta, double* x, double* y) {
    const double bump = p[0] * sin(2.0 * PI * xi) * sin(2.0 * PI * eta);
    *x = p[1] * (xi + bump);
    *y = p[2] * (eta + bump);
}

// p: inner half side, radius of the circle, outer half side, center
PATCHWORK_FORMULA_HD void square_ring(const double* p, double s, double t, double* x, double* y) {
    if (!finite(s) || !finite(t)) {
        *x = *y = (s - s) + (t - t);
        return;
    }
    double around = t;
    if (!(t >= 0.0 && t < 4.0)) {
        around = fmod(t, 4.0);
        if (around < 0.0) around += 4.0;
    }
    int side = int(around);
    if (side > 3) side = 3;
    const double u = 2.0 * (around - side) - 1.0;
    const double weight = s <= 1.0 ? 1.0 - s : s - 1.0;
    const double half = s <= 1.0 ? p[0] : p[2];
    const double arc = (1.0 - weight) * p[1];
    const double across = arc * cos(PI / 4.0 * u) + weight * half;
    const double along = arc * sin(PI / 4.0 * u) + weight * half * u;
    // the right side, turned by quarter turns
    *x = p[3] + (side == 0 ? across : side == 1 ? -along : side == 2 ? -across : along);
    *y = p[4] + (side == 0 ? along : side == 1 ? across : side == 2 ? -along : -across);
}

// p: major radius, minor radius, elongation, triangularity
PATCHWORK_FORMULA_HD void miller(const double* p, double r, double angle, double* x, double* y) {
    const double sine = sin(angle);
    *x = p[0] + p[1] * r * cos(angle + p[3] * sine);
    *y = p[2] * p[1] * r * sine;
}

// p: number of splines n around, their degree (2 or 3), n coefficients of x, n of y
PATCHWORK_FORMULA_HD void polar_disc(const double* p, double s, double angle, double* x, double* y) {
    if (!finite(angle)) {
        *x = *y = angle - angle;
        return;
    }
    const long long num = (long long)p[0], degree = (long long)p[1];
    const double* circle = p + 2;
    double rel = angle / (2.0 * PI / p[0]);
    rel = rel - p[0] * floor(rel / p[0]);
    const double middle = degree == 2 ? floor(rel + 0.5) : floor(rel);
    const double d = rel - middle, e = 1.0 - d;
    double weight[4];
    if (degree == 2) {
        weight[0] = 0.5 * (0.5 - d) * (0.5 - d);
        weight[1] = 0.75 - d * d;
        weight[2] = 0.5 * (0.5 + d) * (0.5 + d);
    } else {
        weight[0] = e * e * e / 6.0;
        weight[1] = (3.0 * d * d * d - 6.0 * d * d + 4.0) / 6.0;
        weight[2] = (3.0 * e * e * e - 6.0 * e * e + 4.0) / 6.0;
        weight[3] = d * d * d / 6.0;
    }
    double cosine = 0.0, sine = 0.0;
    for (long long a = 0; a <= degree; ++a) {
        const long long node = ((long long)middle - 1 + a + num) % num;
        cosine += weight[a] * circle[node];
        sine += weight[a] * circle[num + node];
    }
    *x = s * cosine;
    *y = s * sine;
}

struct Formula {
    int kind;
    bool shaped;
    const double* shape;
    const double* own;  // the parameters of the kind
    patchwork_core_disc::Geometry disc;

    PATCHWORK_FORMULA_HD Formula(int kind, bool shaped, const double* p)
        : kind(kind), shaped(shaped), shape(p), own(p + 4),
          disc(kind == CORE_DISC ? p[4] : 0.5, kind == CORE_DISC ? p[5] : 0.5,
               kind == CORE_DISC ? p[6] : 1.0) {}

    PATCHWORK_FORMULA_HD void point(double xi, double eta, double* x, double* y) const {
        double p = 0.0, q = 0.0;
        switch (kind) {
            case ANNULUS: annulus(xi, eta, &p, &q); break;
            case COLELLA: colella(own, xi, eta, &p, &q); break;
            case CORE_DISC: {
                double jacobian[4];
                patchwork_core_disc::evaluate(disc, xi, eta, &p, &q, jacobian);
                break;
            }
            case SQUARE_RING: square_ring(own, xi, eta, &p, &q); break;
            case MILLER: miller(own, xi, eta, &p, &q); break;
            case POLAR_DISC: polar_disc(own, xi, eta, &p, &q); break;
        }
        if (shaped) {
            p = shape[0] + shape[1] * (p - shape[3] * q * q);
            q = shape[2] * shape[1] * q;
        }
        *x = p;
        *y = q;
    }
};

}  // namespace patchwork_formulas

#endif  // PATCHWORK_MAPS_FORMULAS_HPP
