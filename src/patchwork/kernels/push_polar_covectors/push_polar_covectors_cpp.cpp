// Logical covectors at the markers turned into physical vectors on a polar spline map.
//
// The C++ version (CPU); push_polar_covectors_numpy.py next to this file documents the
// arguments. The arithmetic is double, the markers float32 or float64.

#include <cmath>
#include <cstdint>

#include "patchwork/kernels/grid_cells.hpp"

template <typename S>
void push_polar_covectors(
    S* positions, const int64_t* positions_shape,
    S* covectors, const int64_t* /*covectors_shape*/,
    S* result, const int64_t* /*result_shape*/,
    double* circle, const int64_t* circle_shape,
    double cell_size, int64_t degree, double minor_radius, double elongation,
    double triangularity, double major_radius, int64_t toroidal) {
    using namespace patchwork_grid;
    const i64 ndim = positions_shape[0], markers = positions_shape[1];
    const i64 num = circle_shape[1];
    const double* cosines = circle;
    const double* sines = circle + num;
    const double cells = 1.0 / cell_size;
    with_degree(degree, [&](auto chosen) {
        constexpr int DEGREE = decltype(chosen)::value;
#pragma omp parallel for schedule(static) if (markers >= 4096)
        for (i64 marker = 0; marker < markers; ++marker) {
            const double s = positions[marker];
            const double rel = (double)positions[markers + marker] * cells;
            i64 node[4];
            double weight[4];
            Spline<DEGREE>::fill(rel, num, 1, node, weight);
            double vc = 0.0, vs = 0.0, dc = 0.0, ds = 0.0;
            for (int a = 0; a <= DEGREE; ++a) {
                vc += weight[a] * cosines[node[a]];
                vs += weight[a] * sines[node[a]];
            }
            const int count = along_cell<DEGREE>(rel, num, 1, node, weight);
            for (int a = 0; a < count; ++a) {
                const i64 after = node[a] + 1 == num ? 0 : node[a] + 1;
                dc += weight[a] * (cosines[after] - cosines[node[a]]);
                ds += weight[a] * (sines[after] - sines[node[a]]);
            }
            dc *= cells;
            ds *= cells;
            const double along_s = covectors[marker];
            const double along_angle = covectors[markers + marker] / s;
            const double inverse = 1.0 / (vc * ds - vs * dc);
            const double in_p = (ds * along_s - vs * along_angle) * inverse;
            const double in_q = (vc * along_angle - dc * along_s) * inverse;
            const double p = s * vc, q = s * vs;
            const double in_radius = in_p / minor_radius;
            const double in_height =
                (in_q + 2.0 * triangularity * q * in_p) / (elongation * minor_radius);
            if (ndim == 3 && toroidal == 1) {
                const double radius =
                    major_radius + minor_radius * (p - triangularity * q * q);
                const double turn = covectors[2 * markers + marker] / radius;
                const double angle = positions[2 * markers + marker];
                const double cosine = std::cos(angle), sine = std::sin(angle);
                result[marker] = (S)(in_radius * cosine - turn * sine);
                result[markers + marker] = (S)(-in_radius * sine - turn * cosine);
                result[2 * markers + marker] = (S)in_height;
            } else {
                if (ndim == 3) result[2 * markers + marker] = covectors[2 * markers + marker];
                result[marker] = (S)in_radius;
                result[markers + marker] = (S)in_height;
            }
        }
    });
}
