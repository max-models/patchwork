// The C++ version (CPU) of the spline_map_eval kernel.

#include <cstdint>

#include "patchwork/maps/spline.hpp"

extern "C" void spline_map_eval(
    double* coefficients, const int64_t* /*coefficients_shape*/,
    double* x_spans, const int64_t* /*x_spans_shape*/,
    int64_t* lookup, const int64_t* /*lookup_shape*/,
    double* positions, const int64_t* positions_shape,
    double* values, const int64_t* /*values_shape*/,
    double* jacobian, const int64_t* /*jacobian_shape*/,
    int64_t nx, int64_t ny, int64_t nspans, int64_t bins, int64_t need_jacobian,
    double lower_x, double upper_x, double inverse_bin,
    double angle_inverse_h, double period, double inverse_period,
    double center_x, double center_y) {
    const int64_t count = positions_shape[1];
    const patchwork_spline::Spline spline{
        coefficients, x_spans,
        reinterpret_cast<const patchwork_spline_int*>(lookup),
        nx, ny, nspans, bins,
        lower_x, upper_x, inverse_bin, angle_inverse_h, period,
        inverse_period, center_x, center_y};
    if (need_jacobian) {
#pragma omp parallel for schedule(static) if (count >= 4096)
        for (int64_t marker = 0; marker < count; ++marker) {
            double value[2], jac[4];
            patchwork_spline::evaluate<true>(
                spline, positions[marker], positions[count + marker],
                &value[0], jac);
            values[marker] = value[0];
            values[count + marker] = value[1];
            for (int k = 0; k < 4; ++k) jacobian[k * count + marker] = jac[k];
        }
    } else {
#pragma omp parallel for schedule(static) if (count >= 4096)
        for (int64_t marker = 0; marker < count; ++marker) {
            double value[2];
            patchwork_spline::evaluate<false>(
                spline, positions[marker], positions[count + marker],
                &value[0], nullptr);
            values[marker] = value[0];
            values[count + marker] = value[1];
        }
    }
}
