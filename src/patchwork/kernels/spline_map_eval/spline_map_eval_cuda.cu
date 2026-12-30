// The CUDA version (GPU) of the spline_map_eval kernel: one thread per point.

#include <cunumpy/array_view.cuh>

#include "patchwork/maps/spline.hpp"

extern "C" __global__ void spline_map_eval(
    Array1D<double> coefficients,
    Array1D<double> x_spans,
    Array1D<long long> lookup,
    Array2D<double> positions,
    Array2D<double> values,
    Array2D<double> jacobian,
    long long nx,
    long long ny,
    long long nspans,
    long long bins,
    long long need_jacobian,
    double lower_x,
    double upper_x,
    double inverse_bin,
    double angle_inverse_h,
    double period,
    double inverse_period,
    double center_x,
    double center_y) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= positions.shape[1]) return;
    const patchwork_spline::Spline spline{
        &coefficients(0), &x_spans(0), &lookup(0), nx, ny, nspans, bins,
        lower_x, upper_x, inverse_bin, angle_inverse_h, period,
        inverse_period, center_x, center_y};
    double value[2], jac[4];
    if (need_jacobian) {
        patchwork_spline::evaluate<true>(
            spline, positions(0, marker), positions(1, marker), &value[0], jac);
        for (int k = 0; k < 4; ++k) jacobian(k, marker) = jac[k];
    } else {
        patchwork_spline::evaluate<false>(
            spline, positions(0, marker), positions(1, marker), &value[0], nullptr);
    }
    values(0, marker) = value[0];
    values(1, marker) = value[1];
}
