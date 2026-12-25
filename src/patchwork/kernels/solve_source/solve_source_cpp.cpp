// The C++ version (CPU) of the solve_source kernel.
//
// The right-hand side of a solve: data = charge[start:] * weights + constant.

#include <cstdint>

template <typename S>
void solve_source(
    double* data, const int64_t* data_shape,
    S* charge, const int64_t* /*charge_shape*/,
    double* weights, const int64_t* /*weights_shape*/,
    double* constant, const int64_t* /*constant_shape*/,
    int64_t start) {
    #pragma omp parallel for simd schedule(static)
    for (int64_t i = 0; i < data_shape[0]; ++i)
        data[i] = (double)charge[start + i] * weights[i] + constant[i];
}
