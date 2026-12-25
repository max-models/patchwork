// The C++ version (CPU) of the line_sweep kernel.
//
// The two sweeps of a tridiagonal solve (Thomas), every row holding one value per mode.

#include <cstdint>

template <typename S>
void line_sweep(
    S* data, const int64_t* data_shape,
    S* upper, const int64_t* /*upper_shape*/,
    S* inverse, const int64_t* /*inverse_shape*/,
    double off, int64_t modes) {
    if (modes == 0) return;
    const int64_t rows = data_shape[0] / modes;
    if (rows == 0) return;
    for (int64_t m = 0; m < modes; ++m) data[m] *= inverse[m];
    for (int64_t row = 1; row < rows; ++row) {
        S* here = data + row * modes;
        const S* above = here - modes;
        const S* scale = inverse + row * modes;
    #pragma omp simd
        for (int64_t m = 0; m < modes; ++m) here[m] = (S)((here[m] - off * above[m]) * scale[m]);
    }
    for (int64_t row = rows - 2; row >= 0; --row) {
        S* here = data + row * modes;
        const S* below = here + modes;
        const S* factor = upper + row * modes;
    #pragma omp simd
        for (int64_t m = 0; m < modes; ++m) here[m] -= factor[m] * below[m];
    }
}
