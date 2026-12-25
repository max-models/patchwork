// The C++ version (CPU) of the line_correct kernel.
//
// Adds the two boundary solutions of a line solve, every row holding one value per mode.

#include <cstdint>

template <typename S>
void line_correct(
    S* data, const int64_t* data_shape,
    S* left, const int64_t* /*left_shape*/,
    S* right, const int64_t* /*right_shape*/,
    S* before, const int64_t* before_shape,
    S* after, const int64_t* /*after_shape*/) {
    const int64_t modes = before_shape[0], size = data_shape[0];
    if (modes == 0) return;
    for (int64_t base = 0; base + modes <= size; base += modes) {
    #pragma omp simd
        for (int64_t m = 0; m < modes; ++m)
            data[base + m] += before[m] * left[base + m] + after[m] * right[base + m];
    }
}
