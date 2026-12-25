// Uniform row means of a flat array: result[row] = mean(source[samples[row, :]]).
#include <cstdint>

namespace {

template <int64_t W>
inline void uniform_rows(int64_t rows, const double* source,
                         const int32_t* samples, double* result, double scale) {
    int64_t row = 0;
    for (; row + 4 <= rows; row += 4) {
        const int32_t* i0 = samples + row * W;
        const int32_t* i1 = i0 + W;
        const int32_t* i2 = i1 + W;
        const int32_t* i3 = i2 + W;
        if constexpr (W == 8) {
            double a0 = source[i0[0]] + source[i0[1]];
            double b0 = source[i0[2]] + source[i0[3]];
            double a1 = source[i1[0]] + source[i1[1]];
            double b1 = source[i1[2]] + source[i1[3]];
            double a2 = source[i2[0]] + source[i2[1]];
            double b2 = source[i2[2]] + source[i2[3]];
            double a3 = source[i3[0]] + source[i3[1]];
            double b3 = source[i3[2]] + source[i3[3]];
            a0 += source[i0[4]]; b0 += source[i0[5]];
            a0 += source[i0[6]]; b0 += source[i0[7]];
            a1 += source[i1[4]]; b1 += source[i1[5]];
            a1 += source[i1[6]]; b1 += source[i1[7]];
            a2 += source[i2[4]]; b2 += source[i2[5]];
            a2 += source[i2[6]]; b2 += source[i2[7]];
            a3 += source[i3[4]]; b3 += source[i3[5]];
            a3 += source[i3[6]]; b3 += source[i3[7]];
            result[row] = (a0 + b0) * scale;
            result[row + 1] = (a1 + b1) * scale;
            result[row + 2] = (a2 + b2) * scale;
            result[row + 3] = (a3 + b3) * scale;
        } else if constexpr (W == 4) {
            double t0 = (source[i0[0]] + source[i0[1]]) +
                        (source[i0[2]] + source[i0[3]]);
            double t1 = (source[i1[0]] + source[i1[1]]) +
                        (source[i1[2]] + source[i1[3]]);
            double t2 = (source[i2[0]] + source[i2[1]]) +
                        (source[i2[2]] + source[i2[3]]);
            double t3 = (source[i3[0]] + source[i3[1]]) +
                        (source[i3[2]] + source[i3[3]]);
            result[row] = t0 * scale;
            result[row + 1] = t1 * scale;
            result[row + 2] = t2 * scale;
            result[row + 3] = t3 * scale;
        } else {
            double t0 = source[i0[0]], t1 = source[i1[0]],
                   t2 = source[i2[0]], t3 = source[i3[0]];
            for (int64_t k = 1; k < W; ++k) {
                t0 += source[i0[k]];
                t1 += source[i1[k]];
                t2 += source[i2[k]];
                t3 += source[i3[k]];
            }
            result[row] = t0 * scale;
            result[row + 1] = t1 * scale;
            result[row + 2] = t2 * scale;
            result[row + 3] = t3 * scale;
        }
    }
    for (; row < rows; ++row) {
        const int32_t* index = samples + row * W;
        double total = source[index[0]];
        for (int64_t k = 1; k < W; ++k) total += source[index[k]];
        result[row] = total * scale;
    }
}

}  // namespace

extern "C" void uniform_row_sum(
    double* source, const int64_t* source_shape, int32_t* samples,
    const int64_t* samples_shape, double* result, const int64_t* result_shape) {
    (void)source_shape;
    (void)result_shape;
    const int64_t rows = samples_shape[0];
    const int64_t width = samples_shape[1];
    const double scale = 1.0 / static_cast<double>(width);
    if (width == 8) {
        uniform_rows<8>(rows, source, samples, result, scale);
        return;
    }
    if (width == 4) {
        uniform_rows<4>(rows, source, samples, result, scale);
        return;
    }
    if (width == 2) {
        uniform_rows<2>(rows, source, samples, result, scale);
        return;
    }
    for (int64_t row = 0; row < rows; ++row) {
        const int32_t* index = samples + row * width;
        double total = 0.0;
        for (int64_t k = 0; k < width; ++k) total += source[index[k]];
        result[row] = total * scale;
    }
}
