// Apply compact interpolation rows (base flat index and per-axis fractions).
#include <cstdint>

namespace {

using i64 = int64_t;

template <int D>
void apply(i64 rows, const double* source, const i64* target, const i64* base,
           const double* fractions, const i64* strides, double* result) {
    for (i64 row = 0; row < rows; ++row) {
        const i64 b = base[row];
        const double* f = fractions + row * D;
        double total = 0.0;
        if constexpr (D == 1) {
            const double f0 = f[0];
            total = source[b] * (1.0 - f0) + source[b + strides[0]] * f0;
        } else if constexpr (D == 2) {
            const double fx0 = 1.0 - f[0], fx1 = f[0];
            const double fy0 = 1.0 - f[1], fy1 = f[1];
            const i64 sx = strides[0], sy = strides[1];
            total = source[b] * (fx0 * fy0) +
                    source[b + sy] * (fx0 * fy1) +
                    source[b + sx] * (fx1 * fy0) +
                    source[b + sx + sy] * (fx1 * fy1);
        } else {
            const double fx0 = 1.0 - f[0], fx1 = f[0];
            const double fy0 = 1.0 - f[1], fy1 = f[1];
            const double fz0 = 1.0 - f[2], fz1 = f[2];
            const i64 sx = strides[0], sy = strides[1], sz = strides[2];
            total = source[b] * (fx0 * fy0 * fz0) +
                    source[b + sz] * (fx0 * fy0 * fz1) +
                    source[b + sy] * (fx0 * fy1 * fz0) +
                    source[b + sy + sz] * (fx0 * fy1 * fz1) +
                    source[b + sx] * (fx1 * fy0 * fz0) +
                    source[b + sx + sz] * (fx1 * fy0 * fz1) +
                    source[b + sx + sy] * (fx1 * fy1 * fz0) +
                    source[b + sx + sy + sz] * (fx1 * fy1 * fz1);
        }
        result[target[row]] = total;
    }
}

}  // namespace

extern "C" void fast_halo_apply(
    int64_t ndim, double* source, const int64_t* source_shape,
    int64_t* target, const int64_t* target_shape,
    int64_t* base, const int64_t* base_shape,
    double* fractions, const int64_t* fractions_shape,
    int64_t* strides, const int64_t* strides_shape,
    int64_t* copy_to, const int64_t* copy_to_shape,
    int64_t* copy_from, const int64_t* copy_from_shape,
    int64_t copy_count,
    double* result, const int64_t* result_shape) {
    (void)source_shape;
    (void)base_shape;
    (void)fractions_shape;
    (void)strides_shape;
    (void)copy_to_shape;
    (void)copy_from_shape;
    (void)result_shape;
    for (i64 i = 0; i < copy_count; ++i) {
        result[copy_to[i]] = result[copy_from[i]];
    }
    const i64 rows = target_shape[0];
    if (ndim == 1) {
        apply<1>(rows, source, target, base, fractions, strides, result);
    } else if (ndim == 2) {
        apply<2>(rows, source, target, base, fractions, strides, result);
    } else {
        apply<3>(rows, source, target, base, fractions, strides, result);
    }
}
