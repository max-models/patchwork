// Bilinear/biquadratic interpolation rows from a flat received scratch array.
#include <cstdint>

namespace {

using i64 = int64_t;

inline double axis_fraction(int32_t packed, int axis) {
    const int32_t code = (packed >> (8 * axis)) & 0xFF;
    return static_cast<double>(code - 128) * 0.25;
}

template <int D>
inline double fraction_value(int32_t packed, const int32_t* index,
                             const double* source) {
    if constexpr (D == 1) {
        const double f0 = axis_fraction(packed, 0);
        return source[index[0]] * (1.0 - f0) + source[index[1]] * f0;
    } else if constexpr (D == 2) {
        const int32_t cx = packed & 0xFF, cy = (packed >> 8) & 0xFF;
        if ((cx == 129 || cx == 131) && (cy == 129 || cy == 131)) {
            static constexpr int PC[4] = {0, 1, 1, 2};
            static constexpr double W[3] = {0.0625, 0.1875, 0.5625};
            const int mask = ((cx == 131) << 1) | (cy == 131);
            return (source[index[0]] * W[PC[mask]] +
                    source[index[1]] * W[PC[mask ^ 1]]) +
                   (source[index[2]] * W[PC[mask ^ 2]] +
                    source[index[3]] * W[PC[mask ^ 3]]);
        }
        const double fx1 = axis_fraction(packed, 0), fx0 = 1.0 - fx1;
        const double fy1 = axis_fraction(packed, 1), fy0 = 1.0 - fy1;
        return (source[index[0]] * (fx0 * fy0) +
                source[index[1]] * (fx0 * fy1)) +
               (source[index[2]] * (fx1 * fy0) +
                source[index[3]] * (fx1 * fy1));
    } else {
        const int32_t cx = packed & 0xFF, cy = (packed >> 8) & 0xFF,
                      cz = (packed >> 16) & 0xFF;
        if ((cx == 129 || cx == 131) && (cy == 129 || cy == 131) &&
            (cz == 129 || cz == 131)) {
            static constexpr int PC[8] = {0, 1, 1, 2, 1, 2, 2, 3};
            static constexpr double W[4] = {0.015625, 0.046875, 0.140625, 0.421875};
            const int mask = ((cx == 131) << 2) | ((cy == 131) << 1) | (cz == 131);
            const double a = source[index[0]] * W[PC[mask]] +
                             source[index[1]] * W[PC[mask ^ 1]] +
                             source[index[2]] * W[PC[mask ^ 2]] +
                             source[index[3]] * W[PC[mask ^ 3]];
            const double b = source[index[4]] * W[PC[mask ^ 4]] +
                             source[index[5]] * W[PC[mask ^ 5]] +
                             source[index[6]] * W[PC[mask ^ 6]] +
                             source[index[7]] * W[PC[mask ^ 7]];
            return a + b;
        }
        const double fx1 = axis_fraction(packed, 0), fx0 = 1.0 - fx1;
        const double fy1 = axis_fraction(packed, 1), fy0 = 1.0 - fy1;
        const double fz1 = axis_fraction(packed, 2), fz0 = 1.0 - fz1;
        const double a = source[index[0]] * (fx0 * fy0 * fz0) +
                         source[index[1]] * (fx0 * fy0 * fz1) +
                         source[index[2]] * (fx0 * fy1 * fz0) +
                         source[index[3]] * (fx0 * fy1 * fz1);
        const double b = source[index[4]] * (fx1 * fy0 * fz0) +
                         source[index[5]] * (fx1 * fy0 * fz1) +
                         source[index[6]] * (fx1 * fy1 * fz0) +
                         source[index[7]] * (fx1 * fy1 * fz1);
        return a + b;
    }
}

template <int D>
void fraction_rows(i64 rows, const double* source, const int32_t* target,
                   const int32_t* slots, const int32_t* fractions,
                   double* result) {
    constexpr i64 C = i64(1) << D;
    i64 row = 0;
    for (; row + 4 <= rows; row += 4) {
        const int32_t* s0 = slots + row * C;
        const int32_t* s1 = s0 + C;
        const int32_t* s2 = s1 + C;
        const int32_t* s3 = s2 + C;
        const double v0 = fraction_value<D>(fractions[row], s0, source);
        const double v1 = fraction_value<D>(fractions[row + 1], s1, source);
        const double v2 = fraction_value<D>(fractions[row + 2], s2, source);
        const double v3 = fraction_value<D>(fractions[row + 3], s3, source);
        result[target[row]] = v0;
        result[target[row + 1]] = v1;
        result[target[row + 2]] = v2;
        result[target[row + 3]] = v3;
    }
    for (; row < rows; ++row)
        result[target[row]] = fraction_value<D>(
            fractions[row], slots + row * C, source);
}

}  // namespace

extern "C" void fast_fraction_apply(
    int64_t ndim, double* source, const int64_t* source_shape, int32_t* target,
    const int64_t* target_shape, int32_t* slots, const int64_t* slots_shape,
    int32_t* fractions, const int64_t* fractions_shape, double* result,
    const int64_t* result_shape) {
    (void)source_shape;
    (void)slots_shape;
    (void)fractions_shape;
    (void)result_shape;
    const i64 rows = target_shape[0];
    if (ndim == 1)
        fraction_rows<1>(rows, source, target, slots, fractions, result);
    else if (ndim == 2)
        fraction_rows<2>(rows, source, target, slots, fractions, result);
    else
        fraction_rows<3>(rows, source, target, slots, fractions, result);
}
