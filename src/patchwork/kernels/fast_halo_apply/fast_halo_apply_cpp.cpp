// Apply one halo schedule: same-level copies and interpolation into a flat field.
#include <cstdint>

namespace {

using i64 = int64_t;

template <int D>
void compact_rows(i64 rows, const double* source, const i64* target,
                  const i64* base, const double* fractions, const i64* strides,
                  double* result) {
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

template <i64 C>
void row_rows_fixed(i64 rows, const double* source, const i64* target,
                    const i64* slots, const double* weights, double* result) {
    i64 row = 0;
    for (; row + 4 <= rows; row += 4) {
        const i64* i0 = slots + row * C;
        const i64* i1 = i0 + C;
        const i64* i2 = i1 + C;
        const i64* i3 = i2 + C;
        const double* w0 = weights + row * C;
        const double* w1 = w0 + C;
        const double* w2 = w1 + C;
        const double* w3 = w2 + C;
        double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;
        for (i64 k = 0; k < C; ++k) {
            t0 += source[i0[k]] * w0[k];
            t1 += source[i1[k]] * w1[k];
            t2 += source[i2[k]] * w2[k];
            t3 += source[i3[k]] * w3[k];
        }
        result[target[row]] = t0;
        result[target[row + 1]] = t1;
        result[target[row + 2]] = t2;
        result[target[row + 3]] = t3;
    }
    for (; row < rows; ++row) {
        const i64* index = slots + row * C;
        const double* weight = weights + row * C;
        double total = 0.0;
        for (i64 k = 0; k < C; ++k) total += source[index[k]] * weight[k];
        result[target[row]] = total;
    }
}

void row_rows(i64 rows, i64 columns, const double* source, const i64* target,
              const i64* slots, const double* weights, double* result) {
    if (columns == 8) {
        row_rows_fixed<8>(rows, source, target, slots, weights, result);
        return;
    }
    if (columns == 4) {
        row_rows_fixed<4>(rows, source, target, slots, weights, result);
        return;
    }
    i64 row = 0;
    for (; row + 4 <= rows; row += 4) {
        const i64* i0 = slots + row * columns;
        const i64* i1 = i0 + columns;
        const i64* i2 = i1 + columns;
        const i64* i3 = i2 + columns;
        const double* w0 = weights + row * columns;
        const double* w1 = w0 + columns;
        const double* w2 = w1 + columns;
        const double* w3 = w2 + columns;
        double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;
        for (i64 k = 0; k < columns; ++k) {
            t0 += source[i0[k]] * w0[k];
            t1 += source[i1[k]] * w1[k];
            t2 += source[i2[k]] * w2[k];
            t3 += source[i3[k]] * w3[k];
        }
        result[target[row]] = t0;
        result[target[row + 1]] = t1;
        result[target[row + 2]] = t2;
        result[target[row + 3]] = t3;
    }
    for (; row < rows; ++row) {
        const i64* index = slots + row * columns;
        const double* weight = weights + row * columns;
        double total = 0.0;
        for (i64 k = 0; k < columns; ++k)
            total += source[index[k]] * weight[k];
        result[target[row]] = total;
    }
}
template <int D>
inline double fraction_value(const double* f, const i64* index,
                             const double* source) {
    if constexpr (D == 1) {
        const double f0 = f[0];
        return source[index[0]] * (1.0 - f0) + source[index[1]] * f0;
    } else if constexpr (D == 2) {
        const double fx0 = 1.0 - f[0], fx1 = f[0];
        const double fy0 = 1.0 - f[1], fy1 = f[1];
        return (source[index[0]] * (fx0 * fy0) +
                source[index[1]] * (fx0 * fy1)) +
               (source[index[2]] * (fx1 * fy0) +
                source[index[3]] * (fx1 * fy1));
    } else {
        const double fx0 = 1.0 - f[0], fx1 = f[0];
        const double fy0 = 1.0 - f[1], fy1 = f[1];
        const double fz0 = 1.0 - f[2], fz1 = f[2];
        return (source[index[0]] * (fx0 * fy0 * fz0) +
                source[index[1]] * (fx0 * fy0 * fz1) +
                source[index[2]] * (fx0 * fy1 * fz0) +
                source[index[3]] * (fx0 * fy1 * fz1)) +
               (source[index[4]] * (fx1 * fy0 * fz0) +
                source[index[5]] * (fx1 * fy0 * fz1) +
                source[index[6]] * (fx1 * fy1 * fz0) +
                source[index[7]] * (fx1 * fy1 * fz1));
    }
}

template <int D>
void fraction_rows(i64 rows, const double* source, const i64* target,
                   const i64* slots, const double* fractions, double* result) {
    constexpr i64 C = i64(1) << D;
    i64 row = 0;
    for (; row + 4 <= rows; row += 4) {
        const double* f0 = fractions + row * D;
        const double* f1 = f0 + D;
        const double* f2 = f1 + D;
        const double* f3 = f2 + D;
        const i64* s0 = slots + row * C;
        const i64* s1 = s0 + C;
        const i64* s2 = s1 + C;
        const i64* s3 = s2 + C;
        const double v0 = fraction_value<D>(f0, s0, source);
        const double v1 = fraction_value<D>(f1, s1, source);
        const double v2 = fraction_value<D>(f2, s2, source);
        const double v3 = fraction_value<D>(f3, s3, source);
        result[target[row]] = v0;
        result[target[row + 1]] = v1;
        result[target[row + 2]] = v2;
        result[target[row + 3]] = v3;
    }
    for (; row < rows; ++row)
        result[target[row]] = fraction_value<D>(
            fractions + row * D, slots + row * C, source);
}

}  // namespace

extern "C" void fast_halo_apply(
    int64_t ndim, double* source, const int64_t* source_shape,
    int64_t* target, const int64_t* target_shape,
    int64_t* base, const int64_t* base_shape,
    double* fractions, const int64_t* fractions_shape,
    int64_t* strides, const int64_t* strides_shape,
    int64_t* slots, const int64_t* slots_shape,
    double* weights, const int64_t* weights_shape, int64_t columns,
    int64_t* copy_to, const int64_t* copy_to_shape,
    int64_t* copy_from, const int64_t* copy_from_shape, int64_t copy_count,
    int64_t compact, double* scratch, const int64_t* scratch_shape,
    double* result, const int64_t* result_shape) {
    (void)source_shape;
    (void)base_shape;
    (void)fractions_shape;
    (void)strides_shape;
    (void)slots_shape;
    (void)weights_shape;
    (void)copy_to_shape;
    (void)copy_from_shape;
    (void)scratch_shape;
    (void)result_shape;
    i64 i = 0;
    if (compact & 4) {
        for (; i + 4 <= copy_count; i += 4) {
            result[copy_to[i]] = result[copy_from[i]];
            result[copy_to[i + 1]] = result[copy_from[i + 1]];
            result[copy_to[i + 2]] = result[copy_from[i + 2]];
            result[copy_to[i + 3]] = result[copy_from[i + 3]];
        }
        for (; i < copy_count; ++i) result[copy_to[i]] = result[copy_from[i]];
    } else {
        for (; i + 4 <= copy_count; i += 4) {
            scratch[i] = result[copy_from[i]];
            scratch[i + 1] = result[copy_from[i + 1]];
            scratch[i + 2] = result[copy_from[i + 2]];
            scratch[i + 3] = result[copy_from[i + 3]];
        }
        for (; i < copy_count; ++i) scratch[i] = result[copy_from[i]];
        i = 0;
        for (; i + 4 <= copy_count; i += 4) {
            result[copy_to[i]] = scratch[i];
            result[copy_to[i + 1]] = scratch[i + 1];
            result[copy_to[i + 2]] = scratch[i + 2];
            result[copy_to[i + 3]] = scratch[i + 3];
        }
        for (; i < copy_count; ++i) result[copy_to[i]] = scratch[i];
    }
    const i64 rows = target_shape[0];
    const i64 mode = compact & 3;
    if (mode == 2) {
        if (ndim == 1)
            fraction_rows<1>(rows, source, target, slots, weights, result);
        else if (ndim == 2)
            fraction_rows<2>(rows, source, target, slots, weights, result);
        else
            fraction_rows<3>(rows, source, target, slots, weights, result);
        return;
    }
    if (mode) {
        if (ndim == 1)
            compact_rows<1>(rows, source, target, base, fractions, strides, result);
        else if (ndim == 2)
            compact_rows<2>(rows, source, target, base, fractions, strides, result);
        else
            compact_rows<3>(rows, source, target, base, fractions, strides, result);
        return;
    }
    if (rows > 0)
        row_rows(rows, columns, source, target, slots, weights, result);
}
