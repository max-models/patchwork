// Apply one halo schedule: same-level copies and interpolation into a flat field.
//
// The three stages (gather, scatter, interpolate) each run on all threads once the rows and
// copies are worth it. No interpolation row reads a point that a copy or another row writes,
// and each writes a point of its own. The copies of a nodal field write a shared node once
// per patch that holds it, and the last one counts: their scatter is shared out by target, so
// that one thread writes all copies of a point, in their order.
#include <cstdint>

#include "patchwork/kernels/multiply_add.hpp"
#include "patchwork/kernels/threads.hpp"

namespace {

using i64 = int64_t;
using patchwork_kernels::multiply_add;

/* Fewest copies and interpolation rows worth waking the threads. */
constexpr i64 MIN_PARALLEL = 16384;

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
            t0 = multiply_add(source[i0[k]], w0[k], t0);
            t1 = multiply_add(source[i1[k]], w1[k], t1);
            t2 = multiply_add(source[i2[k]], w2[k], t2);
            t3 = multiply_add(source[i3[k]], w3[k], t3);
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
        for (i64 k = 0; k < C; ++k) total = multiply_add(source[index[k]], weight[k], total);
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
            t0 = multiply_add(source[i0[k]], w0[k], t0);
            t1 = multiply_add(source[i1[k]], w1[k], t1);
            t2 = multiply_add(source[i2[k]], w2[k], t2);
            t3 = multiply_add(source[i3[k]], w3[k], t3);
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
            total = multiply_add(source[index[k]], weight[k], total);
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

// result[copy_to[i]] = result[copy_from[i]] for copies that read no point another writes.
void copy_rows(i64 first, i64 last, double* result, const i64* copy_from,
               const i64* copy_to) {
    i64 i = first;
    for (; i + 4 <= last; i += 4) {
        result[copy_to[i]] = result[copy_from[i]];
        result[copy_to[i + 1]] = result[copy_from[i + 1]];
        result[copy_to[i + 2]] = result[copy_from[i + 2]];
        result[copy_to[i + 3]] = result[copy_from[i + 3]];
    }
    for (; i < last; ++i) result[copy_to[i]] = result[copy_from[i]];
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
    const i64 rows = target_shape[0];
    const int threads = patchwork_threads::team(copy_count + rows, MIN_PARALLEL);
    const bool cells = compact & 4;
    if (cells) {
        patchwork_threads::split(copy_count, threads, [&](i64 first, i64 last) {
            copy_rows(first, last, result, copy_from, copy_to);
        });
    } else {
        patchwork_threads::split(copy_count, threads, [&](i64 first, i64 last) {
            for (i64 i = first; i < last; ++i) scratch[i] = result[copy_from[i]];
        });
        // Copies may share a target, and the last one counts: each thread writes the
        // targets in its own part of the result, in their order.
        const i64 size = result_shape[0];
        patchwork_threads::split(threads, threads, [&](i64 begin, i64 end) {
            const i64 low = size * begin / threads, high = size * end / threads;
            if (begin == 0 && end == threads) {
                for (i64 i = 0; i < copy_count; ++i) result[copy_to[i]] = scratch[i];
                return;
            }
            for (i64 i = 0; i < copy_count; ++i)
                if (copy_to[i] >= low && copy_to[i] < high)
                    result[copy_to[i]] = scratch[i];
        });
    }
    const i64 mode = compact & 3;
    const i64 corners = i64(1) << ndim;
    patchwork_threads::split(rows, threads, [&](i64 first, i64 last) {
        const i64 count = last - first;
        const i64* to = target + first;
        if (mode == 2) {
            const i64* from = slots + first * corners;
            const double* f = weights + first * ndim;
            if (ndim == 1) fraction_rows<1>(count, source, to, from, f, result);
            else if (ndim == 2) fraction_rows<2>(count, source, to, from, f, result);
            else fraction_rows<3>(count, source, to, from, f, result);
        } else if (mode) {
            const i64* from = base + first;
            const double* f = fractions + first * ndim;
            if (ndim == 1) compact_rows<1>(count, source, to, from, f, strides, result);
            else if (ndim == 2) compact_rows<2>(count, source, to, from, f, strides, result);
            else compact_rows<3>(count, source, to, from, f, strides, result);
        } else {
            row_rows(count, columns, source, to, slots + first * columns,
                     weights + first * columns, result);
        }
    });
}
