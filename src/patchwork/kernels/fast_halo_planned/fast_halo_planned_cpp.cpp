// Fills halos along a plan of fast_halo_plan: rectangles of copies, then interpolation rows.
//
// Every point is written once and none that is written is read, so each thread takes an equal
// share of the values.
#include <algorithm>
#include <cstdint>

#include "patchwork/kernels/multiply_add.hpp"
#include "patchwork/kernels/threads.hpp"

namespace {

using i64 = int64_t;
using i32 = int32_t;
using patchwork_kernels::multiply_add;

/* Fewest copies and interpolation rows worth waking the threads. */
constexpr i64 MIN_PARALLEL = 16384;

// `runs` runs of `length` values at constant steps, and the values of the ones before it.
struct Rectangle {
    i32 to, from, runs, length, step_to, step_from, before;
};
static_assert(sizeof(Rectangle) == 7 * sizeof(i32));

template <int Length>
inline void short_runs(const Rectangle& one, double* values) {
    i64 to = one.to, from = one.from;
    for (i32 run = 0; run < one.runs; ++run, to += one.step_to, from += one.step_from)
        for (int k = 0; k < Length; ++k) values[to + k] = values[from + k];
}

void copy(const Rectangle* first, const Rectangle* last, double* values) {
    for (const Rectangle* one = first; one < last; ++one) {
        if (one->length == 1) {
            short_runs<1>(*one, values);
        } else if (one->length == 2) {
            short_runs<2>(*one, values);
        } else {
            for (i32 run = 0; run < one->runs; ++run) {
                double* __restrict__ to = values + one->to + i64(run) * one->step_to;
                const double* __restrict__ from = values + one->from + i64(run) * one->step_from;
                for (i32 k = 0; k < one->length; ++k) to[k] = from[k];
            }
        }
    }
}

// The rows of the groups first to last; Columns 0: `columns` of them.
template <int Columns>
void interpolate(i64 first, i64 last, i64 columns, const double* __restrict__ source,
                 const i32* __restrict__ stencils, const i32* __restrict__ offsets,
                 const i32* __restrict__ targets, const i32* __restrict__ kinds,
                 const double* __restrict__ table, double* result) {
    const i64 count = Columns ? Columns : columns;
    for (i64 group = first; group < last; ++group) {
        const i32* from = stencils + group * count;
        for (i32 row = offsets[group]; row < offsets[group + 1]; ++row) {
            const double* weight = table + kinds[row] * count;
            double total = 0.0;
            for (i64 k = 0; k < count; ++k) total = multiply_add(source[from[k]], weight[k], total);
            result[targets[row]] = total;
        }
    }
}

}  // namespace

extern "C" void fast_halo_planned(
    int32_t* rectangles, const int64_t* rectangles_shape,
    int32_t* stencils, const int64_t* stencils_shape,
    int32_t* offsets, const int64_t* offsets_shape,
    int32_t* targets, const int64_t* targets_shape,
    int32_t* kinds, const int64_t* kinds_shape,
    double* table, const int64_t* table_shape, int64_t columns,
    double* source, const int64_t* source_shape,
    double* result, const int64_t* result_shape) {
    (void)stencils_shape;
    (void)kinds_shape;
    (void)table_shape;
    (void)source_shape;
    (void)result_shape;
    const Rectangle* all = reinterpret_cast<const Rectangle*>(rectangles);
    const Rectangle* end = all + rectangles_shape[0] / 7;
    const i64 copies = end > all ? end[-1].before + i64(end[-1].runs) * end[-1].length : 0;
    const i64 rows = targets_shape[0], groups = offsets_shape[0] - 1;
    const int threads = patchwork_threads::team(copies + rows, MIN_PARALLEL);
    patchwork_threads::split(copies, threads, [&](i64 first, i64 last) {
        const auto at = [&](i64 value) {
            return std::lower_bound(all, end, value, [](const Rectangle& one, i64 before) {
                return one.before < before;
            });
        };
        copy(at(first), last == copies ? end : at(last), result);
    });
    patchwork_threads::split(rows, threads, [&](i64 first, i64 last) {
        const i64 from = std::lower_bound(offsets, offsets + groups, first) - offsets;
        const i64 to = std::lower_bound(offsets, offsets + groups, last) - offsets;
        const auto apply = columns == 8   ? interpolate<8>
                           : columns == 4 ? interpolate<4>
                           : columns == 2 ? interpolate<2>
                                          : interpolate<0>;
        apply(from, to, columns, source, stencils, offsets, targets, kinds, table, result);
    });
}
