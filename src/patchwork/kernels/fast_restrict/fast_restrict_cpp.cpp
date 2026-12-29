// Direct single-rank restriction from fine patches onto coarse patches in place, along the
// plan of fast_restrict_plan.
//
// Where fine patches share a coarse node the last patch counts, in every version: the fine
// patches of a level are visited in their order and overwrite each other. With threads each
// takes a slab of coarse indices along the first axis and visits the patches in the same
// order, one level after the other, so the result is that of one thread.
//
// A point of the field has `components` values, one after the other; the plan counts points.
#include <algorithm>
#include <cstdint>

#include "patchwork/kernels/threads.hpp"

namespace {

using i64 = int64_t;

/* Fewest coarse points under one level worth waking the threads. */
constexpr i64 MIN_PARALLEL = 8192;

// A fine patch over a coarse one, as fast_restrict_plan writes it: the places of the first
// values in the field, the first coarse index along the first axis, the coarse points per
// axis, and the strides of the first two axes in the fine and in the coarse patch.
struct Pair {
    i64 fine, coarse, low, points[3], fsx, fsy, csx, csy;
};
static_assert(sizeof(Pair) == 10 * sizeof(i64));

// The fine patches of one level: their level, their pairs, the coarse indices along the first
// axis that they cover, and where the points before each of these start in `slabs`.
struct Group {
    i64 level, first, last, low, high, slab;
};
static_assert(sizeof(Group) == 6 * sizeof(i64));

// How many fine values a coarse one takes: one (nodes), 2 per axis (cells, ratio 2) or any.
enum class Samples { one, halves, any };

// The sum of the fine values at b: over nx, ny and nz where their number is not fixed.
// `one` is the step to the next point along the last axis.
template <int D, Samples S>
inline double sample(const double* __restrict__ fine, i64 b, i64 one, i64 fsx, i64 fsy,
                     i64 nx, i64 ny, i64 nz) {
    if constexpr (S == Samples::halves && D == 1) {
        return fine[b] + fine[b + one];
    } else if constexpr (S == Samples::halves && D == 2) {
        return fine[b] + fine[b + fsy] + fine[b + fsx] + fine[b + fsx + fsy];
    } else if constexpr (S == Samples::halves) {
        return fine[b] + fine[b + one] + fine[b + fsy] + fine[b + fsy + one] +
               fine[b + fsx] + fine[b + fsx + one] + fine[b + fsx + fsy] +
               fine[b + fsx + fsy + one];
    } else {
        double total = 0.0;
        for (i64 i = 0; i < nx; ++i)
            for (i64 j = 0; j < ny; ++j)
                for (i64 k = 0; k < nz; ++k) total += fine[b + i * fsx + j * fsy + k * one];
        return total;
    }
}

// One component of the coarse points of a pair whose first index lies in [low, high).
// Split: the field has several components; else the values of a row are contiguous.
template <int D, Samples S, bool Split>
inline void restrict_pair(const Pair& pair, double* data, i64 low, i64 high, i64 rx, i64 ry,
                          i64 rz, i64 nx, i64 ny, i64 nz, i64 components) {
    const i64 skip = std::max<i64>(0, low - pair.low);
    const i64 count = std::min(pair.points[0], high - pair.low) - skip;
    if (count <= 0) return;
    const double samples = double(nx * ny * nz);
    const i64 one = Split ? components : 1;
    const i64 r_last = D == 1 ? rx : (D == 2 ? ry : rz);
    const i64 fsx = pair.fsx * one, fsy = pair.fsy * one;
    const i64 csx = pair.csx * one, csy = pair.csy * one;
    const double* __restrict__ fine = data + pair.fine * one + skip * rx * fsx;
    double* __restrict__ coarse = data + pair.coarse * one + skip * csx;
    // rows along the last axis of the mesh, where the points lie one after the other
    const i64 planes = D >= 2 ? count : 1;
    const i64 rows = D >= 3 ? pair.points[1] : 1;
    const i64 points = D >= 2 ? pair.points[D - 1] : count;
    for (i64 x = 0; x < planes; ++x)
        for (i64 y = 0; y < rows; ++y) {
            const i64 b = x * rx * fsx + y * ry * fsy;
            double* __restrict__ to = coarse + x * csx + y * csy;
            if constexpr (S == Samples::one) {
                const double* from = fine + b;
#pragma GCC novector
                for (i64 i = 0; i < points; ++i, from += r_last * one) to[i * one] = *from;
            } else {
                const i64 step = (S == Samples::halves ? 2 : r_last) * one;
                for (i64 i = 0; i < points; ++i)
                    to[i * one] =
                        sample<D, S>(fine, b + i * step, one, fsx, fsy, nx, ny, nz) / samples;
            }
        }
}

template <int D, Samples S>
void restrict_group(const Pair* pairs, const Group& group, const i64* slabs, double* data,
                    i64 rx, i64 ry, i64 rz, i64 nx, i64 ny, i64 nz, i64 components) {
    const i64* before = slabs + group.slab;
    const i64* end = before + (group.high - group.low) + 1;
    const i64 work = end[-1];
    patchwork_threads::split(
        work, patchwork_threads::team(work * components, MIN_PARALLEL), [&](i64 first, i64 last) {
            // slabs of about as many points each
            const i64 from = group.low + (std::lower_bound(before, end, first) - before);
            const i64 to = group.low + (std::lower_bound(before, end, last) - before);
            for (i64 p = group.first; p < group.last; ++p)
                if (components == 1)
                    restrict_pair<D, S, false>(pairs[p], data, from, to, rx, ry, rz, nx, ny,
                                               nz, 1);
                else
                    for (i64 c = 0; c < components; ++c)
                        restrict_pair<D, S, true>(pairs[p], data + c, from, to, rx, ry, rz, nx,
                                                  ny, nz, components);
        });
}

template <int D>
void restrict_levels(const Pair* pairs, const Group* groups, i64 levels, const i64* slabs,
                     const i64* nodal, double* data, i64 only_fine_level, const i64* ratios,
                     i64 components) {
    for (i64 g = 0; g < levels; ++g) {
        const Group& group = groups[g];
        if (only_fine_level > 0 && group.level != only_fine_level) continue;
        const i64* r = ratios + 3 * group.level;
        const i64 rx = r[0];
        const i64 ry = D >= 2 ? r[1] : 1;
        const i64 rz = D >= 3 ? r[2] : 1;
        const i64 nx = nodal[0] ? 1 : rx;
        const i64 ny = D >= 2 && !nodal[1] ? ry : 1;
        const i64 nz = D >= 3 && !nodal[2] ? rz : 1;
        const i64 count = nx * ny * nz;
        const bool halves = count == (i64(1) << D) && rx == 2 &&
                            (D < 2 || ry == 2) && (D < 3 || rz == 2);
        if (count == 1)
            restrict_group<D, Samples::one>(pairs, group, slabs, data, rx, ry, rz, nx, ny, nz,
                                            components);
        else if (halves)
            restrict_group<D, Samples::halves>(pairs, group, slabs, data, rx, ry, rz, nx, ny,
                                               nz, components);
        else
            restrict_group<D, Samples::any>(pairs, group, slabs, data, rx, ry, rz, nx, ny, nz,
                                            components);
    }
}

}  // namespace

extern "C" void fast_restrict(
    int64_t ndim, int64_t* ratios, const int64_t* ratios_shape, int64_t* nodal,
    const int64_t* nodal_shape, int64_t* pairs, const int64_t* pairs_shape,
    int64_t* groups, const int64_t* groups_shape,
    int64_t* slabs, const int64_t* slabs_shape,
    double* data, const int64_t* data_shape, int64_t only_fine_level,
    int64_t components) {
    (void)ratios_shape;
    (void)nodal_shape;
    (void)pairs_shape;
    (void)slabs_shape;
    (void)data_shape;
    const i64 levels = groups_shape[0] / 6;
    const auto apply = ndim == 1   ? restrict_levels<1>
                       : ndim == 2 ? restrict_levels<2>
                                   : restrict_levels<3>;
    apply(reinterpret_cast<const Pair*>(pairs), reinterpret_cast<const Group*>(groups), levels,
          slabs, nodal, data, only_fine_level, ratios, components);
}
