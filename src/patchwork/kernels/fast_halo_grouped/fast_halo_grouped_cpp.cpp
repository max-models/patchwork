// Apply cell-centred bilinear interpolation rows that share a coarse stencil.
//
// The groups are split over the threads: every target is written once and read by no group.
#include <cstdint>

#include "patchwork/kernels/threads.hpp"
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

using i64 = int64_t;

/* Fewest targets worth waking the threads. */
constexpr i64 MIN_PARALLEL = 16384;

template <int D>
void grouped_rows(const double* source, const int32_t* group_slots,
                  const int32_t* group_offsets, const int32_t* member_target,
                  const int32_t* member_mask, double* result, i64 groups) {
    static_assert(D == 2 || D == 3);
    constexpr i64 C = i64(1) << D;
    static constexpr double W2[4][4] = {
        {0.5625, 0.1875, 0.1875, 0.0625},
        {0.1875, 0.5625, 0.0625, 0.1875},
        {0.1875, 0.0625, 0.5625, 0.1875},
        {0.0625, 0.1875, 0.1875, 0.5625},
    };
    static constexpr double W3[8][8] = {
        {0.421875, 0.140625, 0.140625, 0.046875, 0.140625, 0.046875, 0.046875,
         0.015625},
        {0.140625, 0.421875, 0.046875, 0.140625, 0.046875, 0.140625, 0.015625,
         0.046875},
        {0.140625, 0.046875, 0.421875, 0.140625, 0.046875, 0.015625, 0.140625,
         0.046875},
        {0.046875, 0.140625, 0.140625, 0.421875, 0.015625, 0.046875, 0.046875,
         0.140625},
        {0.140625, 0.046875, 0.046875, 0.015625, 0.421875, 0.140625, 0.140625,
         0.046875},
        {0.046875, 0.140625, 0.015625, 0.046875, 0.140625, 0.421875, 0.046875,
         0.140625},
        {0.046875, 0.015625, 0.140625, 0.046875, 0.140625, 0.046875, 0.421875,
         0.140625},
        {0.015625, 0.046875, 0.046875, 0.140625, 0.046875, 0.140625, 0.140625,
         0.421875},
    };
    for (i64 g = 0; g < groups; ++g) {
        const int32_t* idx = group_slots + g * C;
        double v[C];
        for (i64 c = 0; c < C; ++c) v[c] = source[idx[c]];
        const int32_t first = group_offsets[g];
        const int32_t last = group_offsets[g + 1];
        for (int32_t m = first; m < last; ++m) {
            if (m + 4 < last)
                __builtin_prefetch(result + member_target[m + 4], 1, 1);
            const int mask = member_mask[m];
            double total;
            if constexpr (D == 2) {
                const double* w = W2[mask];
                total = (v[0] * w[0] + v[1] * w[1]) +
                        (v[2] * w[2] + v[3] * w[3]);
            } else {
                const double* w = W3[mask];
#if defined(__AVX2__)
                const __m256d va = _mm256_loadu_pd(v);
                const __m256d vb = _mm256_loadu_pd(v + 4);
                const __m256d wa = _mm256_loadu_pd(w);
                const __m256d wb = _mm256_loadu_pd(w + 4);
                const __m256d sum = _mm256_add_pd(
                    _mm256_mul_pd(va, wa), _mm256_mul_pd(vb, wb));
                __m256d high = _mm256_permute2f128_pd(sum, sum, 0x01);
                __m256d lo = _mm256_add_pd(sum, high);
                lo = _mm256_hadd_pd(lo, lo);
                total = _mm256_cvtsd_f64(lo);
#else
                const double a =
                    (v[0] * w[0] + v[1] * w[1]) +
                    (v[2] * w[2] + v[3] * w[3]);
                const double b =
                    (v[4] * w[4] + v[5] * w[5]) +
                    (v[6] * w[6] + v[7] * w[7]);
                total = a + b;
#endif
            }
            result[member_target[m]] = total;
        }
    }
}

}  // namespace

extern "C" void fast_halo_grouped(
    int64_t ndim, double* source, const int64_t* source_shape,
    int32_t* group_slots, const int64_t* group_slots_shape,
    int32_t* group_offsets, const int64_t* group_offsets_shape,
    int32_t* member_target, const int64_t* member_target_shape,
    int32_t* member_mask, const int64_t* member_mask_shape, double* result,
    const int64_t* result_shape) {
    (void)source_shape;
    (void)group_slots_shape;
    (void)member_mask_shape;
    (void)result_shape;
    const i64 groups = group_offsets_shape[0] > 0 ? group_offsets_shape[0] - 1 : 0;
    patchwork_threads::split(
        groups, patchwork_threads::team(member_target_shape[0], MIN_PARALLEL),
        [&](i64 first, i64 last) {
            const i64 count = last - first;
            const int32_t* slots = group_slots + (first << ndim);
            if (ndim == 2)
                grouped_rows<2>(source, slots, group_offsets + first, member_target,
                                member_mask, result, count);
            else if (ndim == 3)
                grouped_rows<3>(source, slots, group_offsets + first, member_target,
                                member_mask, result, count);
        });
}
