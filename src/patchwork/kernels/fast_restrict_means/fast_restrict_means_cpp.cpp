// Average cell-centred fine patches into local coarse cells or a send buffer.
//
// The fine patches are split over the threads: patches of a level do not overlap, so each
// writes coarse cells, or a stretch of the send buffer, of its own. A cell has `components`
// values, one after the other, in the field and in the buffer.
#include <algorithm>
#include <cstdint>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "patchwork/kernels/threads.hpp"

namespace {

using i64 = int64_t;

/* Fewest coarse cells worth waking the threads. */
constexpr i64 MIN_PARALLEL = 8192;

#if defined(__AVX2__)
template <bool Split>
inline __m256d load4(const double* from, i64 one) {
    if constexpr (Split)
        return _mm256_set_pd(from[3 * one], from[2 * one], from[one], from[0]);
    else
        return _mm256_loadu_pd(from);
}

template <bool Split>
inline void store4(double* to, __m256d values, i64 one) {
    if constexpr (Split) {
        alignas(32) double four[4];
        _mm256_store_pd(four, values);
        for (int k = 0; k < 4; ++k) to[k * one] = four[k];
    } else {
        _mm256_storeu_pd(to, values);
    }
}
#endif

inline bool inside(const i64* inner, const i64* outer) {
    for (int k = 0; k < 3; ++k)
        if (inner[2 * k] < outer[2 * k] || inner[2 * k + 1] > outer[2 * k + 1])
            return false;
    return true;
}

// The coarse box a fine patch lies in (the first that holds it), or -1.
i64 coarse_of(i64 count, const i64* levels, const i64* boxes, const i64* b) {
    for (i64 c = 0; c < count; ++c) {
        if (levels[c] != 0) continue;
        const i64* cb = boxes + c * 6;
        if (b[0] / 2 >= cb[0] && b[1] / 2 <= cb[1] && b[2] / 2 >= cb[2] &&
            b[3] / 2 <= cb[3] && b[4] / 2 >= cb[4] && b[5] / 2 <= cb[5])
            return c;
    }
    return -1;
}

// The means of the fine patches in (after, from], from the last to the first; the first
// one that goes into the send buffer starts at `remote_row`. Split: one component of several,
// at a step of `components`; else the values are contiguous.
template <bool Split>
void restrict_ratio2_3d(i64 from, i64 after, i64 remote_row, i64 count,
                        const i64* levels, const i64* boxes, i64 width,
                        const i64* offsets, const double* data, double* means,
                        i64 components) {
    const i64 one = Split ? components : 1;
    constexpr double scale = 0.125;
    for (i64 f = from; f > after; --f) {
        if (levels[f] == 0 || offsets[f] < 0) continue;
        const i64* b = boxes + f * 6;
        const i64 lo0 = b[0], hi0 = b[1];
        const i64 lo1 = b[2], hi1 = b[3];
        const i64 lo2 = b[4], hi2 = b[5];
        const i64 ey = hi1 - lo1 + 2 * width;
        const i64 ez = hi2 - lo2 + 2 * width;
        const i64 slo0 = lo0 - width, slo1 = lo1 - width, slo2 = lo2 - width;
        const double* fine = data + offsets[f] * one;
        const i64 u0 = lo0 / 2, u1 = lo1 / 2, u2 = lo2 / 2;
        const i64 v0 = hi0 / 2, v1 = hi1 / 2, v2 = hi2 / 2;
        const i64 sy = ez * one;
        const i64 sx = ey * sy;
        const i64 coarse = coarse_of(count, levels, boxes, b);
        if (coarse < 0) continue;
        const i64* cb = boxes + coarse * 6;
        const i64 c_lo0 = cb[0] - width, c_lo1 = cb[2] - width,
                  c_lo2 = cb[4] - width;
        const i64 c_ey = cb[3] - cb[2] + 2 * width;
        const i64 c_ez = cb[5] - cb[4] + 2 * width;
        const bool local = offsets[coarse] >= 0;
        double* result = local ? const_cast<double*>(data) : means;
        const i64 off = local ? offsets[coarse] : 0;
        for (i64 y0 = u0; y0 < v0; ++y0) {
            const i64 x0 = 2 * y0 - slo0;
            for (i64 y1 = u1; y1 < v1; ++y1) {
                const i64 x1 = 2 * y1 - slo1;
                const double* p00 = fine + x0 * sx + x1 * sy;
                const double* p01 = p00 + sy;
                const double* p10 = p00 + sx;
                const double* p11 = p10 + sy;
                const i64 zbase = 2 * u2 - slo2;
                i64 y2 = u2;
                for (; y2 + 4 <= v2; y2 += 4) {
                    const i64 z = (zbase + 2 * (y2 - u2)) * one;
                    i64 dest = 0;
                    if (local) {
                        dest = off + ((y0 - c_lo0) * c_ey + (y1 - c_lo1)) * c_ez +
                               (y2 - c_lo2);
                    } else {
                        dest = remote_row;
                    }
#if defined(__AVX2__)
                    __m256d s0 = _mm256_add_pd(
                        _mm256_add_pd(load4<Split>(p00 + z, one),
                                      load4<Split>(p01 + z, one)),
                        _mm256_add_pd(load4<Split>(p10 + z, one),
                                      load4<Split>(p11 + z, one)));
                    __m256d s1 = _mm256_add_pd(
                        _mm256_add_pd(load4<Split>(p00 + z + 4 * one, one),
                                      load4<Split>(p01 + z + 4 * one, one)),
                        _mm256_add_pd(load4<Split>(p10 + z + 4 * one, one),
                                      load4<Split>(p11 + z + 4 * one, one)));
                    __m256d p = _mm256_mul_pd(
                        _mm256_permute4x64_pd(_mm256_hadd_pd(s0, s1), 0xD8),
                        _mm256_set1_pd(scale));
                    store4<Split>(result + dest * one, p, one);
#else
                    double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;
                    t0 += p00[z]; t0 += p00[z + one];
                    t1 += p00[z + 2 * one]; t1 += p00[z + 3 * one];
                    t2 += p00[z + 4 * one]; t2 += p00[z + 5 * one];
                    t3 += p00[z + 6 * one]; t3 += p00[z + 7 * one];
                    t0 += p01[z]; t0 += p01[z + one];
                    t1 += p01[z + 2 * one]; t1 += p01[z + 3 * one];
                    t2 += p01[z + 4 * one]; t2 += p01[z + 5 * one];
                    t3 += p01[z + 6 * one]; t3 += p01[z + 7 * one];
                    t0 += p10[z]; t0 += p10[z + one];
                    t1 += p10[z + 2 * one]; t1 += p10[z + 3 * one];
                    t2 += p10[z + 4 * one]; t2 += p10[z + 5 * one];
                    t3 += p10[z + 6 * one]; t3 += p10[z + 7 * one];
                    t0 += p11[z]; t0 += p11[z + one];
                    t1 += p11[z + 2 * one]; t1 += p11[z + 3 * one];
                    t2 += p11[z + 4 * one]; t2 += p11[z + 5 * one];
                    t3 += p11[z + 6 * one]; t3 += p11[z + 7 * one];
                    result[dest * one] = t0 * scale;
                    result[(dest + 1) * one] = t1 * scale;
                    result[(dest + 2) * one] = t2 * scale;
                    result[(dest + 3) * one] = t3 * scale;
#endif
                    if (!local) remote_row += 4;
                }
                for (; y2 < v2; ++y2) {
                    const i64 z0 = (zbase + 2 * (y2 - u2)) * one;
                    double total = 0.0;
                    total += p00[z0];
                    total += p00[z0 + one];
                    total += p01[z0];
                    total += p01[z0 + one];
                    total += p10[z0];
                    total += p10[z0 + one];
                    total += p11[z0];
                    total += p11[z0 + one];
                    if (local) {
                        const i64 base =
                            off + ((y0 - c_lo0) * c_ey + (y1 - c_lo1)) * c_ez +
                            (y2 - c_lo2);
                        result[base * one] = total * scale;
                    } else {
                        means[remote_row++ * one] = total * scale;
                    }
                }
            }
        }
    }
}

// Every component of the means of the fine patches in (after, from].
void restrict_components(i64 from, i64 after, i64 remote_row, i64 count, const i64* levels,
                         const i64* boxes, i64 width, const i64* offsets, const double* data,
                         double* means, i64 components) {
    if (components == 1)
        return restrict_ratio2_3d<false>(from, after, remote_row, count, levels, boxes, width,
                                         offsets, data, means, 1);
    for (i64 c = 0; c < components; ++c)
        restrict_ratio2_3d<true>(from, after, remote_row, count, levels, boxes, width, offsets,
                                 data + c, means + c, components);
}

}  // namespace

extern "C" void fast_restrict_means(
    int64_t ndim, int64_t* levels, const int64_t* levels_shape, int64_t* boxes,
    const int64_t* boxes_shape, int64_t ratio, int64_t width, int64_t* offsets,
    const int64_t* offsets_shape, double* data, const int64_t* data_shape,
    double* means, const int64_t* means_shape, int64_t components) {
    (void)boxes_shape;
    (void)offsets_shape;
    (void)data_shape;
    (void)means_shape;
    if (ndim != 3 || ratio != 2) return;
    const i64 count = levels_shape[0];
    if (patchwork_threads::team(1, 0) == 1) {
        restrict_components(count - 1, -1, 0, count, levels, boxes, width, offsets, data,
                            means, components);
        return;
    }
    // cells[k], remote[k]: the coarse cells and the send rows of the patches before the
    // k-th in the order of the loop, the last patch first
    static thread_local std::vector<i64> cells_of, remote_of;
    cells_of.assign(count + 1, 0);
    remote_of.assign(count + 1, 0);
    for (i64 k = 0; k < count; ++k) {
        const i64 f = count - 1 - k;
        const i64* b = boxes + f * 6;
        i64 rows = 0, sent = 0;
        if (levels[f] != 0 && offsets[f] >= 0) {
            const i64 coarse = coarse_of(count, levels, boxes, b);
            if (coarse >= 0) {
                rows = (b[1] / 2 - b[0] / 2) * (b[3] / 2 - b[2] / 2) *
                       (b[5] / 2 - b[4] / 2);
                if (offsets[coarse] < 0) sent = rows;
            }
        }
        cells_of[k + 1] = cells_of[k] + rows;
        remote_of[k + 1] = remote_of[k] + sent;
    }
    const i64* cells = cells_of.data();
    const i64* remote = remote_of.data();
    const i64 total = cells[count];
    patchwork_threads::split(
        total, patchwork_threads::team(total * components, MIN_PARALLEL), [&](i64 first, i64 last) {
            const i64* end = cells + count;
            const i64 from = std::lower_bound(cells, end, first) - cells;
            const i64 to =
                last == total ? count : std::lower_bound(cells, end, last) - cells;
            restrict_components(count - 1 - from, count - 1 - to, remote[from], count,
                                levels, boxes, width, offsets, data, means, components);
        });
}
