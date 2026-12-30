// Average cell-centred fine patches into local coarse cells or a send buffer.
//
// The fine patches of one level are split over the threads: patches of a level do not
// overlap, so each writes coarse cells, or a stretch of the send buffer, of its own. A
// cell has `components` values, one after the other, in the field and in the buffer.
// The refinement ratio is taken per level and per axis, and 1D, 2D and 3D hierarchies
// are handled by treating missing axes as one cell wide.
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

// One fine patch restricted into one coarse patch.
struct Work {
    i64 f_index, c_index;
    i64 offset_f, offset_c;
    i64 r[3], u[3], v[3];
    i64 fine_corner[3], coarse_corner[3];
    i64 fine_stride[3], coarse_stride[3];
    i64 rows;
    i64 remote_start;
    double inv;
    int ndim;
    bool local;
    bool fast2;
};

inline double block_sum(const double* p, i64 block) {
    switch (block) {
        case 1:
            return p[0];
        case 2:
            return p[0] + p[1];
        case 3:
            return p[0] + p[1] + p[2];
        case 4:
            return (p[0] + p[1]) + (p[2] + p[3]);
        case 6:
            return (p[0] + p[1] + p[2]) + (p[3] + p[4] + p[5]);
        case 8:
            return ((p[0] + p[1]) + (p[2] + p[3])) +
                   ((p[4] + p[5]) + (p[6] + p[7]));
        default: {
            double total = 0.0;
            for (i64 i = 0; i < block; ++i) total += p[i];
            return total;
        }
    }
}

inline void add_blocks(const double* in, double* out, i64 count, i64 block) {
    switch (block) {
        case 1:
            for (i64 j = 0; j < count; ++j) out[j] += in[j];
            return;
        case 2:
            for (i64 j = 0; j < count; ++j)
                out[j] += in[2 * j] + in[2 * j + 1];
            return;
        case 3:
            for (i64 j = 0; j < count; ++j)
                out[j] += in[3 * j] + in[3 * j + 1] + in[3 * j + 2];
            return;
        case 4:
            for (i64 j = 0; j < count; ++j)
                out[j] += (in[4 * j] + in[4 * j + 1]) +
                          (in[4 * j + 2] + in[4 * j + 3]);
            return;
        default:
            for (i64 j = 0; j < count; ++j)
                out[j] += block_sum(in + j * block, block);
            return;
    }
}

inline void store_blocks(const double* in, double* out, i64 count, i64 block,
                         double scale) {
    switch (block) {
        case 1:
            for (i64 j = 0; j < count; ++j) out[j] = in[j] * scale;
            return;
        case 2:
            for (i64 j = 0; j < count; ++j)
                out[j] = (in[2 * j] + in[2 * j + 1]) * scale;
            return;
        case 3:
            for (i64 j = 0; j < count; ++j)
                out[j] = (in[3 * j] + in[3 * j + 1] + in[3 * j + 2]) * scale;
            return;
        case 4:
            for (i64 j = 0; j < count; ++j)
                out[j] = ((in[4 * j] + in[4 * j + 1]) +
                          (in[4 * j + 2] + in[4 * j + 3])) *
                         scale;
            return;
        default:
            for (i64 j = 0; j < count; ++j)
                out[j] = block_sum(in + j * block, block) * scale;
            return;
    }
}

inline void scale_row(const double* in, double* out, i64 count, double scale) {
    for (i64 j = 0; j < count; ++j) out[j] = in[j] * scale;
}

template <bool Split>
void restrict_generic(const Work& w, const double* data, double* means,
                      i64 components) {
    const i64 one = Split ? components : 1;
    const double* fine = data + w.offset_f * one;
    const i64 r0 = w.r[0], r1 = w.r[1], r2 = w.r[2];
    const i64 fs0 = w.fine_stride[0] * one;
    const i64 cs0 = w.coarse_stride[0];
    const i64 cs1 = w.coarse_stride[1];
    const i64 cs2 = w.coarse_stride[2];
    const i64 base_dest = w.local ? w.offset_c : 0;
    const double inv = w.inv;
    i64 remote_row = w.remote_start;
    double* out = const_cast<double*>(data);
    if constexpr (!Split) {
        static thread_local std::vector<double> totals;
        if (w.ndim == 1) {
            const i64 n0 = w.v[0] - w.u[0];
            const double* in = fine + (w.u[0] * r0 - w.fine_corner[0]) * fs0;
            double* target;
            if (w.local) {
                target = out + base_dest +
                         (w.u[0] - w.coarse_corner[0]) * cs0;
            } else {
                target = means + remote_row;
                remote_row += n0;
            }
            store_blocks(in, target, n0, r0, inv);
            return;
        }
        if (w.ndim == 2) {
            const i64 n1 = w.v[1] - w.u[1];
            totals.resize(n1);
            const i64 b1 = w.u[1] * r1 - w.fine_corner[1];
            for (i64 y0 = w.u[0]; y0 < w.v[0]; ++y0) {
                const i64 b0 = y0 * r0 - w.fine_corner[0];
                const i64 d0 = y0 - w.coarse_corner[0];
                std::fill(totals.begin(), totals.end(), 0.0);
                const double* base = fine + b0 * fs0 + b1;
                for (i64 a0 = 0; a0 < r0; ++a0)
                    add_blocks(base + a0 * fs0, totals.data(), n1, r1);
                double* target;
                if (w.local) {
                    target = out + base_dest + d0 * cs0 +
                             (w.u[1] - w.coarse_corner[1]) * cs1;
                } else {
                    target = means + remote_row;
                    remote_row += n1;
                }
                scale_row(totals.data(), target, n1, inv);
            }
            return;
        }
        const i64 n2 = w.v[2] - w.u[2];
        const i64 fs1 = w.fine_stride[1];
        totals.resize(n2);
        const i64 b2 = w.u[2] * r2 - w.fine_corner[2];
        for (i64 y0 = w.u[0]; y0 < w.v[0]; ++y0) {
            const i64 b0 = y0 * r0 - w.fine_corner[0];
            const i64 d0 = y0 - w.coarse_corner[0];
            for (i64 y1 = w.u[1]; y1 < w.v[1]; ++y1) {
                const i64 b1 = y1 * r1 - w.fine_corner[1];
                const i64 d1 = y1 - w.coarse_corner[1];
                std::fill(totals.begin(), totals.end(), 0.0);
                const double* base = fine + b0 * fs0 + b1 * fs1 + b2;
                for (i64 a0 = 0; a0 < r0; ++a0) {
                    const double* p0 = base + a0 * fs0;
                    for (i64 a1 = 0; a1 < r1; ++a1)
                        add_blocks(p0 + a1 * fs1, totals.data(), n2, r2);
                }
                double* target;
                if (w.local) {
                    target = out + base_dest + d0 * cs0 + d1 * cs1 +
                             (w.u[2] - w.coarse_corner[2]) * cs2;
                } else {
                    target = means + remote_row;
                    remote_row += n2;
                }
                scale_row(totals.data(), target, n2, inv);
            }
        }
        return;
    }
    if (w.ndim == 1) {
        for (i64 y0 = w.u[0]; y0 < w.v[0]; ++y0) {
            const double* p = fine + (y0 * r0 - w.fine_corner[0]) * fs0;
            double total = 0.0;
            for (i64 a0 = 0; a0 < r0; ++a0) total += p[a0 * one];
            const double value = total * inv;
            if (w.local) {
                const i64 dest =
                    base_dest + (y0 - w.coarse_corner[0]) * cs0;
                out[dest * one] = value;
            } else {
                means[remote_row * one] = value;
                ++remote_row;
            }
        }
        return;
    }
    if (w.ndim == 2) {
        const i64 fs1 = one;
        for (i64 y0 = w.u[0]; y0 < w.v[0]; ++y0) {
            const i64 b0 = y0 * r0 - w.fine_corner[0];
            const i64 d0 = y0 - w.coarse_corner[0];
            for (i64 y1 = w.u[1]; y1 < w.v[1]; ++y1) {
                const i64 b1 = y1 * r1 - w.fine_corner[1];
                double total = 0.0;
                const double* base = fine + b0 * fs0 + b1 * fs1;
                for (i64 a0 = 0; a0 < r0; ++a0) {
                    const double* p0 = base + a0 * fs0;
                    for (i64 a1 = 0; a1 < r1; ++a1)
                        total += p0[a1 * one];
                }
                const double value = total * inv;
                if (w.local) {
                    const i64 d1 = y1 - w.coarse_corner[1];
                    const i64 dest = base_dest + d0 * cs0 + d1 * cs1;
                    out[dest * one] = value;
                } else {
                    means[remote_row * one] = value;
                    ++remote_row;
                }
            }
        }
        return;
    }
    const i64 fs1 = w.fine_stride[1] * one;
    for (i64 y0 = w.u[0]; y0 < w.v[0]; ++y0) {
        const i64 b0 = y0 * r0 - w.fine_corner[0];
        const i64 d0 = y0 - w.coarse_corner[0];
        for (i64 y1 = w.u[1]; y1 < w.v[1]; ++y1) {
            const i64 b1 = y1 * r1 - w.fine_corner[1];
            const i64 d1 = y1 - w.coarse_corner[1];
            for (i64 y2 = w.u[2]; y2 < w.v[2]; ++y2) {
                const i64 b2 = y2 * r2 - w.fine_corner[2];
                double total = 0.0;
                const double* base = fine + b0 * fs0 + b1 * fs1 + b2 * one;
                for (i64 a0 = 0; a0 < r0; ++a0) {
                    const double* p0 = base + a0 * fs0;
                    for (i64 a1 = 0; a1 < r1; ++a1) {
                        const double* p1 = p0 + a1 * fs1;
                        for (i64 a2 = 0; a2 < r2; ++a2)
                            total += p1[a2 * one];
                    }
                }
                const double value = total * inv;
                if (w.local) {
                    const i64 d2 = y2 - w.coarse_corner[2];
                    const i64 dest =
                        base_dest + d0 * cs0 + d1 * cs1 + d2 * cs2;
                    out[dest * one] = value;
                } else {
                    means[remote_row * one] = value;
                    ++remote_row;
                }
            }
        }
    }
}

template <bool Split>
void restrict_fast2(const Work& w, const double* data, double* means,
                    i64 components) {
    const i64 one = Split ? components : 1;
    const double* fine = data + w.offset_f * one;
    double* result = w.local ? const_cast<double*>(data) : means;
    const i64 base_dest = w.local ? w.offset_c : 0;
    i64 remote_row = w.remote_start;
    const i64 slo0 = w.fine_corner[0];
    const i64 slo1 = w.fine_corner[1];
    const i64 slo2 = w.fine_corner[2];
    const i64 c_lo0 = w.coarse_corner[0];
    const i64 c_lo1 = w.coarse_corner[1];
    const i64 c_lo2 = w.coarse_corner[2];
    const i64 sx = w.fine_stride[0] * one;
    const i64 sy = w.fine_stride[1] * one;
    const i64 c_sx = w.coarse_stride[0];
    const i64 c_sy = w.coarse_stride[1];
    const i64 c_sz = w.coarse_stride[2];
    constexpr double scale = 0.125;
    for (i64 y0 = w.u[0]; y0 < w.v[0]; ++y0) {
        const i64 x0 = 2 * y0 - slo0;
        for (i64 y1 = w.u[1]; y1 < w.v[1]; ++y1) {
            const i64 x1 = 2 * y1 - slo1;
            const double* p00 = fine + x0 * sx + x1 * sy;
            const double* p01 = p00 + sy;
            const double* p10 = p00 + sx;
            const double* p11 = p10 + sy;
            const i64 dest_base =
                base_dest + (y0 - c_lo0) * c_sx + (y1 - c_lo1) * c_sy;
            i64 y2 = w.u[2];
            for (; y2 + 4 <= w.v[2]; y2 += 4) {
                const i64 z = (2 * y2 - slo2) * one;
                const i64 dest = w.local
                                     ? dest_base + (y2 - c_lo2) * c_sz
                                     : remote_row;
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
                if (!w.local) remote_row += 4;
            }
            for (; y2 < w.v[2]; ++y2) {
                const i64 z0 = (2 * y2 - slo2) * one;
                double total = 0.0;
                total += p00[z0];
                total += p00[z0 + one];
                total += p01[z0];
                total += p01[z0 + one];
                total += p10[z0];
                total += p10[z0 + one];
                total += p11[z0];
                total += p11[z0 + one];
                if (w.local) {
                    const i64 base =
                        dest_base + (y2 - c_lo2) * c_sz;
                    result[base * one] = total * scale;
                } else {
                    result[remote_row * one] = total * scale;
                    ++remote_row;
                }
            }
        }
    }
}

template <bool Split>
void restrict_range(const Work* work, i64 begin, i64 end, const double* data,
                    double* means, i64 components) {
    for (i64 index = begin; index < end; ++index) {
        const Work& w = work[index];
        if (w.fast2)
            restrict_fast2<Split>(w, data, means, components);
        else
            restrict_generic<Split>(w, data, means, components);
    }
}

void restrict_components(const Work* work, i64 begin, i64 end,
                         const double* data, double* means, i64 components) {
    if (components == 1)
        restrict_range<false>(work, begin, end, data, means, 1);
    else
        for (i64 c = 0; c < components; ++c)
            restrict_range<true>(work, begin, end, data + c, means + c,
                                 components);
}

}  // namespace

extern "C" void fast_restrict_means(
    int64_t ndim, int64_t* levels, const int64_t* levels_shape, int64_t* boxes,
    const int64_t* boxes_shape, int64_t* ratios, const int64_t* ratios_shape,
    int64_t fine_level, int64_t width, int64_t* offsets,
    const int64_t* offsets_shape, double* data, const int64_t* data_shape,
    double* means, const int64_t* means_shape, int64_t components) {
    (void)boxes_shape;
    (void)offsets_shape;
    (void)data_shape;
    (void)means_shape;
    if (ndim < 1 || ndim > 3 || fine_level < 1 ||
        fine_level >= ratios_shape[0])
        return;
    const i64 count = levels_shape[0];
    const i64 coarse_level = fine_level - 1;
    const i64 r[3] = {ratios[3 * fine_level], ratios[3 * fine_level + 1],
                      ratios[3 * fine_level + 2]};
    std::vector<i64> candidates;
    candidates.reserve(count);
    for (i64 c = 0; c < count; ++c)
        if (levels[c] == coarse_level) candidates.push_back(c);

    static thread_local std::vector<Work> work;
    work.clear();
    work.reserve(count);
    i64 remote_total = 0;
    for (i64 f = count - 1; f >= 0; --f) {
        if (levels[f] != fine_level || offsets[f] < 0) continue;
        const i64* b = boxes + f * 6;
        i64 u[3], v[3];
        bool aligned = true;
        for (int k = 0; k < 3; ++k) {
            const i64 lo = b[2 * k], hi = b[2 * k + 1];
            if (lo % r[k] || hi % r[k]) {
                aligned = false;
                break;
            }
            u[k] = lo / r[k];
            v[k] = hi / r[k];
        }
        if (!aligned) continue;
        i64 c = -1;
        for (i64 candidate : candidates) {
            const i64* cb = boxes + candidate * 6;
            if (cb[0] <= u[0] && v[0] <= cb[1] && cb[2] <= u[1] &&
                v[1] <= cb[3] && cb[4] <= u[2] && v[2] <= cb[5]) {
                c = candidate;
                break;
            }
        }
        if (c < 0) continue;
        Work item;
        item.f_index = f;
        item.c_index = c;
        item.offset_f = offsets[f];
        item.offset_c = offsets[c];
        i64 fine_ext[3], coarse_ext[3];
        const i64* cb = boxes + c * 6;
        for (int k = 0; k < 3; ++k) {
            const i64 hw = k < (int)ndim ? width : 0;
            item.r[k] = r[k];
            item.u[k] = u[k];
            item.v[k] = v[k];
            item.fine_corner[k] = b[2 * k] - hw;
            fine_ext[k] = (b[2 * k + 1] - b[2 * k]) + 2 * hw;
            item.coarse_corner[k] = cb[2 * k] - hw;
            coarse_ext[k] = (cb[2 * k + 1] - cb[2 * k]) + 2 * hw;
        }
        item.fine_stride[2] = 1;
        item.fine_stride[1] = fine_ext[2];
        item.fine_stride[0] = fine_ext[1] * item.fine_stride[1];
        item.coarse_stride[2] = 1;
        item.coarse_stride[1] = coarse_ext[2];
        item.coarse_stride[0] = coarse_ext[1] * item.coarse_stride[1];
        item.rows = (v[0] - u[0]) * (v[1] - u[1]) * (v[2] - u[2]);
        item.local = offsets[c] >= 0;
        item.remote_start = remote_total;
        if (!item.local) remote_total += item.rows;
        item.inv = 1.0 / static_cast<double>(r[0] * r[1] * r[2]);
        item.ndim = static_cast<int>(ndim);
        item.fast2 = ndim == 3 && r[0] == 2 && r[1] == 2 && r[2] == 2;
        work.push_back(item);
    }
    const i64 items = static_cast<i64>(work.size());
    if (items == 0) return;
    if (patchwork_threads::team(1, 0) == 1) {
        restrict_components(work.data(), 0, items, data, means, components);
        return;
    }
    static thread_local std::vector<i64> cells;
    cells.assign(items + 1, 0);
    for (i64 k = 0; k < items; ++k)
        cells[k + 1] = cells[k] + work[k].rows;
    const i64 total = cells[items];
    if (total <= 0) return;
    const Work* work_data = work.data();
    const i64* cell_data = cells.data();
    patchwork_threads::split(
        total, patchwork_threads::team(total * components, MIN_PARALLEL),
        [&](i64 first, i64 last) {
            const i64 begin =
                std::lower_bound(cell_data, cell_data + items + 1, first) -
                cell_data;
            const i64 end =
                last == total
                    ? items
                    : std::lower_bound(cell_data, cell_data + items + 1, last) -
                          cell_data;
            restrict_components(work_data, begin, end, data, means, components);
        });
}
