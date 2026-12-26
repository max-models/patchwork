// Same-level halo copies between local cell-centred patches: plan and apply.
#include <algorithm>
#include <cmath>
#include <cstdint>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <vector>

#include "patchwork/kernels/threads.hpp"

namespace {

using i64 = int64_t;
constexpr int D3 = 3;

/* Fewest copied values worth waking the threads. */
constexpr i64 MIN_PARALLEL = 16384;

struct Box {
    i64 lo[D3];
    i64 hi[D3];
};

inline bool overlap(const Box& a, const Box& b, Box& out) {
    for (int k = 0; k < D3; ++k) {
        out.lo[k] = std::max(a.lo[k], b.lo[k]);
        out.hi[k] = std::min(a.hi[k], b.hi[k]);
        if (out.lo[k] >= out.hi[k]) return false;
    }
    return true;
}

struct Mesh {
    i64 ndim, width;
    const i64* levels;
    const i64* boxes;
    const i64* offsets;
    i64 count;

    Box own(i64 p) const {
        Box b;
        for (int k = 0; k < D3; ++k) {
            b.lo[k] = boxes[(p * D3 + k) * 2];
            b.hi[k] = boxes[(p * D3 + k) * 2 + 1];
        }
        return b;
    }

    Box storage(i64 p) const {
        Box b = own(p);
        for (int k = 0; k < (int)ndim; ++k) {
            b.lo[k] -= width;
            b.hi[k] += width;
        }
        return b;
    }
};

struct Grid {
    i64 lo[D3], size[D3];
    int nb[D3];
    int bin_count = 0;
    std::vector<int> offsets;
    std::vector<i64> entries;

    int index(i64 a, i64 b, i64 c) const {
        return (static_cast<int>(a) * nb[1] + static_cast<int>(b)) * nb[2] +
               static_cast<int>(c);
    }

    void clamp_bin(const i64* x, int* out) const {
        for (int k = 0; k < D3; ++k) {
            i64 v = (x[k] - lo[k]) / size[k];
            if (v < 0) v = 0;
            if (v >= nb[k]) v = nb[k] - 1;
            out[k] = static_cast<int>(v);
        }
    }

    void bin_range(const Box& b, int* low, int* high) const {
        clamp_bin(b.lo, low);
        clamp_bin(b.hi, high);
    }

    template <typename F>
    void each_bin(const int* low, const int* high, F&& visit) const {
        for (int a = low[0]; a <= high[0]; ++a)
            for (int b = low[1]; b <= high[1]; ++b)
                for (int c = low[2]; c <= high[2]; ++c)
                    visit(index(a, b, c));
    }

    void build(const Mesh& mesh, i64 count) {
        i64 mn[D3], mx[D3];
        for (int k = 0; k < D3; ++k) {
            mn[k] = boxes_first(mesh, count, k);
            mx[k] = mn[k] + 1;
        }
        i64 total = 0;
        for (i64 p = 0; p < count; ++p) {
            if (mesh.offsets[p] < 0) continue;
            ++total;
            const Box b = mesh.own(p);
            for (int k = 0; k < D3; ++k) {
                mn[k] = std::min(mn[k], b.lo[k]);
                mx[k] = std::max(mx[k], b.hi[k]);
            }
        }
        int side = static_cast<int>(std::cbrt(static_cast<double>(std::max<i64>(total, 1)))) + 1;
        if (side < 1) side = 1;
        for (int k = 0; k < D3; ++k) {
            lo[k] = mn[k];
            nb[k] = side;
            const i64 extent = std::max<i64>(1, mx[k] - mn[k]);
            size[k] = std::max<i64>(1, (extent + side - 1) / side);
        }
        bin_count = nb[0] * nb[1] * nb[2];
        std::vector<int> counts(static_cast<size_t>(bin_count), 0);
        for (i64 p = 0; p < count; ++p) {
            if (mesh.offsets[p] < 0) continue;
            const Box b = mesh.own(p);
            int low[D3], high[D3];
            bin_range(b, low, high);
            each_bin(low, high, [&](int cell) { ++counts[cell]; });
        }
        offsets.assign(static_cast<size_t>(bin_count + 1), 0);
        for (int cell = 0; cell < bin_count; ++cell)
            offsets[cell + 1] = offsets[cell] + counts[cell];
        entries.resize(static_cast<size_t>(offsets[bin_count]));
        std::vector<int> fill(static_cast<size_t>(bin_count), 0);
        for (int cell = 0; cell < bin_count; ++cell)
            fill[cell] = offsets[cell];
        for (i64 p = 0; p < count; ++p) {
            if (mesh.offsets[p] < 0) continue;
            const Box b = mesh.own(p);
            int low[D3], high[D3];
            bin_range(b, low, high);
            each_bin(low, high,
                     [&](int cell) { entries[fill[cell]++] = p; });
        }
    }

    static i64 boxes_first(const Mesh& mesh, i64 count, int axis) {
        i64 value = 0;
        bool found = false;
        for (i64 p = 0; p < count; ++p) {
            if (mesh.offsets[p] < 0) continue;
            const i64 v = mesh.boxes[(p * D3 + axis) * 2];
            if (!found || v < value) value = v;
            found = true;
        }
        return value;
    }
};

void build_plan(const Mesh& mesh, i64 capacity, i64* plan_dst,
                i64* plan_src, i64* plan_geom, i64* counts) {
    Grid grid;
    grid.build(mesh, mesh.count);
    std::vector<i64> candidates;
    std::vector<int> stamp(static_cast<size_t>(mesh.count), 0);
    int query = 0;
    i64 nrect = 0;
    for (i64 p = 0; p < mesh.count; ++p) {
        if (mesh.offsets[p] < 0) continue;
        const Box p_store = mesh.storage(p);
        const i64 level = mesh.levels[p];
        int low[D3], high[D3];
        grid.bin_range(p_store, low, high);
        candidates.clear();
        ++query;
        grid.each_bin(low, high, [&](int cell) {
            for (int e = grid.offsets[cell];
                 e < grid.offsets[cell + 1]; ++e) {
                const i64 q = grid.entries[e];
                if (stamp[q] == query) continue;
                stamp[q] = query;
                if (q != p && mesh.levels[q] == level) candidates.push_back(q);
            }
        });
        const i64 py = p_store.hi[1] - p_store.lo[1];
        const i64 pz = p_store.hi[2] - p_store.lo[2];
        for (i64 q : candidates) {
            const Box q_own = mesh.own(q);
            Box part;
            if (!overlap(p_store, q_own, part)) continue;
            const Box q_store = mesh.storage(q);
            const i64 qy = q_store.hi[1] - q_store.lo[1];
            const i64 qz = q_store.hi[2] - q_store.lo[2];
            if (nrect < capacity) {
                plan_dst[nrect] =
                    mesh.offsets[p] +
                    ((part.lo[0] - p_store.lo[0]) * py +
                     (part.lo[1] - p_store.lo[1])) *
                        pz +
                    (part.lo[2] - p_store.lo[2]);
                plan_src[nrect] =
                    mesh.offsets[q] +
                    ((part.lo[0] - q_store.lo[0]) * qy +
                     (part.lo[1] - q_store.lo[1])) *
                        qz +
                    (part.lo[2] - q_store.lo[2]);
                i64* g = plan_geom + nrect * 7;
                g[0] = part.hi[0] - part.lo[0];
                g[1] = part.hi[1] - part.lo[1];
                g[2] = part.hi[2] - part.lo[2];
                g[3] = pz;
                g[4] = py * pz;
                g[5] = qz;
                g[6] = qy * qz;
            }
            ++nrect;
        }
    }
    counts[0] = nrect;
}

inline void copy_run(double* __restrict dst, const double* __restrict src,
                     i64 run) {
    if (run == 1) {
        dst[0] = src[0];
        return;
    }
    i64 k = 0;
#if defined(__AVX2__)
    for (; k + 8 <= run; k += 8) {
        _mm256_storeu_pd(dst + k, _mm256_loadu_pd(src + k));
        _mm256_storeu_pd(dst + k + 4, _mm256_loadu_pd(src + k + 4));
    }
    for (; k + 4 <= run; k += 4)
        _mm256_storeu_pd(dst + k, _mm256_loadu_pd(src + k));
#endif
    for (; k < run; ++k) dst[k] = src[k];
}

void apply_plan(double* data, const i64* plan_dst, const i64* plan_src,
                const i64* plan_geom, i64 nrect) {
    constexpr i64 ahead = 4;
    for (i64 r = 0; r < nrect; ++r) {
        if (r + ahead < nrect) {
            __builtin_prefetch(data + plan_dst[r + ahead], 1, 1);
            __builtin_prefetch(data + plan_src[r + ahead], 0, 1);
        }
        const i64* g = plan_geom + r * 7;
        const i64 nx = g[0], ny = g[1], nz = g[2];
        const i64 dys = g[3], dxs = g[4], sys = g[5], sxs = g[6];
        i64 d = plan_dst[r];
        i64 s = plan_src[r];
        if (nz == 1) {
            for (i64 x = 0; x < nx; ++x) {
                i64 dd = d;
                i64 ss = s;
                i64 y = 0;
                for (; y + 4 <= ny; y += 4) {
                    if (y + 8 < ny) {
                        __builtin_prefetch(data + ss + 8 * sys, 0, 1);
                        __builtin_prefetch(data + dd + 8 * dys, 1, 1);
                    }
                    data[dd] = data[ss];
                    data[dd + dys] = data[ss + sys];
                    data[dd + 2 * dys] = data[ss + 2 * sys];
                    data[dd + 3 * dys] = data[ss + 3 * sys];
                    dd += 4 * dys;
                    ss += 4 * sys;
                }
                for (; y < ny; ++y) {
                    data[dd] = data[ss];
                    dd += dys;
                    ss += sys;
                }
                if (x + 1 < nx) {
                    __builtin_prefetch(data + s + sxs, 0, 1);
                    __builtin_prefetch(data + d + dxs, 1, 1);
                }
                d += dxs;
                s += sxs;
            }
            continue;
        }
        for (i64 x = 0; x < nx; ++x) {
            i64 dd = d;
            i64 ss = s;
            for (i64 y = 0; y < ny; ++y) {
                copy_run(data + dd, data + ss, nz);
                dd += dys;
                ss += sys;
            }
            d += dxs;
            s += sxs;
        }
    }
}

}  // namespace

extern "C" void fast_local_halo(
    int64_t mode, int64_t ndim, double* data, const int64_t* data_shape,
    int64_t* levels,
    const int64_t* levels_shape, int64_t* boxes, const int64_t* boxes_shape,
    int64_t width, int64_t* offsets, const int64_t* offsets_shape,
    int64_t* plan_dst, const int64_t* plan_dst_shape, int64_t* plan_src,
    const int64_t* plan_src_shape, int64_t* plan_geom,
    const int64_t* plan_geom_shape, int64_t* counts,
    const int64_t* counts_shape) {
    (void)data_shape;
    (void)boxes_shape;
    (void)offsets_shape;
    (void)plan_src_shape;
    (void)plan_geom_shape;
    (void)counts_shape;
    if (counts_shape[0] == 0) return;
    if (mode == 0) {
        Mesh mesh;
        mesh.ndim = ndim;
        mesh.width = width;
        mesh.levels = levels;
        mesh.boxes = boxes;
        mesh.offsets = offsets;
        mesh.count = levels_shape[0];
        build_plan(mesh, plan_dst_shape[0], plan_dst, plan_src, plan_geom,
                   counts);
        return;
    }
    // Each rectangle reads own cells and writes halo cells that no other one writes, so
    // the threads take contiguous shares of them, of about as many values each.
    const i64 rectangles = counts[0];
    if (patchwork_threads::team(1, 0) == 1) {
        apply_plan(data, plan_dst, plan_src, plan_geom, rectangles);
        return;
    }
    static thread_local std::vector<i64> before;
    before.resize(static_cast<size_t>(rectangles + 1));
    before[0] = 0;
    for (i64 r = 0; r < rectangles; ++r) {
        const i64* g = plan_geom + r * 7;
        before[r + 1] = before[r] + g[0] * g[1] * g[2];
    }
    const i64* values = before.data();
    const i64 total = values[rectangles];
    patchwork_threads::split(
        total, patchwork_threads::team(total, MIN_PARALLEL), [&](i64 first, i64 last) {
            const i64* end = values + rectangles;
            const i64 from = std::lower_bound(values, end, first) - values;
            const i64 to = last == total ? rectangles
                                         : std::lower_bound(values, end, last) - values;
            apply_plan(data, plan_dst + from, plan_src + from, plan_geom + from * 7,
                       to - from);
        });
}
