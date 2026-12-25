// Copy same-level cell-centred halo cells between local patches, row by row.
#include <algorithm>
#include <cmath>
#include <cstdint>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <vector>

namespace {

using i64 = int64_t;
constexpr int D3 = 3;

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
    double* data;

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

inline void copy_run(double* __restrict dst, const double* __restrict src,
                     i64 run) {
    if (run == 1) {
        dst[0] = src[0];
        return;
    }
    i64 k = 0;
#if defined(__AVX2__)
    for (; k + 4 <= run; k += 4)
        _mm256_storeu_pd(dst + k, _mm256_loadu_pd(src + k));
#endif
    for (; k < run; ++k) dst[k] = src[k];
}

void copy_leveled(Mesh& mesh, i64 p, i64 q, const Box& target,
                  const Box& source) {
    (void)source;
    const Box p_store = mesh.storage(p);
    const Box q_store = mesh.storage(q);
    const i64 p_off = mesh.offsets[p];
    const i64 q_off = mesh.offsets[q];
    if (mesh.ndim == 1) {
        const i64 run = target.hi[0] - target.lo[0];
        const i64 t0 = p_off + (target.lo[0] - p_store.lo[0]);
        const i64 s0 = q_off + (target.lo[0] - q_store.lo[0]);
        copy_run(mesh.data + t0, mesh.data + s0, run);
        return;
    }
    if (mesh.ndim == 2) {
        const i64 py = p_store.hi[1] - p_store.lo[1];
        const i64 qy = q_store.hi[1] - q_store.lo[1];
        const i64 run = target.hi[1] - target.lo[1];
        const i64 t_base =
            p_off + (target.lo[0] - p_store.lo[0]) * py +
            (target.lo[1] - p_store.lo[1]);
        const i64 s_base =
            q_off + (target.lo[0] - q_store.lo[0]) * qy +
            (target.lo[1] - q_store.lo[1]);
        for (i64 x = 0; x < target.hi[0] - target.lo[0]; ++x)
            copy_run(mesh.data + t_base + x * py,
                     mesh.data + s_base + x * qy, run);
        return;
    }
    const i64 py = p_store.hi[1] - p_store.lo[1];
    const i64 pz = p_store.hi[2] - p_store.lo[2];
    const i64 qy = q_store.hi[1] - q_store.lo[1];
    const i64 qz = q_store.hi[2] - q_store.lo[2];
    const i64 run = target.hi[2] - target.lo[2];
    const i64 t_base =
        p_off + ((target.lo[0] - p_store.lo[0]) * py +
                 (target.lo[1] - p_store.lo[1])) *
                    pz +
        (target.lo[2] - p_store.lo[2]);
    const i64 s_base =
        q_off + ((target.lo[0] - q_store.lo[0]) * qy +
                 (target.lo[1] - q_store.lo[1])) *
                    qz +
        (target.lo[2] - q_store.lo[2]);
    const i64 nx = target.hi[0] - target.lo[0];
    const i64 ny = target.hi[1] - target.lo[1];
    for (i64 x = 0; x < nx; ++x) {
        i64 t_x = t_base + x * py * pz;
        i64 s_x = s_base + x * qy * qz;
        for (i64 y = 0; y < ny; ++y) {
            if (y + 3 < ny) {
                __builtin_prefetch(mesh.data + t_x + 3 * pz, 1, 2);
                __builtin_prefetch(mesh.data + s_x + 3 * qz, 0, 2);
            }
            copy_run(mesh.data + t_x, mesh.data + s_x, run);
            t_x += pz;
            s_x += qz;
        }
    }
}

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

}  // namespace

extern "C" void fast_local_halo(
    int64_t ndim, int64_t* levels, const int64_t* levels_shape,
    int64_t* boxes, const int64_t* boxes_shape, int64_t width,
    int64_t* offsets, const int64_t* offsets_shape, double* data,
    const int64_t* data_shape) {
    (void)boxes_shape;
    (void)offsets_shape;
    (void)data_shape;
    Mesh mesh;
    mesh.ndim = ndim;
    mesh.width = width;
    mesh.levels = levels;
    mesh.boxes = boxes;
    mesh.offsets = offsets;
    mesh.count = levels_shape[0];
    mesh.data = data;
    Grid grid;
    grid.build(mesh, mesh.count);
    std::vector<i64> candidates;
    std::vector<int> stamp(static_cast<size_t>(mesh.count), 0);
    int query = 0;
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
        for (i64 q : candidates) {
            const Box own_q = mesh.own(q);
            Box part;
            if (!overlap(p_store, own_q, part)) continue;
            copy_leveled(mesh, p, q, part, own_q);
        }
    }
}
