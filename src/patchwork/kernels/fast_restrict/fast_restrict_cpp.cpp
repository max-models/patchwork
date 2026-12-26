// Direct single-rank restriction from fine patches onto coarse patches in place.
//
// Where fine patches share a coarse node the last patch counts, in every version: the fine
// patches of a level are visited in their order and overwrite each other. With threads each
// takes a slab of coarse indices along the first axis and visits the patches in the same
// order, one level after the other, so the result is that of one thread.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "patchwork/kernels/threads.hpp"

namespace {

using i64 = int64_t;
constexpr int D3 = 3;

/* Fewest coarse points under one level worth waking the threads. */
constexpr i64 MIN_PARALLEL = 8192;

struct Box {
    i64 lo[D3];
    i64 hi[D3];
};

inline i64 floordiv(i64 a, i64 b) {
    i64 q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}

inline bool overlap(const Box& a, const Box& b, Box& out) {
    for (int k = 0; k < D3; ++k) {
        out.lo[k] = std::max(a.lo[k], b.lo[k]);
        out.hi[k] = std::min(a.hi[k], b.hi[k]);
        if (out.lo[k] >= out.hi[k]) return false;
    }
    return true;
}

inline i64 volume(const Box& b) {
    return (b.hi[0] - b.lo[0]) * (b.hi[1] - b.lo[1]) * (b.hi[2] - b.lo[2]);
}

inline i64 index_in(const Box& b, const i64* x) {
    return ((x[0] - b.lo[0]) * (b.hi[1] - b.lo[1]) + (x[1] - b.lo[1])) *
               (b.hi[2] - b.lo[2]) +
           (x[2] - b.lo[2]);
}

struct Level {
    i64 first = 0, count = 0;
    i64 shape[D3] = {1, 1, 1};
    i64 size[D3] = {1, 1, 1};
    i64 nbins[D3] = {1, 1, 1};
    std::vector<i64> start, members;
};

// The coarse patches that one search has found already.
struct Found {
    std::vector<i64> stamp, patches;
    i64 query = 0;
};

struct Mesh {
    i64 ndim, ratio;
    const i64* levels;
    const i64* boxes;
    i64 npatches;
    i64 base[D3];
    bool nodal[D3];
    std::vector<Level> level;

    Box own(i64 p) const {
        Box b;
        for (int k = 0; k < D3; ++k) {
            b.lo[k] = boxes[(p * D3 + k) * 2];
            b.hi[k] = boxes[(p * D3 + k) * 2 + 1] + (nodal[k] ? 1 : 0);
        }
        return b;
    }

    Box storage(i64 p, i64 w) const {
        Box b = own(p);
        for (int k = 0; k < (int)ndim; ++k) {
            b.lo[k] -= w;
            b.hi[k] += w;
        }
        return b;
    }

    template <typename F>
    void each_bin(const Level& L, const Box& b, F&& visit) const {
        i64 lo[D3], hi[D3];
        for (int k = 0; k < D3; ++k) {
            lo[k] = std::max<i64>(0, floordiv(b.lo[k], L.size[k]));
            hi[k] = std::min<i64>(L.nbins[k] - 1, floordiv(b.hi[k] - 1, L.size[k]));
            if (lo[k] > hi[k]) return;
        }
        for (i64 a = lo[0]; a <= hi[0]; ++a)
            for (i64 c = lo[1]; c <= hi[1]; ++c)
                for (i64 d = lo[2]; d <= hi[2]; ++d)
                    visit((a * L.nbins[1] + c) * L.nbins[2] + d);
    }

    void setup() {
        i64 top = 0;
        for (i64 p = 0; p < npatches; ++p) top = std::max(top, levels[p]);
        level.resize(top + 1);
        for (i64 p = 0; p < npatches; ++p) {
            Level& L = level[levels[p]];
            if (L.count == 0) L.first = p;
            ++L.count;
        }
        i64 scale = 1;
        for (i64 l = 0; l <= top; ++l, scale *= ratio) {
            Level& L = level[l];
            if (l == top) {
                // Restriction only searches the coarse levels below a finer patch.
                continue;
            }
            for (int k = 0; k < D3; ++k) {
                L.shape[k] = k < (int)ndim ? base[k] * scale : 1;
                i64 extent = 0;
                for (i64 m = 0; m < L.count; ++m) {
                    Box b = own(L.first + m);
                    extent += b.hi[k] - b.lo[k];
                }
                L.size[k] = L.count ? std::max<i64>(1, (extent + L.count - 1) / L.count) : 1;
            }
            i64 total = 1;
            while (true) {
                total = 1;
                for (int k = 0; k < D3; ++k) {
                    L.nbins[k] = (L.shape[k] + (nodal[k] ? 1 : 0) - 1) / L.size[k] + 1;
                    total *= L.nbins[k];
                }
                if (total <= 4 * L.count + 64) break;
                for (int k = 0; k < (int)ndim; ++k) L.size[k] *= 2;
            }
            std::vector<i64> count(total + 1, 0);
            for (i64 m = 0; m < L.count; ++m)
                each_bin(L, own(L.first + m), [&](i64 b) { ++count[b + 1]; });
            for (i64 b = 0; b < total; ++b) count[b + 1] += count[b];
            L.start = count;
            L.members.assign(count[total], 0);
            std::vector<i64> fill(count.begin(), count.end() - 1);
            for (i64 m = 0; m < L.count; ++m)
                each_bin(L, own(L.first + m), [&](i64 b) { L.members[fill[b]++] = m; });
        }
    }

    void near(const Level& L, const Box& box, Found& found) const {
        found.patches.clear();
        found.stamp.resize(L.count, 0);
        ++found.query;
        each_bin(L, box, [&](i64 b) {
            for (i64 j = L.start[b]; j < L.start[b + 1]; ++j) {
                i64 m = L.members[j];
                if (found.stamp[m] != found.query) {
                    found.stamp[m] = found.query;
                    found.patches.push_back(L.first + m);
                }
            }
        });
    }
};

// A fine patch over a coarse one: the coarse points `part` it gives values to.
struct Pair {
    Box part, fine_store, their_store;
    const double* fine;
    double* coarse;
};

// How many fine values a coarse one takes: one (nodes), 2 per axis (cells, ratio 2) or any.
enum class Samples { one, halves, any };

// The sum of the fine values at b: over nx, ny and nz where their number is not fixed.
template <int D, Samples S>
inline double sample(const double* __restrict__ fine, i64 b, i64 fsx, i64 fsy, i64 nx,
                     i64 ny, i64 nz) {
    if constexpr (S == Samples::halves && D == 1) {
        return fine[b] + fine[b + 1];
    } else if constexpr (S == Samples::halves && D == 2) {
        return fine[b] + fine[b + fsy] + fine[b + fsx] + fine[b + fsx + fsy];
    } else if constexpr (S == Samples::halves) {
        return fine[b] + fine[b + 1] + fine[b + fsy] + fine[b + fsy + 1] +
               fine[b + fsx] + fine[b + fsx + 1] + fine[b + fsx + fsy] +
               fine[b + fsx + fsy + 1];
    } else {
        double total = 0.0;
        for (i64 i = 0; i < nx; ++i)
            for (i64 j = 0; j < ny; ++j)
                for (i64 k = 0; k < nz; ++k) total += fine[b + i * fsx + j * fsy + k];
        return total;
    }
}

// The coarse points of a pair whose first index lies in [low, high).
template <int D, Samples S>
inline void restrict_pair(const Pair& pair, i64 low, i64 high, i64 r, i64 nx, i64 ny, i64 nz) {
    Box part = pair.part;
    part.lo[0] = std::max(part.lo[0], low);
    part.hi[0] = std::min(part.hi[0], high);
    if (part.lo[0] >= part.hi[0]) return;
    const Box& fine_store = pair.fine_store;
    const Box& their_store = pair.their_store;
    const double* __restrict__ fine = pair.fine;
    const double samples = double(nx * ny * nz);
    const i64 fsy = fine_store.hi[2] - fine_store.lo[2];
    const i64 fsx = (fine_store.hi[1] - fine_store.lo[1]) * fsy;
    const i64 csy = their_store.hi[2] - their_store.lo[2];
    const i64 csx = (their_store.hi[1] - their_store.lo[1]) * csy;
    i64 corner[D3] = {0, 0, 0};
    for (int k = 0; k < D; ++k) corner[k] = part.lo[k] * r;
    const i64 fine_first = index_in(fine_store, corner);
    const i64 coarse_first = index_in(their_store, part.lo);
    // rows along the last axis of the mesh, where the values lie one after the other
    const i64 planes = D >= 2 ? part.hi[0] - part.lo[0] : 1;
    const i64 rows = D >= 3 ? part.hi[1] - part.lo[1] : 1;
    const i64 points = part.hi[D - 1] - part.lo[D - 1];
    for (i64 x = 0; x < planes; ++x)
        for (i64 y = 0; y < rows; ++y) {
            const i64 b = fine_first + (x * fsx + y * fsy) * r;
            const i64 u = coarse_first + x * csx + y * csy;
            double* __restrict__ to = pair.coarse + u;
            if constexpr (S == Samples::one) {
                const double* from = fine + b;
#pragma GCC novector
                for (i64 i = 0; i < points; ++i, from += r) to[i] = *from;
            } else {
                const i64 step = S == Samples::halves ? 2 : r;
                for (i64 i = 0; i < points; ++i)
                    to[i] = sample<D, S>(fine, b + i * step, fsx, fsy, nx, ny, nz) / samples;
            }
        }
}

template <int D, Samples S>
void restrict_apply(Mesh& mesh, const i64* offsets, i64 width, double* data,
                    i64 only_fine_level, i64 nx, i64 ny, i64 nz) {
    std::vector<std::vector<Pair>> pairs;  // of each thread's fine patches, in their order
    const i64 r = mesh.ratio;
    // the patches come level by level: the finest level first, each read once complete
    for (i64 stop = mesh.npatches; stop > 0;) {
        const i64 l = mesh.levels[stop - 1];
        i64 start = stop;
        while (start > 0 && mesh.levels[start - 1] == l) --start;
        const i64 first_patch = start, patches = stop - start;
        stop = start;
        if (l == 0 || (only_fine_level > 0 && l != only_fine_level)) continue;
        const Level& coarse_level = mesh.level[l - 1];
        const auto under = [&](i64 f) {
            Box box = mesh.own(f);
            for (int k = 0; k < D; ++k) {
                box.lo[k] = mesh.boxes[(f * D3 + k) * 2] / r;
                box.hi[k] =
                    mesh.boxes[(f * D3 + k) * 2 + 1] / r + (mesh.nodal[k] ? 1 : 0);
            }
            return box;
        };
        i64 work = 0, low = INT64_MAX, high = INT64_MIN;
        for (i64 f = first_patch; f < first_patch + patches; ++f) {
            const Box box = under(f);
            work += volume(box);
            low = std::min(low, box.lo[0]);
            high = std::max(high, box.hi[0]);
        }
        // calls take(pair) for the pairs of the fine patches first to last
        const auto find = [&](i64 first, i64 last, auto&& take) {
            Found found;
            Pair pair;
            const auto add = [&](const Box& box, i64 c) {
                if (!overlap(box, mesh.own(c), pair.part)) return;
                pair.their_store = mesh.storage(c, width);
                pair.coarse = data + offsets[c];
                take(pair);
            };
            for (i64 f = first; f < last; ++f) {
                const Box box = under(f);
                pair.fine_store = mesh.storage(f, width);
                pair.fine = data + offsets[f];
                if (coarse_level.count <= 4) {
                    for (i64 m = 0; m < coarse_level.count; ++m)
                        add(box, coarse_level.first + m);
                } else {
                    mesh.near(coarse_level, box, found);
                    for (i64 c : found.patches) add(box, c);
                }
            }
        };
        const int threads = patchwork_threads::team(work, MIN_PARALLEL);
        if (threads == 1) {
            find(first_patch, first_patch + patches, [&](const Pair& pair) {
                restrict_pair<D, S>(pair, low, high, r, nx, ny, nz);
            });
            continue;
        }
        pairs.resize(threads);
        patchwork_threads::split(threads, threads, [&](i64 begin, i64 end) {
            for (i64 t = begin; t < end; ++t) {
                pairs[t].clear();
                find(first_patch + patches * t / threads,
                     first_patch + patches * (t + 1) / threads,
                     [&](const Pair& pair) { pairs[t].push_back(pair); });
            }
        });
        // slabs of about as many points each
        std::vector<i64> before(high - low + 1, 0);
        for (i64 f = first_patch; f < first_patch + patches; ++f) {
            const Box box = under(f);
            const i64 row = (box.hi[1] - box.lo[1]) * (box.hi[2] - box.lo[2]);
            for (i64 x = box.lo[0]; x < box.hi[0]; ++x) before[x - low + 1] += row;
        }
        for (i64 x = 0; x < high - low; ++x) before[x + 1] += before[x];
        patchwork_threads::split(work, threads, [&](i64 first, i64 last) {
            const auto at = [&](i64 points) {
                return low + (std::lower_bound(before.begin(), before.end(), points) -
                              before.begin());
            };
            const i64 from = at(first), to = at(last);
            for (const std::vector<Pair>& some : pairs)
                for (const Pair& pair : some)
                    restrict_pair<D, S>(pair, from, to, r, nx, ny, nz);
        });
    }
}

template <int D>
void restrict_levels(Mesh& mesh, const i64* offsets, i64 width, double* data,
                     i64 only_fine_level) {
    const i64 r = mesh.ratio;
    const i64 nx = mesh.nodal[0] ? 1 : r;
    const i64 ny = D >= 2 && !mesh.nodal[1] ? r : 1;
    const i64 nz = D >= 3 && !mesh.nodal[2] ? r : 1;
    const i64 count = nx * ny * nz;
    const auto apply = count == 1 ? restrict_apply<D, Samples::one>
                       : count == (i64(1) << D) && r == 2
                           ? restrict_apply<D, Samples::halves>
                           : restrict_apply<D, Samples::any>;
    apply(mesh, offsets, width, data, only_fine_level, nx, ny, nz);
}
}  // namespace

extern "C" void fast_restrict(
    int64_t ndim, int64_t* levels, const int64_t* levels_shape,
    int64_t* boxes, const int64_t* boxes_shape, int64_t ratio,
    int64_t* base_shape, const int64_t* base_shape_shape,
    int64_t* nodal, const int64_t* nodal_shape, int64_t width,
    int64_t* offsets, const int64_t* offsets_shape,
    double* data, const int64_t* data_shape, int64_t only_fine_level) {
    (void)boxes_shape;
    (void)base_shape_shape;
    (void)nodal_shape;
    (void)offsets_shape;
    (void)data_shape;
    Mesh mesh;
    mesh.ndim = ndim;
    mesh.ratio = ratio;
    mesh.levels = levels;
    mesh.boxes = boxes;
    mesh.npatches = levels_shape[0];
    for (int k = 0; k < D3; ++k) {
        mesh.base[k] = base_shape[k];
        mesh.nodal[k] = nodal[k] != 0;
    }
    if (mesh.npatches == 0) return;
    mesh.setup();
    if (ndim == 1)
        restrict_levels<1>(mesh, offsets, width, data, only_fine_level);
    else if (ndim == 2)
        restrict_levels<2>(mesh, offsets, width, data, only_fine_level);
    else
        restrict_levels<3>(mesh, offsets, width, data, only_fine_level);
}
