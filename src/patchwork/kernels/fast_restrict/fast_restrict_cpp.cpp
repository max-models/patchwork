// Direct single-rank restriction from fine patches onto coarse patches in place.
//
// Where fine patches share a coarse node the last patch counts, in every version. With
// threads each takes a slab of coarse indices along the first axis and visits the fine
// patches in the same order, one level after the other, so the result is that of one thread.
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
    std::vector<i64> stamp;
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
            L.stamp.assign(L.count, -1);
        }
    }

    void near(i64 l, const Box& box, std::vector<i64>& found) {
        Level& L = level[l];
        found.clear();
        ++L.query;
        each_bin(L, box, [&](i64 b) {
            for (i64 j = L.start[b]; j < L.start[b + 1]; ++j) {
                i64 m = L.members[j];
                if (L.stamp[m] != L.query) {
                    L.stamp[m] = L.query;
                    found.push_back(L.first + m);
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
    i64 patch;
};

// The coarse points of a pair whose first index lies in [low, high). `seen` marks the
// points that have a value already (null when fine patches share none).
template <int D>
void restrict_pair(const Pair& pair, i64 low, i64 high, i64 r, i64 nx, i64 ny, i64 nz,
                   uint8_t* seen) {
    Box part = pair.part;
    part.lo[0] = std::max(part.lo[0], low);
    part.hi[0] = std::min(part.hi[0], high);
    if (part.lo[0] >= part.hi[0]) return;
    const Box& fine_store = pair.fine_store;
    const Box& their_store = pair.their_store;
    const double* fine = pair.fine;
    double* coarse = pair.coarse;
    const i64 sample_count = nx * ny * nz;
    const i64 fsy = fine_store.hi[2] - fine_store.lo[2];
    const i64 fsx = (fine_store.hi[1] - fine_store.lo[1]) * fsy;
    const i64 ty = their_store.hi[1] - their_store.lo[1];
    const i64 tz = their_store.hi[2] - their_store.lo[2];
    i64 u_col = ((part.lo[0] - their_store.lo[0]) * ty +
                 (part.lo[1] - their_store.lo[1])) *
                    tz +
                (part.lo[2] - their_store.lo[2]);
    for (i64 y0 = part.lo[0]; y0 < part.hi[0]; ++y0) {
        i64 u_row = u_col;
        const i64 b0 = (y0 * r - fine_store.lo[0]) * fsx;
        for (i64 y1 = part.lo[1]; y1 < part.hi[1]; ++y1) {
            i64 u = u_row;
            i64 b1 = b0;
            if constexpr (D >= 2) b1 += (y1 * r - fine_store.lo[1]) * fsy;
            for (i64 y2 = part.lo[2]; y2 < part.hi[2]; ++y2, ++u) {
                if (seen) {
                    if (seen[u]) continue;
                    seen[u] = 1;
                }
                i64 b2 = b1;
                if constexpr (D >= 3) b2 += y2 * r - fine_store.lo[2];
                double total = 0.0;
                if constexpr (D == 1) {
                    if (nx == 2) {
                        total = fine[b2] + fine[b2 + 1];
                    } else {
                        for (i64 i = 0; i < nx; ++i) total += fine[b2 + i];
                    }
                } else if constexpr (D == 2) {
                    if (nx == 2 && ny == 2) {
                        total = fine[b2] + fine[b2 + fsy] +
                                fine[b2 + fsx] + fine[b2 + fsx + fsy];
                    } else {
                        for (i64 i = 0; i < nx; ++i) {
                            i64 xb = b2 + i * fsx;
                            for (i64 j = 0; j < ny; ++j)
                                total += fine[xb + j * fsy];
                        }
                    }
                } else {
                    if (nx == 2 && ny == 2 && nz == 2) {
                        total = fine[b2] + fine[b2 + 1] + fine[b2 + fsy] +
                                fine[b2 + fsy + 1] + fine[b2 + fsx] +
                                fine[b2 + fsx + 1] + fine[b2 + fsx + fsy] +
                                fine[b2 + fsx + fsy + 1];
                    } else {
                        for (i64 i = 0; i < nx; ++i) {
                            i64 xb = b2 + i * fsx;
                            for (i64 j = 0; j < ny; ++j) {
                                i64 yb = xb + j * fsy;
                                for (i64 k = 0; k < nz; ++k)
                                    total += fine[yb + k];
                            }
                        }
                    }
                }
                coarse[u] = total / static_cast<double>(sample_count);
            }
            u_row += tz;
        }
        u_col += ty * tz;
    }
}

template <int D>
void restrict_apply(Mesh& mesh, const i64* offsets, i64 width, double* data,
                    i64 only_fine_level) {
    std::vector<i64> candidates;
    std::vector<Pair> pairs;
    const i64 r = mesh.ratio;
    const i64 nx = mesh.nodal[0] ? 1 : r;
    const i64 ny = D >= 2 && !mesh.nodal[1] ? r : 1;
    const i64 nz = D >= 3 && !mesh.nodal[2] ? r : 1;
    // cell-centred patches of a level do not overlap; along a nodal axis they share points
    const bool shared = mesh.nodal[0] || mesh.nodal[1] || mesh.nodal[2];
    std::vector<std::vector<uint8_t>> seen(shared ? mesh.npatches : 0);
    // the patches come level by level: the finest level first, each read once complete
    for (i64 stop = mesh.npatches; stop > 0;) {
        const i64 l = mesh.levels[stop - 1];
        i64 start = stop;
        while (start > 0 && mesh.levels[start - 1] == l) --start;
        const i64 last_patch = stop - 1;
        stop = start;
        if (l == 0 || (only_fine_level > 0 && l != only_fine_level)) continue;
        pairs.clear();
        i64 work = 0, low = INT64_MAX, high = INT64_MIN;
        for (i64 f = last_patch; f >= start; --f) {
            Box under = mesh.own(f);
            for (int k = 0; k < D; ++k) {
                under.lo[k] = mesh.boxes[(f * D3 + k) * 2] / r;
                under.hi[k] =
                    mesh.boxes[(f * D3 + k) * 2 + 1] / r + (mesh.nodal[k] ? 1 : 0);
            }
            const Level& coarse_level = mesh.level[l - 1];
            if (coarse_level.count <= 4) {
                candidates.clear();
                for (i64 m = 0; m < coarse_level.count; ++m)
                    candidates.push_back(coarse_level.first + m);
            } else {
                mesh.near(l - 1, under, candidates);
            }
            for (i64 c : candidates) {
                Pair pair;
                if (!overlap(under, mesh.own(c), pair.part)) continue;
                pair.fine_store = mesh.storage(f, width);
                pair.their_store = mesh.storage(c, width);
                pair.fine = data + offsets[f];
                pair.coarse = data + offsets[c];
                pair.patch = c;
                if (shared && seen[c].empty())
                    seen[c].assign(volume(pair.their_store), 0);
                work += volume(pair.part);
                low = std::min(low, pair.part.lo[0]);
                high = std::max(high, pair.part.hi[0]);
                pairs.push_back(pair);
            }
        }
        if (pairs.empty()) continue;
        const auto slab = [&](i64 first, i64 last) {
            for (const Pair& pair : pairs)
                restrict_pair<D>(pair, first, last, r, nx, ny, nz,
                                 shared ? seen[pair.patch].data() : nullptr);
        };
        const int threads = patchwork_threads::team(work, MIN_PARALLEL);
        if (threads == 1) {
            slab(low, high);
            continue;
        }
        // slabs of about as many points each
        std::vector<i64> before(high - low + 1, 0);
        for (const Pair& pair : pairs) {
            const Box& part = pair.part;
            const i64 row = (part.hi[1] - part.lo[1]) * (part.hi[2] - part.lo[2]);
            for (i64 x = part.lo[0]; x < part.hi[0]; ++x) before[x - low + 1] += row;
        }
        for (i64 x = 0; x < high - low; ++x) before[x + 1] += before[x];
        patchwork_threads::split(work, threads, [&](i64 first, i64 last) {
            const auto at = [&](i64 points) {
                return low + (std::lower_bound(before.begin(), before.end(), points) -
                              before.begin());
            };
            slab(at(first), at(last));
        });
    }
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
        restrict_apply<1>(mesh, offsets, width, data, only_fine_level);
    else if (ndim == 2)
        restrict_apply<2>(mesh, offsets, width, data, only_fine_level);
    else
        restrict_apply<3>(mesh, offsets, width, data, only_fine_level);
}
