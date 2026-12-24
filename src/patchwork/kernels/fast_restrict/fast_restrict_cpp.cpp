// Direct single-rank restriction from fine patches onto coarse patches in place.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using i64 = int64_t;
constexpr int D3 = 3;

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

template <int D>
void restrict_apply(Mesh& mesh, const i64* offsets, i64 width, double* data,
                    i64 only_fine_level) {
    std::vector<i64> candidates;
    std::vector<std::vector<uint8_t>> seen(mesh.npatches);
    const i64 r = mesh.ratio;
    for (i64 f = mesh.npatches - 1; f >= 0; --f) {
        const i64 l = mesh.levels[f];
        if (l == 0 || (only_fine_level > 0 && l != only_fine_level)) continue;
        const Box fine_store = mesh.storage(f, width);
        Box under = mesh.own(f);
        for (int k = 0; k < D; ++k) {
            under.lo[k] = mesh.boxes[(f * D3 + k) * 2] / r;
            under.hi[k] = mesh.boxes[(f * D3 + k) * 2 + 1] / r + (mesh.nodal[k] ? 1 : 0);
        }
        mesh.near(l - 1, under, candidates);
        for (i64 c : candidates) {
            Box part;
            if (!overlap(under, mesh.own(c), part)) continue;
            const Box their_store = mesh.storage(c, width);
            if (seen[c].empty()) seen[c].assign(volume(their_store), 0);
            const i64 ty = their_store.hi[1] - their_store.lo[1];
            const i64 tz = their_store.hi[2] - their_store.lo[2];
            i64 u_col = ((part.lo[0] - their_store.lo[0]) * ty +
                         (part.lo[1] - their_store.lo[1])) *
                            tz +
                        (part.lo[2] - their_store.lo[2]);
            for (i64 y0 = part.lo[0]; y0 < part.hi[0]; ++y0) {
                i64 u_row = u_col;
                for (i64 y1 = part.lo[1]; y1 < part.hi[1]; ++y1) {
                    i64 u = u_row;
                    for (i64 y2 = part.lo[2]; y2 < part.hi[2]; ++y2, ++u) {
                        if (seen[c][u]) continue;
                        seen[c][u] = 1;
                        i64 lo[D3], hi[D3];
                        for (int k = 0; k < D3; ++k) {
                            if (k < D) {
                                i64 y = k == 0 ? y0 : (k == 1 ? y1 : y2);
                                lo[k] = y * r;
                                hi[k] = lo[k] + (mesh.nodal[k] ? 1 : r);
                            } else {
                                lo[k] = fine_store.lo[k];
                                hi[k] = lo[k] + 1;
                            }
                        }
                        double total = 0.0;
                        i64 m = 0;
                        for (i64 x0 = lo[0]; x0 < hi[0]; ++x0)
                            for (i64 x1 = lo[1]; x1 < hi[1]; ++x1)
                                for (i64 x2 = lo[2]; x2 < hi[2]; ++x2) {
                                    i64 x[D3] = {x0, x1, x2};
                                    total += data[offsets[f] + index_in(fine_store, x)];
                                    ++m;
                                }
                        if (m > 0) data[offsets[c] + u] = total / static_cast<double>(m);
                    }
                    u_row += tz;
                }
                u_col += ty * tz;
            }
        }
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
