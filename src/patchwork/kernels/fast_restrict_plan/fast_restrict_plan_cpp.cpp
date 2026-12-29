// Finds which coarse points each fine patch gives values to. fast_restrict applies this plan
// in every call; it only depends on the patches and on the layout of the field.
//
// `pairs` has ten numbers for each fine patch over a coarse one, in the order in which one
// thread applies them: the finest level first, and the fine patches of a level in their order.
// `groups` has six numbers per level, `slabs` the points before each of its coarse planes
// along the first axis. fast_restrict_cpp.cpp names the entries.
#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

using i64 = int64_t;
constexpr int D3 = 3;
constexpr i64 PAIR = 10, GROUP = 6;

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
    i64 ndim;
    const i64* ratios;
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
        i64 scale[D3] = {1, 1, 1};
        for (i64 l = 0; l <= top; ++l) {
            Level& L = level[l];
            if (l == top) {
                // Restriction only searches the coarse levels below a finer patch.
                continue;
            }
            for (int k = 0; k < D3; ++k) {
                L.shape[k] = k < (int)ndim ? base[k] * scale[k] : 1;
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
            if (l < top)
                for (int k = 0; k < D3; ++k)
                    scale[k] *= k < (int)ndim ? ratios[3 * (l + 1) + k] : 1;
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

}  // namespace

// counts: the pairs, levels and slab entries of the whole plan. An array that is too small
// gets the ones that fit; the caller then calls again with the counts.
extern "C" void fast_restrict_plan(
    int64_t ndim, int64_t* levels, const int64_t* levels_shape,
    int64_t* boxes, const int64_t* boxes_shape, int64_t* ratios,
    const int64_t* ratios_shape, int64_t* base_shape, const int64_t* base_shape_shape,
    int64_t* nodal, const int64_t* nodal_shape, int64_t width,
    int64_t* offsets, const int64_t* offsets_shape,
    int64_t* pairs, const int64_t* pairs_shape,
    int64_t* groups, const int64_t* groups_shape,
    int64_t* slabs, const int64_t* slabs_shape,
    int64_t* counts, const int64_t* counts_shape) {
    (void)boxes_shape;
    (void)ratios_shape;
    (void)base_shape_shape;
    (void)nodal_shape;
    (void)offsets_shape;
    (void)counts_shape;
    counts[0] = counts[1] = counts[2] = 0;
    Mesh mesh;
    mesh.ndim = ndim;
    mesh.ratios = ratios;
    mesh.levels = levels;
    mesh.boxes = boxes;
    mesh.npatches = levels_shape[0];
    for (int k = 0; k < D3; ++k) {
        mesh.base[k] = base_shape[k];
        mesh.nodal[k] = nodal[k] != 0;
    }
    if (mesh.npatches == 0) return;
    mesh.setup();
    const int axes = static_cast<int>(ndim);
    const auto under = [&](i64 f) {
        Box box = mesh.own(f);
        const i64* r = ratios + 3 * levels[f];
        for (int k = 0; k < axes; ++k) {
            box.lo[k] = boxes[(f * D3 + k) * 2] / r[k];
            box.hi[k] = boxes[(f * D3 + k) * 2 + 1] / r[k] + (mesh.nodal[k] ? 1 : 0);
        }
        return box;
    };
    std::vector<i64> before;
    // the patches come level by level: the finest level first, each read once complete
    for (i64 stop = mesh.npatches; stop > 0;) {
        const i64 l = levels[stop - 1], end_patch = stop;
        while (stop > 0 && levels[stop - 1] == l) --stop;
        if (l == 0) continue;
        const Level& coarse_level = mesh.level[l - 1];
        i64 low = INT64_MAX, high = INT64_MIN;
        for (i64 f = stop; f < end_patch; ++f) {
            const Box box = under(f);
            low = std::min(low, box.lo[0]);
            high = std::max(high, box.hi[0]);
        }
        before.assign(high - low + 1, 0);
        const i64 first_pair = counts[0];
        Found found;
        for (i64 f = stop; f < end_patch; ++f) {
            const Box box = under(f), fine_store = mesh.storage(f, width);
            const auto add = [&](i64 c) {
                Box part;
                if (!overlap(box, mesh.own(c), part)) return;
                const i64 plane = (part.hi[1] - part.lo[1]) * (part.hi[2] - part.lo[2]);
                for (i64 x = part.lo[0]; x < part.hi[0]; ++x) before[x - low + 1] += plane;
                const i64 number = counts[0]++;
                if ((number + 1) * PAIR > pairs_shape[0]) return;
                const Box store = mesh.storage(c, width);
                i64 corner[D3] = {0, 0, 0};
                for (int k = 0; k < axes; ++k) corner[k] = part.lo[k] * ratios[3 * l + k];
                i64* pair = pairs + number * PAIR;
                pair[0] = offsets[f] + index_in(fine_store, corner);
                pair[1] = offsets[c] + index_in(store, part.lo);
                pair[2] = part.lo[0];
                for (int k = 0; k < D3; ++k) pair[3 + k] = part.hi[k] - part.lo[k];
                pair[7] = fine_store.hi[2] - fine_store.lo[2];
                pair[6] = (fine_store.hi[1] - fine_store.lo[1]) * pair[7];
                pair[9] = store.hi[2] - store.lo[2];
                pair[8] = (store.hi[1] - store.lo[1]) * pair[9];
            };
            if (coarse_level.count <= 4) {
                for (i64 m = 0; m < coarse_level.count; ++m) add(coarse_level.first + m);
            } else {
                mesh.near(coarse_level, box, found);
                for (i64 c : found.patches) add(c);
            }
        }
        for (i64 x = 0; x < high - low; ++x) before[x + 1] += before[x];
        const i64 number = counts[1]++, first_slab = counts[2];
        counts[2] += high - low + 1;
        if (counts[1] * GROUP <= groups_shape[0]) {
            const i64 group[GROUP] = {l, first_pair, counts[0], low, high, first_slab};
            std::copy(group, group + GROUP, groups + number * GROUP);
        }
        if (counts[2] <= slabs_shape[0])
            std::copy(before.begin(), before.end(), slabs + first_slab);
    }
}
