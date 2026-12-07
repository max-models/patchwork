// Halo and restriction schedules of a patch hierarchy: the geometry of
// patchwork's HaloExchange (bilinear) and Restriction, computed in one call.
//
// A prototype for the "compiled core" question: the same algorithm as
// rust/src/lib.rs, behind the same C ABI (ctypes), so that the two differ only
// in the language. Serial: every patch is on rank 0, the halo of an array
// equals the schedule's width.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using i64 = int64_t;
constexpr int MAXD = 3;

struct Box {
    i64 lo[MAXD];
    i64 hi[MAXD];
};

struct Level {
    std::vector<i64> patches;  // hierarchy indices, in order
    std::vector<Box> own;      // the patches' points (cells, or nodes along nodal axes)
    i64 size[MAXD];            // bin extent per axis
    i64 nbins[MAXD];
    std::vector<i64> start;    // CSR of the bins: start[b] .. start[b + 1] in members
    std::vector<i64> members;  // positions in `patches`
    std::vector<i64> stamp;    // per patch of the level: last query that saw it
    i64 query = 0;
    std::vector<std::vector<i64>> shifts;  // periodic images
    i64 shape[MAXD];           // cells of the level
};

struct Schedule {
    int D;
    // rows of the outputs, flattened
    std::vector<i64> same;      // target, source, source box, target box
    std::vector<i64> buffers;   // per patch: present, buffer box
    std::vector<i64> coarse;    // patch, coarse patch, source box, target box
    std::vector<i64> offsets;   // per patch: first point, N + 1 entries
    std::vector<i64> storage;   // per point: D storage indices
    std::vector<i64> flat;      // per point: 2^D buffer points
    std::vector<double> weights;
    std::vector<i64> restrict_rows;  // fine, coarse, source box, buffer shape, target box, first
    // the same as gather/scatter indices into one flat array per field (patch storages, halos
    // included, one after the other) and one flat array of all coarse buffers
    std::vector<i64> storage_offset, buffer_offset;  // N + 1 each
    std::vector<i64> same_src, same_tgt, coarse_src, coarse_tgt, interp_tgt, interp_src;
    std::vector<i64> restrict_levels;  // first point of each fine level, finest first, and the end
    std::vector<i64> restrict_coarse, restrict_fine;  // fine: `samples` per coarse point
    i64 samples = 1;
};

inline bool overlap(const Box& a, const Box& b, int D, Box& out) {
    for (int k = 0; k < D; ++k) {
        out.lo[k] = std::max(a.lo[k], b.lo[k]);
        out.hi[k] = std::min(a.hi[k], b.hi[k]);
        if (out.lo[k] >= out.hi[k]) return false;
    }
    return true;
}

inline i64 floordiv(i64 a, i64 b) {
    i64 q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}

struct Builder {
    int D;
    i64 N;
    const i64* level_of;
    const i64* boxes;  // N x D x 2, cells
    i64 ratio;
    i64 base[MAXD];
    bool periodic[MAXD];
    bool nodal[MAXD];
    i64 width;
    std::vector<Level> levels;
    std::vector<uint8_t> base_domain;
    bool whole = true;
    bool flat_indices = false;
    Schedule out;

    Box cells(i64 p) const {
        Box b{};
        for (int k = 0; k < D; ++k) {
            b.lo[k] = boxes[(p * D + k) * 2];
            b.hi[k] = boxes[(p * D + k) * 2 + 1];
        }
        return b;
    }

    Box own(i64 p) const {
        Box b = cells(p);
        for (int k = 0; k < D; ++k) b.hi[k] += nodal[k];
        return b;
    }

    void setup() {
        i64 max_level = 0;
        for (i64 p = 0; p < N; ++p) max_level = std::max(max_level, level_of[p]);
        levels.resize(max_level + 1);
        for (i64 p = 0; p < N; ++p) levels[level_of[p]].patches.push_back(p);
        i64 scale = 1;
        for (i64 l = 0; l <= max_level; ++l, scale *= ratio) {
            Level& L = levels[l];
            for (int k = 0; k < D; ++k) L.shape[k] = base[k] * scale;
            for (i64 p : L.patches) L.own.push_back(own(p));
            i64 n = static_cast<i64>(L.patches.size());
            i64 total_bins = 1;
            for (int k = 0; k < D; ++k) {
                double mean = 0.0;
                for (const Box& b : L.own) mean += static_cast<double>(b.hi[k] - b.lo[k]);
                mean = n ? mean / static_cast<double>(n) : 1.0;
                L.size[k] = std::max<i64>(1, static_cast<i64>(std::ceil(mean)));
                L.nbins[k] = (L.shape[k] + nodal[k] - 1) / L.size[k] + 1;
                total_bins *= L.nbins[k];
            }
            std::vector<i64> count(total_bins + 1, 0);
            auto each_bin = [&](const Box& b, auto&& visit) {
                i64 lo[MAXD] = {0, 0, 0}, hi[MAXD] = {0, 0, 0};
                for (int k = 0; k < D; ++k) {
                    lo[k] = std::max<i64>(0, floordiv(b.lo[k], L.size[k]));
                    hi[k] = std::min<i64>(L.nbins[k] - 1, floordiv(b.hi[k] - 1, L.size[k]));
                    if (lo[k] > hi[k]) return;
                }
                i64 at[MAXD] = {lo[0], lo[1], lo[2]};
                while (true) {
                    i64 flat = 0;
                    for (int k = 0; k < D; ++k) flat = flat * L.nbins[k] + at[k];
                    visit(flat);
                    int k = D - 1;
                    while (k >= 0) {
                        if (++at[k] <= hi[k]) break;
                        at[k] = lo[k];
                        --k;
                    }
                    if (k < 0) return;
                }
            };
            for (i64 m = 0; m < n; ++m) each_bin(L.own[m], [&](i64 b) { ++count[b + 1]; });
            for (i64 b = 0; b < total_bins; ++b) count[b + 1] += count[b];
            L.start = count;
            L.members.assign(count[total_bins], 0);
            std::vector<i64> fill(count.begin(), count.end() - 1);
            for (i64 m = 0; m < n; ++m) each_bin(L.own[m], [&](i64 b) { L.members[fill[b]++] = m; });
            L.stamp.assign(n, -1);
            // periodic images: shifts by a period on periodic axes, axis 0 slowest
            std::vector<std::vector<i64>> shifts{{}};
            for (int k = 0; k < D; ++k) {
                std::vector<std::vector<i64>> next;
                for (const auto& s : shifts) {
                    if (periodic[k]) {
                        for (i64 d : {-L.shape[k], i64{0}, L.shape[k]}) {
                            auto t = s;
                            t.push_back(d);
                            next.push_back(t);
                        }
                    } else {
                        auto t = s;
                        t.push_back(0);
                        next.push_back(t);
                    }
                }
                shifts = std::move(next);
            }
            L.shifts = shifts;
        }
        // the domain: the cells of the level-0 patches
        i64 cells0 = 1;
        for (int k = 0; k < D; ++k) cells0 *= base[k];
        base_domain.assign(cells0, 0);
        for (i64 p : levels[0].patches) {
            Box b = cells(p);
            i64 at[MAXD] = {b.lo[0], b.lo[1], b.lo[2]};
            while (true) {
                i64 flat = 0;
                for (int k = 0; k < D; ++k) flat = flat * base[k] + at[k];
                base_domain[flat] = 1;
                int k = D - 1;
                while (k >= 0) {
                    if (++at[k] < b.hi[k]) break;
                    at[k] = b.lo[k];
                    --k;
                }
                if (k < 0) break;
            }
        }
        for (uint8_t v : base_domain) whole = whole && v;
    }

    // the patches of a level that may overlap `box` or one of its periodic images (positions, sorted)
    void near(Level& L, const Box& box, std::vector<i64>& found) {
        found.clear();
        ++L.query;
        for (const auto& s : L.shifts) {
            Box image = box;
            bool empty = false;
            i64 lo[MAXD] = {0, 0, 0}, hi[MAXD] = {0, 0, 0};
            for (int k = 0; k < D; ++k) {
                image.lo[k] -= s[k];
                image.hi[k] -= s[k];
                if (image.lo[k] >= image.hi[k]) empty = true;
                lo[k] = std::max<i64>(0, floordiv(image.lo[k], L.size[k]));
                hi[k] = std::min<i64>(L.nbins[k] - 1, floordiv(image.hi[k] - 1, L.size[k]));
                if (lo[k] > hi[k]) empty = true;
            }
            if (empty) continue;
            i64 at[MAXD] = {lo[0], lo[1], lo[2]};
            while (true) {
                i64 flat = 0;
                for (int k = 0; k < D; ++k) flat = flat * L.nbins[k] + at[k];
                for (i64 j = L.start[flat]; j < L.start[flat + 1]; ++j) {
                    i64 m = L.members[j];
                    if (L.stamp[m] != L.query) {
                        L.stamp[m] = L.query;
                        found.push_back(m);
                    }
                }
                int k = D - 1;
                while (k >= 0) {
                    if (++at[k] <= hi[k]) break;
                    at[k] = lo[k];
                    --k;
                }
                if (k < 0) break;
            }
        }
        std::sort(found.begin(), found.end());
    }

    bool in_domain(i64 l, const i64* index) const {
        const Level& L = levels[l];
        if (whole) {
            for (int k = 0; k < D; ++k)
                if (!periodic[k] && (index[k] < 0 || index[k] >= L.shape[k] + nodal[k])) return false;
            return true;
        }
        i64 scale = L.shape[0] / base[0];
        int corners = 1 << D;
        for (int c = 0; c < corners; ++c) {
            bool valid = true;
            i64 flat = 0;
            for (int k = 0; k < D; ++k) {
                i64 off = (nodal[k] && ((c >> (D - 1 - k)) & 1)) ? -1 : 0;
                if (!nodal[k] && ((c >> (D - 1 - k)) & 1)) { valid = false; break; }
                i64 v = index[k] + off;
                if (periodic[k]) {
                    v = ((v % L.shape[k]) + L.shape[k]) % L.shape[k];
                } else if (v < 0 || v >= L.shape[k]) {
                    valid = false;
                    break;
                }
                flat = flat * base[k] + floordiv(v, scale);
            }
            if (valid && base_domain[flat]) return true;
        }
        return false;
    }

    void push_box(std::vector<i64>& v, const Box& b, const i64* shift) {
        for (int k = 0; k < D; ++k) {
            v.push_back(b.lo[k] - shift[k]);
            v.push_back(b.hi[k] - shift[k]);
        }
    }

    void halo(i64 p, std::vector<i64>& found) {
        const i64 l = level_of[p];
        Level& L = levels[l];
        const Box mine = own(p);
        const i64 w = width;
        Box ext = mine;
        i64 eshape[MAXD] = {1, 1, 1};
        i64 ecount = 1;
        for (int k = 0; k < D; ++k) {
            ext.lo[k] -= w;
            ext.hi[k] += w;
            eshape[k] = ext.hi[k] - ext.lo[k];
            ecount *= eshape[k];
        }
        std::vector<uint8_t> covered(ecount, 0);
        auto mark = [&](std::vector<uint8_t>& mask, const i64* shape, const Box& part, const i64* origin) {
            i64 at[MAXD], lo[MAXD], hi[MAXD];
            for (int k = 0; k < D; ++k) {
                lo[k] = part.lo[k] - origin[k];
                hi[k] = part.hi[k] - origin[k];
                at[k] = lo[k];
            }
            while (true) {
                i64 flat = 0;
                for (int k = 0; k < D; ++k) flat = flat * shape[k] + at[k];
                mask[flat] = 1;
                int k = D - 1;
                while (k >= 0) {
                    if (++at[k] < hi[k]) break;
                    at[k] = lo[k];
                    --k;
                }
                if (k < 0) break;
            }
        };
        {
            Box interior = mine;
            mark(covered, eshape, interior, ext.lo);
        }
        // the frames of the halo: two boxes per axis
        Box frames[2 * MAXD];
        for (int a = 0; a < D; ++a) {
            for (int side = 0; side < 2; ++side) {
                Box& f = frames[2 * a + side];
                for (int k = 0; k < D; ++k) {
                    if (k == a) {
                        f.lo[k] = side ? mine.hi[k] : mine.lo[k] - w;
                        f.hi[k] = side ? mine.hi[k] + w : mine.lo[k];
                    } else if (k < a) {
                        f.lo[k] = mine.lo[k] - w;
                        f.hi[k] = mine.hi[k] + w;
                    } else {
                        f.lo[k] = mine.lo[k];
                        f.hi[k] = mine.hi[k];
                    }
                }
            }
        }
        near(L, ext, found);
        for (i64 m : found) {
            const i64 q = L.patches[m];
            const Box& theirs0 = L.own[m];
            for (const auto& s : L.shifts) {
                bool zero = true;
                for (int k = 0; k < D; ++k) zero = zero && s[k] == 0;
                if (q == p && zero) continue;
                Box theirs = theirs0;
                for (int k = 0; k < D; ++k) {
                    theirs.lo[k] += s[k];
                    theirs.hi[k] += s[k];
                }
                for (int f = 0; f < 2 * D; ++f) {
                    Box part;
                    if (!overlap(frames[f], theirs, D, part)) continue;
                    out.same.push_back(p);
                    out.same.push_back(q);
                    i64 so[MAXD];
                    for (int k = 0; k < D; ++k) so[k] = s[k] + theirs0.lo[k];
                    push_box(out.same, part, so);
                    push_box(out.same, part, mine.lo);
                    mark(covered, eshape, part, ext.lo);
                }
            }
        }
        out.offsets.push_back(static_cast<i64>(out.weights.size()) >> D);
        i64* buf = &out.buffers[p * (1 + 2 * D)];
        if (l == 0) return;
        // halo points no patch of the level covers, in the domain: from the level below
        std::vector<i64> points;
        {
            i64 at[MAXD] = {0, 0, 0};
            for (i64 flat = 0; flat < ecount; ++flat) {
                if (!covered[flat]) {
                    i64 index[MAXD];
                    for (int k = 0; k < D; ++k) index[k] = at[k] + ext.lo[k];
                    if (in_domain(l, index))
                        for (int k = 0; k < D; ++k) points.push_back(index[k]);
                }
                for (int k = D - 1; k >= 0; --k) {
                    if (++at[k] < eshape[k]) break;
                    at[k] = 0;
                }
            }
        }
        const i64 npoints = static_cast<i64>(points.size()) / D;
        if (npoints == 0) return;
        Level& C = levels[l - 1];
        std::vector<i64> lower(npoints * D);
        std::vector<double> fraction(npoints * D);
        Box bufbox;
        for (int k = 0; k < D; ++k) {
            bufbox.lo[k] = INT64_MAX;
            bufbox.hi[k] = INT64_MIN;
        }
        for (i64 i = 0; i < npoints; ++i) {
            for (int k = 0; k < D; ++k) {
                const double fine = static_cast<double>(points[i * D + k]);
                const double position = nodal[k] ? fine / static_cast<double>(ratio)
                                                 : (fine + 0.5) / static_cast<double>(ratio) - 0.5;
                i64 lo = static_cast<i64>(std::floor(position));
                const i64 count = C.shape[k] + nodal[k];
                if (!periodic[k] && count >= 2) lo = std::clamp<i64>(lo, 0, count - 2);
                lower[i * D + k] = lo;
                fraction[i * D + k] = position - static_cast<double>(lo);
                bufbox.lo[k] = std::min(bufbox.lo[k], lo);
                bufbox.hi[k] = std::max(bufbox.hi[k], lo + 2);
            }
        }
        i64 bshape[MAXD] = {1, 1, 1};
        i64 bcount = 1;
        for (int k = 0; k < D; ++k) {
            bshape[k] = bufbox.hi[k] - bufbox.lo[k];
            bcount *= bshape[k];
        }
        buf[0] = 1;
        for (int k = 0; k < D; ++k) {
            buf[1 + 2 * k] = bufbox.lo[k];
            buf[2 + 2 * k] = bufbox.hi[k];
        }
        std::vector<uint8_t> available(bcount, 0);
        near(C, bufbox, found);
        for (i64 m : found) {
            const Box& theirs0 = C.own[m];
            for (const auto& s : C.shifts) {
                Box theirs = theirs0;
                for (int k = 0; k < D; ++k) {
                    theirs.lo[k] += s[k];
                    theirs.hi[k] += s[k];
                }
                Box part;
                if (!overlap(bufbox, theirs, D, part)) continue;
                out.coarse.push_back(p);
                out.coarse.push_back(C.patches[m]);
                i64 so[MAXD];
                for (int k = 0; k < D; ++k) so[k] = s[k] + theirs0.lo[k];
                push_box(out.coarse, part, so);
                push_box(out.coarse, part, bufbox.lo);
                mark(available, bshape, part, bufbox.lo);
            }
        }
        const int corners = 1 << D;
        for (i64 i = 0; i < npoints; ++i) {
            i64 flats[8];
            double ws[8];
            double total = 0.0;
            for (int c = 0; c < corners; ++c) {
                double weight = 1.0;
                i64 flat = 0;
                for (int k = 0; k < D; ++k) {
                    const int upper = (c >> (D - 1 - k)) & 1;
                    const double f = fraction[i * D + k];
                    weight = weight * (upper ? f : 1.0 - f);
                    flat = flat * bshape[k] + (lower[i * D + k] + upper - bufbox.lo[k]);
                }
                if (!available[flat]) weight = 0.0;
                flats[c] = flat;
                ws[c] = weight;
                total += weight;
            }
            if (!(total > 0.0)) continue;
            for (int k = 0; k < D; ++k) out.storage.push_back(points[i * D + k] - cells(p).lo[k] + w);
            for (int c = 0; c < corners; ++c) {
                out.flat.push_back(flats[c]);
                out.weights.push_back(ws[c] / total);
            }
        }
    }

    void restriction(i64 p, std::vector<i64>& found) {
        const i64 l = level_of[p];
        Level& C = levels[l - 1];
        const Box fine = cells(p);
        Box under;
        for (int k = 0; k < D; ++k) {
            under.lo[k] = floordiv(fine.lo[k], ratio);
            under.hi[k] = floordiv(fine.hi[k], ratio) + nodal[k];
        }
        near(C, under, found);
        for (i64 m : found) {
            const i64 q = C.patches[m];
            const Box& theirs = C.own[m];
            const Box coarse_cells = cells(q);
            for (const auto& s : C.shifts) {
                Box moved = under;
                for (int k = 0; k < D; ++k) {
                    moved.lo[k] += s[k];
                    moved.hi[k] += s[k];
                }
                Box part;
                if (!overlap(moved, theirs, D, part)) continue;
                auto& r = out.restrict_rows;
                r.push_back(p);
                r.push_back(q);
                i64 region[MAXD][2];
                for (int k = 0; k < D; ++k) {
                    const i64 b0 = part.lo[k] - s[k], b1 = part.hi[k] - s[k];
                    region[k][0] = b0 * ratio;
                    region[k][1] = nodal[k] ? (b1 - 1) * ratio + 1 : b1 * ratio;
                }
                for (int k = 0; k < D; ++k) {
                    r.push_back(region[k][0] - fine.lo[k]);
                    r.push_back(region[k][1] - fine.lo[k]);
                }
                for (int k = 0; k < D; ++k) r.push_back(region[k][1] - region[k][0]);
                for (int k = 0; k < D; ++k) {
                    r.push_back(part.lo[k] - coarse_cells.lo[k]);
                    r.push_back(part.hi[k] - coarse_cells.lo[k]);
                }
                r.push_back(region[0][0]);
            }
        }
    }


    // C-order strides of a patch's storage (its points and the halo)
    void storage_strides(i64 p, i64* shape, i64* stride) const {
        Box b = own(p);
        for (int k = 0; k < D; ++k) shape[k] = b.hi[k] - b.lo[k] + 2 * width;
        stride[D - 1] = 1;
        for (int k = D - 1; k > 0; --k) stride[k - 1] = stride[k] * shape[k];
    }

    // every point of `rows`' boxes (lo, hi per axis from `at`) as flat indices
    template <class F>
    void each(const i64* box, F&& visit) const {
        i64 lo[MAXD], hi[MAXD], at[MAXD];
        for (int k = 0; k < D; ++k) {
            lo[k] = box[2 * k];
            hi[k] = box[2 * k + 1];
            at[k] = lo[k];
        }
        while (true) {
            visit(at);
            int k = D - 1;
            while (k >= 0) {
                if (++at[k] < hi[k]) break;
                at[k] = lo[k];
                --k;
            }
            if (k < 0) break;
        }
    }

    void flatten() {
        const i64 w = width;
        std::vector<i64> shape(N * MAXD), stride(N * MAXD);
        out.storage_offset.assign(N + 1, 0);
        out.buffer_offset.assign(N + 1, 0);
        for (i64 p = 0; p < N; ++p) {
            storage_strides(p, &shape[p * MAXD], &stride[p * MAXD]);
            i64 size = 1;
            for (int k = 0; k < D; ++k) size *= shape[p * MAXD + k];
            out.storage_offset[p + 1] = out.storage_offset[p] + size;
            const i64* row = &out.buffers[p * (1 + 2 * D)];
            i64 bsize = row[0] ? 1 : 0;
            if (row[0])
                for (int k = 0; k < D; ++k) bsize *= row[2 + 2 * k] - row[1 + 2 * k];
            out.buffer_offset[p + 1] = out.buffer_offset[p] + bsize;
        }
        auto at_storage = [&](i64 p, const i64* at) {
            i64 flat = out.storage_offset[p];
            for (int k = 0; k < D; ++k) flat += (at[k] + w) * stride[p * MAXD + k];
            return flat;
        };
        const int R = 2 + 4 * D;
        for (size_t r = 0; r < out.same.size() / R; ++r) {
            const i64* row = &out.same[r * R];
            const i64 t = row[0], s = row[1];
            const i64* src = row + 2;
            const i64* tgt = row + 2 + 2 * D;
            each(src, [&](const i64* at) { out.same_src.push_back(at_storage(s, at)); });
            each(tgt, [&](const i64* at) { out.same_tgt.push_back(at_storage(t, at)); });
        }
        for (size_t r = 0; r < out.coarse.size() / R; ++r) {
            const i64* row = &out.coarse[r * R];
            const i64 p = row[0], c = row[1];
            const i64* src = row + 2;
            const i64* tgt = row + 2 + 2 * D;
            const i64* brow = &out.buffers[p * (1 + 2 * D)];
            each(src, [&](const i64* at) { out.coarse_src.push_back(at_storage(c, at)); });
            each(tgt, [&](const i64* at) {
                i64 flat = 0;
                for (int k = 0; k < D; ++k) flat = flat * (brow[2 + 2 * k] - brow[1 + 2 * k]) + at[k];
                out.coarse_tgt.push_back(out.buffer_offset[p] + flat);
            });
        }
        const int corners = 1 << D;
        for (i64 p = 0; p < N; ++p) {
            for (i64 i = out.offsets[p]; i < out.offsets[p + 1]; ++i) {
                i64 flat = out.storage_offset[p];
                for (int k = 0; k < D; ++k) flat += out.storage[i * D + k] * stride[p * MAXD + k];
                out.interp_tgt.push_back(flat);
                for (int c = 0; c < corners; ++c)
                    out.interp_src.push_back(out.buffer_offset[p] + out.flat[i * corners + c]);
            }
        }
        // restriction: per coarse point the fine points it averages (or the coinciding node)
        i64 samples = 1;
        for (int k = 0; k < D; ++k) samples *= nodal[k] ? 1 : ratio;
        out.samples = samples;
        const int RR = 3 + 5 * D;
        i64 current = -1;
        for (size_t r = 0; r < out.restrict_rows.size() / RR; ++r) {
            const i64* row = &out.restrict_rows[r * RR];
            const i64 f = row[0], c = row[1];
            if (level_of[f] != current) {
                current = level_of[f];
                out.restrict_levels.push_back(static_cast<i64>(out.restrict_coarse.size()));
            }
            const i64* src = row + 2;
            const i64* tgt = row + 2 + 3 * D;
            each(tgt, [&](const i64* at) {
                out.restrict_coarse.push_back(at_storage(c, at));
                i64 base[MAXD], span[MAXD];
                for (int k = 0; k < D; ++k) {
                    base[k] = src[2 * k] + (at[k] - tgt[2 * k]) * ratio;
                    span[k] = nodal[k] ? 1 : ratio;
                }
                i64 box[2 * MAXD];
                for (int k = 0; k < D; ++k) {
                    box[2 * k] = base[k];
                    box[2 * k + 1] = base[k] + span[k];
                }
                each(box, [&](const i64* fine) { out.restrict_fine.push_back(at_storage(f, fine)); });
            });
        }
        out.restrict_levels.push_back(static_cast<i64>(out.restrict_coarse.size()));
    }

    void run() {
        setup();
        out.D = D;
        out.buffers.assign(N * (1 + 2 * D), 0);
        std::vector<i64> found;
        for (i64 p = 0; p < N; ++p) halo(p, found);
        out.offsets.push_back(static_cast<i64>(out.weights.size()) >> D);
        for (i64 l = static_cast<i64>(levels.size()) - 1; l > 0; --l)
            for (i64 p : levels[l].patches) restriction(p, found);
        if (flat_indices) flatten();
    }
};

}  // namespace

extern "C" {

void* pw_schedule(int ndim, int64_t npatches, const int64_t* level, const int64_t* boxes,
                  int64_t ratio, const int64_t* base_shape, const uint8_t* periodic,
                  const uint8_t* nodal, int64_t width, int flat) {
    Builder b;
    b.D = ndim;
    b.N = npatches;
    b.level_of = level;
    b.boxes = boxes;
    b.ratio = ratio;
    for (int k = 0; k < ndim; ++k) {
        b.base[k] = base_shape[k];
        b.periodic[k] = periodic[k] != 0;
        b.nodal[k] = nodal[k] != 0;
    }
    b.width = width;
    b.flat_indices = flat != 0;
    b.run();
    return new Schedule(std::move(b.out));
}

// rows of: same-level copies, coarse copies, interpolated points, restriction copies
void pw_sizes(void* handle, int64_t* sizes) {
    const Schedule& s = *static_cast<Schedule*>(handle);
    const int D = s.D;
    sizes[0] = static_cast<int64_t>(s.same.size()) / (2 + 4 * D);
    sizes[1] = static_cast<int64_t>(s.coarse.size()) / (2 + 4 * D);
    sizes[2] = static_cast<int64_t>(s.storage.size()) / D;
    sizes[3] = static_cast<int64_t>(s.restrict_rows.size()) / (3 + 5 * D);
}

void pw_fill(void* handle, int64_t* same, int64_t* buffers, int64_t* coarse, int64_t* offsets,
             int64_t* storage, int64_t* flat, double* weights, int64_t* restrict_rows) {
    const Schedule& s = *static_cast<Schedule*>(handle);
    auto copy = [](const auto& v, auto* to) { std::memcpy(to, v.data(), v.size() * sizeof(v[0])); };
    copy(s.same, same);
    copy(s.buffers, buffers);
    copy(s.coarse, coarse);
    copy(s.offsets, offsets);
    copy(s.storage, storage);
    copy(s.flat, flat);
    copy(s.weights, weights);
    copy(s.restrict_rows, restrict_rows);
}

// sizes of the flat indices: storage, buffers, same-level points, coarse points,
// interpolated points, restricted points, samples per restricted point, fine levels
void pw_flat_sizes(void* handle, int64_t* sizes) {
    const Schedule& s = *static_cast<Schedule*>(handle);
    sizes[0] = s.storage_offset.empty() ? 0 : s.storage_offset.back();
    sizes[1] = s.buffer_offset.empty() ? 0 : s.buffer_offset.back();
    sizes[2] = static_cast<int64_t>(s.same_src.size());
    sizes[3] = static_cast<int64_t>(s.coarse_src.size());
    sizes[4] = static_cast<int64_t>(s.interp_tgt.size());
    sizes[5] = static_cast<int64_t>(s.restrict_coarse.size());
    sizes[6] = s.samples;
    sizes[7] = static_cast<int64_t>(s.restrict_levels.size()) - 1;
}

void pw_flat_fill(void* handle, int64_t* storage_offset, int64_t* buffer_offset, int64_t* same_src,
                  int64_t* same_tgt, int64_t* coarse_src, int64_t* coarse_tgt, int64_t* interp_tgt,
                  int64_t* interp_src, int64_t* restrict_levels, int64_t* restrict_coarse,
                  int64_t* restrict_fine) {
    const Schedule& s = *static_cast<Schedule*>(handle);
    auto copy = [](const auto& v, auto* to) { std::memcpy(to, v.data(), v.size() * sizeof(v[0])); };
    copy(s.storage_offset, storage_offset);
    copy(s.buffer_offset, buffer_offset);
    copy(s.same_src, same_src);
    copy(s.same_tgt, same_tgt);
    copy(s.coarse_src, coarse_src);
    copy(s.coarse_tgt, coarse_tgt);
    copy(s.interp_tgt, interp_tgt);
    copy(s.interp_src, interp_src);
    copy(s.restrict_levels, restrict_levels);
    copy(s.restrict_coarse, restrict_coarse);
    copy(s.restrict_fine, restrict_fine);
}

void pw_free(void* handle) { delete static_cast<Schedule*>(handle); }
}
