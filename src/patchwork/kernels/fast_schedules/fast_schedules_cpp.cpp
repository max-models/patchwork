// Fast flat-index halo and restriction geometry for a whole, non-periodic domain
// with one rank per patch.  The general mesh_schedules kernel remains the
// reference for periodic, notched, split and quadratic schedules.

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
    i64 ndim, width, source_width;
    const i64* ratios;
    const i64* levels;
    const i64* boxes;
    i64 npatches;
    i64 base[D3];
    bool nodal[D3];
    std::vector<Level> level;

    const i64* ratio_of(i64 l) const { return ratios + D3 * l; }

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
            L.stamp.assign(L.count, -1);
            if (l < top)
                for (int k = 0; k < D3; ++k)
                    scale[k] *= k < (int)ndim ? ratios[3 * (l + 1) + k] : 1;
        }
    }

    // The patches of level `l` whose own box overlaps `box`, in any order.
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

    double position(i64 f, i64 level, int k) const {
        const double r = static_cast<double>(ratios[3 * level + k]);
        if (nodal[k]) return static_cast<double>(f) / r;
        return (static_cast<double>(f) + 0.5) / r - 0.5;
    }
};

inline i64 flat_of(const i64* offsets, i64 patch, i64 index) {
    i64 off = offsets[patch];
    return off >= 0 ? off + index : 0;
}

template <int D>
void fill_restriction(Mesh& mesh, const i64* offsets, const i64* ranks, i64 single_rank,
                      i64* counts, i64 restrict_capacity, i64 samples, i64* restrict_target,
                      i64* restrict_samples) {
    std::vector<i64> candidates;
    std::vector<std::vector<uint8_t>> seen(mesh.npatches);
    for (i64 f = mesh.npatches - 1; f >= 0; --f) {
        const i64 l = mesh.levels[f];
        if (l == 0) continue;
        const i64* r = mesh.ratio_of(l);
        const Box fine_store = mesh.storage(f, mesh.width);
        Box under = mesh.own(f);
        for (int k = 0; k < D; ++k) {
            under.lo[k] = mesh.boxes[(f * D3 + k) * 2] / r[k];
            under.hi[k] = mesh.boxes[(f * D3 + k) * 2 + 1] / r[k] + (mesh.nodal[k] ? 1 : 0);
        }
        mesh.near(l - 1, under, candidates);
        for (i64 c : candidates) {
            const Box theirs = mesh.own(c);
            const Box their_store = mesh.storage(c, mesh.width);
            Box part;
            if (!overlap(under, theirs, part)) continue;
            if (seen[c].empty())
                seen[c].assign(volume(their_store), 0);
            const i64 ty = their_store.hi[1] - their_store.lo[1];
            const i64 tz = their_store.hi[2] - their_store.lo[2];
            const i64 fine_rank = ranks[f];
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
                        i64 n = counts[3]++;
                        if (n >= restrict_capacity) continue;
                        if (single_rank) {
                            restrict_target[2 * n] = flat_of(offsets, c, u);
                            restrict_target[2 * n + 1] = l;
                        } else {
                            restrict_target[3 * n] = ranks[c];
                            restrict_target[3 * n + 1] = flat_of(offsets, c, u);
                            restrict_target[3 * n + 2] = l;
                        }
                        i64 y[D3] = {y0, y1, y2};
                        i64 x[D3] = {0, 0, 0};
                        i64 lo[D3], hi[D3];
                        for (int k = 0; k < D3; ++k) {
                            if (k < D) {
                                lo[k] = y[k] * r[k];
                                hi[k] = lo[k] + (mesh.nodal[k] ? 1 : r[k]);
                            } else {
                                lo[k] = fine_store.lo[k];
                                hi[k] = lo[k] + 1;
                            }
                        }
                        i64 m = 0;
                        for (x[0] = lo[0]; x[0] < hi[0]; ++x[0])
                            for (x[1] = lo[1]; x[1] < hi[1]; ++x[1])
                                for (x[2] = lo[2]; x[2] < hi[2]; ++x[2]) {
                                    if (m < samples) {
                                        i64 idx = index_in(fine_store, x);
                                        if (single_rank) {
                                            restrict_samples[n * samples + m] =
                                                flat_of(offsets, f, idx);
                                        } else {
                                            restrict_samples[2 * (n * samples + m)] = fine_rank;
                                            restrict_samples[2 * (n * samples + m) + 1] =
                                                flat_of(offsets, f, idx);
                                        }
                                    }
                                    ++m;
                                }
                    }
                    u_row += tz;
                }
                u_col += ty * tz;
            }
        }
    }
}

struct SlotKey {
    i64 patch;
    i64 index;
    i64 target;
    bool operator==(const SlotKey& other) const {
        return patch == other.patch && index == other.index &&
               target == other.target;
    }
};

struct SlotMap {
    struct Entry {
        int32_t patch;
        int32_t index;
        int32_t target;
        int32_t value;
    };

    std::vector<Entry> table;
    int64_t used = 0;

    explicit SlotMap(int64_t hint) {
        if (hint <= 0) return;
        size_t capacity = 1024;
        const size_t wanted = static_cast<size_t>(hint);
        while (capacity < wanted) capacity <<= 1;
        table.resize(capacity);
        for (auto& entry : table) entry.patch = -1;
    }

    static uint32_t hash(const SlotKey& key) {
        uint64_t h = static_cast<uint64_t>(key.patch) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<uint64_t>(key.index) + 0x9E3779B97F4A7C15ULL +
             (h << 6) + (h >> 2);
        h ^= static_cast<uint64_t>(key.target) + 0x9E3779B97F4A7C15ULL +
             (h << 6) + (h >> 2);
        return static_cast<uint32_t>((h ^ (h >> 32)) * 0x9E3779B1U);
    }

    bool find(const SlotKey& key, i64* found) const {
        const uint32_t mask = static_cast<uint32_t>(table.size() - 1);
        uint32_t at = hash(key) & mask;
        while (true) {
            const Entry& entry = table[at];
            if (entry.patch < 0) return false;
            if (entry.patch == key.patch && entry.index == key.index &&
                entry.target == key.target) {
                *found = entry.value;
                return true;
            }
            at = (at + 1) & mask;
        }
    }

    void grow() {
        std::vector<Entry> old = std::move(table);
        table.resize(old.size() * 2);
        for (auto& entry : table) entry.patch = -1;
        used = 0;
        for (const Entry& entry : old) {
            if (entry.patch < 0) continue;
            const uint32_t mask = static_cast<uint32_t>(table.size() - 1);
            const SlotKey key{entry.patch, entry.index, entry.target};
            uint32_t at = hash(key) & mask;
            while (table[at].patch >= 0) at = (at + 1) & mask;
            table[at] = entry;
            ++used;
        }
    }

    i64 insert(const SlotKey& key, i64 value) {
        if ((used + 1) * 10 >= static_cast<int64_t>(table.size()) * 7) grow();
        const uint32_t mask = static_cast<uint32_t>(table.size() - 1);
        uint32_t at = hash(key) & mask;
        while (table[at].patch >= 0) at = (at + 1) & mask;
        table[at] = Entry{static_cast<int32_t>(key.patch),
                          static_cast<int32_t>(key.index),
                          static_cast<int32_t>(key.target),
                          static_cast<int32_t>(value)};
        ++used;
        return value;
    }
};

template <int D>
void fill_halos(Mesh& mesh, const i64* offsets, const i64* source_offsets,
                const i64* ranks, i64 single_rank, i64* counts, i64 same_capacity,
                i64 interp_capacity, i64 slot_capacity, i64 columns, i64* same,
                i64* interp_target, i64* interp_slots, double* interp_weights,
                i64* slots) {
    const i64 w = mesh.width;
    constexpr i64 corners = i64(1) << D;
    std::vector<i64> candidates, coarse_patch, coarse_index, slot_of;
    // The map is only used to share slots across ranks; single-rank schedules write
    // the flat indices directly, so do not allocate its table there.
    SlotMap global_slots(single_rank ? 0 : slot_capacity);
    std::vector<uint8_t> covered;
    std::vector<i64> axis_lower[D3];
    std::vector<double> axis_fraction[D3];
    const bool level0_one = mesh.level[0].count == 1;
    const bool compact_interp =
        single_rank && mesh.level.size() == 2 && level0_one;
    const bool has_nodal = mesh.nodal[0] || mesh.nodal[1] || mesh.nodal[2];
    Box base_store{};
    i64 base_ty = 1, base_tz = 1;
    if (level0_one) {
        base_store = mesh.storage(mesh.level[0].first, mesh.source_width);
        base_ty = base_store.hi[1] - base_store.lo[1];
        base_tz = base_store.hi[2] - base_store.lo[2];
    }
    for (i64 p = 0; p < mesh.npatches; ++p) {
        const i64 l = mesh.levels[p];
        const i64* r = mesh.ratio_of(l);
        const Box own = mesh.own(p);
        const Box store = mesh.storage(p, w);
        const i64 sx = store.hi[0] - store.lo[0];
        const i64 sy = store.hi[1] - store.lo[1];
        const i64 sz = store.hi[2] - store.lo[2];
        const i64 svolume = sx * sy * sz;
        covered.assign(svolume, 0);
        const i64 same_before = counts[0];
        const i64 halo_volume = svolume - volume(own);
        i64 own_targets = 0;
        mesh.near(l, store, candidates);
        const i64 target_rank = ranks[p];
        const i64 off_p = offsets[p];
        for (i64 q : candidates) {
            if (q == p) continue;
            const Box theirs = mesh.own(q);
            const Box their_store = mesh.storage(q, w);
            Box part;
            if (!overlap(store, theirs, part)) continue;
            Box own_part;
            if (overlap(part, own, own_part)) own_targets += volume(own_part);
            const i64 ty = their_store.hi[1] - their_store.lo[1];
            const i64 tz = their_store.hi[2] - their_store.lo[2];
            const i64 source_rank = ranks[q];
            const i64 off_q = offsets[q];
            i64 t_col =
                ((part.lo[0] - store.lo[0]) * sy + (part.lo[1] - store.lo[1])) * sz +
                (part.lo[2] - store.lo[2]);
            i64 u_col = ((part.lo[0] - their_store.lo[0]) * ty +
                         (part.lo[1] - their_store.lo[1])) *
                            tz +
                        (part.lo[2] - their_store.lo[2]);
            const i64 run = part.hi[2] - part.lo[2];
            if (!has_nodal && single_rank && run == 4 && off_p >= 0 &&
                off_q >= 0) {
                for (i64 x0 = part.lo[0]; x0 < part.hi[0]; ++x0) {
                    i64 t_row = t_col, u_row = u_col;
                    for (i64 x1 = part.lo[1]; x1 < part.hi[1]; ++x1) {
                        const i64 t = t_row, u = u_row;
                        if (counts[0] + 4 <= same_capacity) {
                            const i64 n = counts[0];
                            counts[0] = n + 4;
                            covered[t] = 1;
                            covered[t + 1] = 1;
                            covered[t + 2] = 1;
                            covered[t + 3] = 1;
                            same[n] = off_p + t;
                            same[n + 1] = off_p + t + 1;
                            same[n + 2] = off_p + t + 2;
                            same[n + 3] = off_p + t + 3;
                            same[same_capacity + n] = off_q + u;
                            same[same_capacity + n + 1] = off_q + u + 1;
                            same[same_capacity + n + 2] = off_q + u + 2;
                            same[same_capacity + n + 3] = off_q + u + 3;
                        } else {
                            for (i64 i = 0; i < 4; ++i) {
                                covered[t + i] = 1;
                                i64 n = counts[0]++;
                                if (n < same_capacity) {
                                    same[n] = off_p + t + i;
                                    same[same_capacity + n] = off_q + u + i;
                                }
                            }
                        }
                        t_row += sz;
                        u_row += tz;
                    }
                    t_col += sy * sz;
                    u_col += ty * tz;
                }
                continue;
            }
            if (!has_nodal && single_rank && run == 1 && off_p >= 0 &&
                off_q >= 0) {
                for (i64 x0 = part.lo[0]; x0 < part.hi[0]; ++x0) {
                    i64 t_row = t_col, u_row = u_col;
                    for (i64 x1 = part.lo[1]; x1 < part.hi[1]; ++x1) {
                        const i64 t = t_row, u = u_row;
                        covered[t] = 1;
                        const i64 n = counts[0]++;
                        if (n < same_capacity) {
                            same[n] = off_p + t;
                            same[same_capacity + n] = off_q + u;
                        }
                        t_row += sz;
                        u_row += tz;
                    }
                    t_col += sy * sz;
                    u_col += ty * tz;
                }
                continue;
            }
            for (i64 x0 = part.lo[0]; x0 < part.hi[0]; ++x0) {
                i64 t_row = t_col, u_row = u_col;
                for (i64 x1 = part.lo[1]; x1 < part.hi[1]; ++x1) {
                    i64 t = t_row, u = u_row;
                    for (i64 x2 = part.lo[2]; x2 < part.hi[2]; ++x2, ++t, ++u) {
                        if (has_nodal) {
                            const i64 x[D3] = {x0, x1, x2};
                            bool inside = true;
                            for (int k = 0; k < D; ++k)
                                inside = inside && x[k] >= own.lo[k] &&
                                         x[k] < own.hi[k];
                            if (inside) continue;
                        }
                        covered[t] = 1;
                        i64 n = counts[0]++;
                        if (n < same_capacity) {
                            if (single_rank) {
                                same[n] = off_p >= 0 ? off_p + t : 0;
                                same[same_capacity + n] = off_q >= 0 ? off_q + u : 0;
                            } else {
                                same[4 * n] = target_rank;
                                same[4 * n + 1] = off_p >= 0 ? off_p + t : 0;
                                same[4 * n + 2] = source_rank;
                                same[4 * n + 3] = off_q >= 0 ? off_q + u : 0;
                            }
                        }
                    }
                    t_row += sz;
                    u_row += tz;
                }
                t_col += sy * sz;
                u_col += ty * tz;
            }
        }
        bool coarse_found = false;
        bool tables_found = false;
        auto build_tables = [&]() {
            for (int k = 0; k < D; ++k) {
                i64 extent = store.hi[k] - store.lo[k];
                axis_lower[k].resize(extent);
                axis_fraction[k].resize(extent);
                i64 count = mesh.level[l - 1].shape[k] + (mesh.nodal[k] ? 1 : 0);
                for (i64 idx = 0; idx < extent; ++idx) {
                    double at = mesh.position(store.lo[k] + idx, l, k);
                    i64 low = static_cast<i64>(std::floor(at));
                    i64 lower = low;
                    if (count >= 2) lower = std::min(std::max(low, i64{0}), count - 2);
                    axis_lower[k][idx] = lower;
                    axis_fraction[k][idx] = at - static_cast<double>(lower);
                }
            }
            tables_found = true;
        };
        Box buffer{};
        i64 by = 1, bz = 1;
        auto find_coarse = [&]() {
            coarse_found = true;
            for (int k = 0; k < D3; ++k) {
                if (k < D) {
                    buffer.lo[k] = floordiv(own.lo[k] - w, r[k]) - 2;
                    buffer.hi[k] = floordiv(own.hi[k] + w - 1, r[k]) + 3;
                } else {
                    buffer.lo[k] = 0;
                    buffer.hi[k] = 1;
                }
            }
            by = buffer.hi[1] - buffer.lo[1];
            bz = buffer.hi[2] - buffer.lo[2];
            const i64 bvolume = (buffer.hi[0] - buffer.lo[0]) * by * bz;
            if (!tables_found) build_tables();
            coarse_patch.assign(bvolume, -1);
            coarse_index.resize(bvolume);
            slot_of.assign(bvolume, -1);
            mesh.near(l - 1, buffer, candidates);
            for (i64 c : candidates) {
                const Box theirs = mesh.own(c);
                const Box their_store = mesh.storage(c, mesh.source_width);
                Box part;
                if (!overlap(buffer, theirs, part)) continue;
                const i64 ty = their_store.hi[1] - their_store.lo[1];
                const i64 tz = their_store.hi[2] - their_store.lo[2];
                i64 b_col = ((part.lo[0] - buffer.lo[0]) * by +
                             (part.lo[1] - buffer.lo[1])) *
                                bz +
                            (part.lo[2] - buffer.lo[2]);
                i64 u_col = ((part.lo[0] - their_store.lo[0]) * ty +
                             (part.lo[1] - their_store.lo[1])) *
                                tz +
                            (part.lo[2] - their_store.lo[2]);
                for (i64 y0 = part.lo[0]; y0 < part.hi[0]; ++y0) {
                    i64 b_row = b_col, u_row = u_col;
                    for (i64 y1 = part.lo[1]; y1 < part.hi[1]; ++y1) {
                        i64 b = b_row, u = u_row;
                        for (i64 y2 = part.lo[2]; y2 < part.hi[2]; ++y2, ++b, ++u) {
                            coarse_patch[b] = c;
                            coarse_index[b] = u;
                        }
                        b_row += bz;
                        u_row += tz;
                    }
                    b_col += by * bz;
                    u_col += ty * tz;
                }
            }
        };
        auto slot = [&](i64 b) -> i64 {
            if (slot_of[b] >= 0) return slot_of[b];
            const i64 c = coarse_patch[b];
            const i64 index = coarse_index[b];
            const SlotKey key{c, index, target_rank};
            i64 n = 0;
            if (!global_slots.find(key, &n)) {
                n = global_slots.insert(key, counts[2]++);
                if (n < slot_capacity) {
                    const i64 off_c = source_offsets[c];
                    if (single_rank) {
                        slots[n] = off_c >= 0 ? off_c + index : 0;
                    } else {
                        slots[3 * n] = ranks[c];
                        slots[3 * n + 1] = off_c >= 0 ? off_c + index : 0;
                        slots[3 * n + 2] = target_rank;
                    }
                }
            }
            slot_of[b] = n;
            return n;
        };
        if (l == 0 || (counts[0] - same_before == halo_volume && own_targets == 0)) continue;
        // the halo shell: the store box minus the patch's own box, partitioned in slabs
        for (int axis = 0; axis < D; ++axis) {
            for (int side = 0; side < 2; ++side) {
                Box slab;
                for (int k = 0; k < D3; ++k) {
                    if (k < axis) {
                        slab.lo[k] = store.lo[k];
                        slab.hi[k] = store.hi[k];
                    } else if (k == axis) {
                        if (side == 0) {
                            slab.lo[k] = store.lo[k];
                            slab.hi[k] = own.lo[k];
                        } else {
                            slab.lo[k] = own.hi[k];
                            slab.hi[k] = store.hi[k];
                        }
                    } else {
                        slab.lo[k] = own.lo[k];
                        slab.hi[k] = own.hi[k];
                    }
                }
                if (slab.lo[axis] >= slab.hi[axis]) continue;
                bool in_bounds = true;
                for (int k = 0; k < D; ++k) {
                    i64 limit = mesh.level[l].shape[k] + (mesh.nodal[k] ? 1 : 0);
                    if (slab.hi[k] <= 0 || slab.lo[k] >= limit) {
                        in_bounds = false;
                        break;
                    }
                    slab.lo[k] = std::max<i64>(slab.lo[k], 0);
                    slab.hi[k] = std::min<i64>(slab.hi[k], limit);
                    if (slab.lo[k] >= slab.hi[k]) {
                        in_bounds = false;
                        break;
                    }
                }
                if (!in_bounds) continue;
                for (int k = D; k < D3; ++k) {
                    slab.lo[k] = store.lo[k];
                    slab.hi[k] = store.lo[k] + 1;
                }
                i64 x[D3] = {0, 0, 0};
                i64 t_col = ((slab.lo[0] - store.lo[0]) * sy +
                             (slab.lo[1] - store.lo[1])) *
                                sz +
                            (slab.lo[2] - store.lo[2]);
                for (x[0] = slab.lo[0]; x[0] < slab.hi[0]; ++x[0]) {
                    i64 t_row = t_col;
                    for (x[1] = slab.lo[1]; x[1] < slab.hi[1]; ++x[1]) {
                        i64 t_here = t_row;
                        for (x[2] = slab.lo[2]; x[2] < slab.hi[2]; ++x[2], ++t_here) {
                            if (covered[t_here]) continue;
                            if (single_rank && l == 1 && level0_one) {
                                if (!tables_found) build_tables();
                                i64 lower[D3] = {0, 0, 0};
                                double fraction[D3] = {0.0, 0.0, 0.0};
                                for (int k = 0; k < D; ++k) {
                                    i64 idx = x[k] - store.lo[k];
                                    lower[k] = axis_lower[k][idx];
                                    fraction[k] = axis_fraction[k][idx];
                                }
                                const i64 base_off = source_offsets[mesh.level[0].first] >= 0
                                    ? source_offsets[mesh.level[0].first] +
                                          index_in(base_store, lower)
                                    : 0;
                                const i64 row = counts[1]++;
                                const bool store_row = row < interp_capacity;
                                if (store_row) {
                                    interp_target[row] = off_p >= 0 ? off_p + t_here : 0;
                                }
                                if (compact_interp) {
                                    if (store_row) {
                                        interp_slots[row] = base_off;
                                        for (int k = 0; k < D; ++k)
                                            interp_weights[row * D + k] = fraction[k];
                                    }
                                    continue;
                                }
                                const i64 ncols = columns;
                                const i64 step0 = base_ty * base_tz;
                                const i64 step1 = base_tz;
                                i64 offs[8];
                                double weights[8];
                                if constexpr (D == 1) {
                                    offs[0] = 0;
                                    offs[1] = 1;
                                    weights[0] = 1.0 - fraction[0];
                                    weights[1] = fraction[0];
                                } else if constexpr (D == 2) {
                                    offs[0] = 0;
                                    offs[1] = 1;
                                    offs[2] = step0;
                                    offs[3] = step0 + 1;
                                    double fx0 = 1.0 - fraction[0], fx1 = fraction[0];
                                    double fy0 = 1.0 - fraction[1], fy1 = fraction[1];
                                    weights[0] = fx0 * fy0;
                                    weights[1] = fx0 * fy1;
                                    weights[2] = fx1 * fy0;
                                    weights[3] = fx1 * fy1;
                                } else {
                                    offs[0] = 0;
                                    offs[1] = 1;
                                    offs[2] = step1;
                                    offs[3] = step1 + 1;
                                    offs[4] = step0;
                                    offs[5] = step0 + 1;
                                    offs[6] = step0 + step1;
                                    offs[7] = step0 + step1 + 1;
                                    double fx0 = 1.0 - fraction[0], fx1 = fraction[0];
                                    double fy0 = 1.0 - fraction[1], fy1 = fraction[1];
                                    double fz0 = 1.0 - fraction[2], fz1 = fraction[2];
                                    weights[0] = fx0 * fy0 * fz0;
                                    weights[1] = fx0 * fy0 * fz1;
                                    weights[2] = fx0 * fy1 * fz0;
                                    weights[3] = fx0 * fy1 * fz1;
                                    weights[4] = fx1 * fy0 * fz0;
                                    weights[5] = fx1 * fy0 * fz1;
                                    weights[6] = fx1 * fy1 * fz0;
                                    weights[7] = fx1 * fy1 * fz1;
                                }
                                if (store_row) {
                                    for (i64 m = 0; m < corners; ++m) {
                                        interp_slots[row * ncols + m] = base_off + offs[m];
                                        interp_weights[row * ncols + m] = weights[m];
                                    }
                                }
                                continue;
                            }
                            if (!coarse_found) find_coarse();
                            i64 lower[D3] = {0, 0, 0};
                            double fraction[D3] = {0.0, 0.0, 0.0};
                            for (int k = 0; k < D; ++k) {
                                i64 idx = x[k] - store.lo[k];
                                lower[k] = axis_lower[k][idx];
                                fraction[k] = axis_fraction[k][idx];
                            }
                            const i64 ncols = columns;
                            if (l == 1) {
                                const i64 row = counts[1]++;
                                const bool store_row = row < interp_capacity;
                                if (store_row) {
                                    if (single_rank) {
                                        interp_target[row] = off_p >= 0 ? off_p + t_here : 0;
                                    } else {
                                        interp_target[2 * row] = target_rank;
                                        interp_target[2 * row + 1] = off_p >= 0 ? off_p + t_here : 0;
                                    }
                                }
                                i64 base_idx = ((lower[0] - buffer.lo[0]) * by +
                                                (lower[1] - buffer.lo[1])) *
                                                   bz +
                                               (lower[2] - buffer.lo[2]);
                                for (i64 m = 0; m < corners; ++m) {
                                    i64 y0 = 0, y1 = 0, y2 = 0;
                                    double weight = 1.0;
                                    if constexpr (D == 1) {
                                        i64 bit = m & 1;
                                        weight = bit ? fraction[0] : 1.0 - fraction[0];
                                        y0 = bit;
                                    } else if constexpr (D == 2) {
                                        i64 bit0 = (m >> 1) & 1, bit1 = m & 1;
                                        weight = (bit0 ? fraction[0] : 1.0 - fraction[0]) *
                                                 (bit1 ? fraction[1] : 1.0 - fraction[1]);
                                        y0 = bit0;
                                        y1 = bit1;
                                    } else {
                                        i64 bit0 = (m >> 2) & 1, bit1 = (m >> 1) & 1,
                                            bit2 = m & 1;
                                        weight = (bit0 ? fraction[0] : 1.0 - fraction[0]) *
                                                 (bit1 ? fraction[1] : 1.0 - fraction[1]) *
                                                 (bit2 ? fraction[2] : 1.0 - fraction[2]);
                                        y0 = bit0;
                                        y1 = bit1;
                                        y2 = bit2;
                                    }
                                    i64 b = base_idx + (y0 * by + y1) * bz + y2;
                                    i64 c;
                                    if (single_rank) {
                                        i64 cp = coarse_patch[b];
                                        i64 offc = source_offsets[cp];
                                        c = offc >= 0 ? offc + coarse_index[b] : 0;
                                    } else {
                                        c = slot(b);
                                    }
                                    if (store_row) {
                                        interp_slots[row * ncols + m] = c;
                                        interp_weights[row * ncols + m] = weight;
                                    }
                                }
                            } else {
                            i64 cols[27];
                            double weights[27];
                            for (i64 c = 0; c < ncols; ++c) {
                                cols[c] = -1;
                                weights[c] = 0.0;
                            }
                            double total = 0.0;
                            i64 fallback = -1;
                            for (i64 m = 0; m < corners; ++m) {
                                i64 y[D3] = {0, 0, 0};
                                double weight = 1.0;
                                for (int k = 0; k < D; ++k) {
                                    i64 bit = (m >> (D - 1 - k)) & 1;
                                    y[k] = lower[k] + bit - buffer.lo[k];
                                    weight *= bit ? fraction[k] : 1.0 - fraction[k];
                                }
                                i64 b = (y[0] * by + y[1]) * bz + y[2];
                                if (coarse_patch[b] >= 0) {
                                    weights[m] = weight;
                                    total += weight;
                                    cols[m] = b;
                                    if (fallback < 0) fallback = b;
                                }
                            }
                            if (!(total > 0.0)) continue;
                            if (single_rank) {
                                for (i64 m = 0; m < corners; ++m)
                                    if (cols[m] >= 0) {
                                        i64 b = cols[m];
                                        i64 cp = coarse_patch[b];
                                        i64 offc = source_offsets[cp];
                                        cols[m] = offc >= 0 ? offc + coarse_index[b] : 0;
                                        weights[m] /= total;
                                    }
                                i64 fb = fallback;
                                i64 cp = coarse_patch[fb];
                                i64 offc = source_offsets[cp];
                                i64 fflat = offc >= 0 ? offc + coarse_index[fb] : 0;
                                for (i64 c = 0; c < ncols; ++c)
                                    if (cols[c] < 0) cols[c] = fflat;
                            } else {
                                for (i64 m = 0; m < corners; ++m)
                                    if (cols[m] >= 0) {
                                        cols[m] = slot(cols[m]);
                                        weights[m] /= total;
                                    }
                                fallback = slot(fallback);
                                for (i64 c = 0; c < ncols; ++c)
                                    if (cols[c] < 0) cols[c] = fallback;
                            }
                            const i64 row = counts[1]++;
                            if (row < interp_capacity) {
                                if (single_rank) {
                                    interp_target[row] = off_p >= 0 ? off_p + t_here : 0;
                                } else {
                                    interp_target[2 * row] = target_rank;
                                    interp_target[2 * row + 1] = off_p >= 0 ? off_p + t_here : 0;
                                }
                                for (i64 c = 0; c < ncols; ++c) {
                                    interp_slots[row * ncols + c] = cols[c];
                                    interp_weights[row * ncols + c] = weights[c];
                                }
                            }
                            }
                        }
                        t_row += sz;
                    }
                    t_col += sy * sz;
                }
            }
        }
    }
    counts[4] = compact_interp ? 1 : 0;
}

}  // namespace

extern "C" void fast_schedules(
    int64_t ndim, int64_t* levels, const int64_t* levels_shape, int64_t* boxes,
    const int64_t* boxes_shape, int64_t* ratios, const int64_t* ratios_shape,
    int64_t* base_shape, const int64_t* base_shape_shape, int64_t* nodal,
    const int64_t* nodal_shape,
    int64_t width, int64_t source_width, int64_t* offsets, const int64_t* offsets_shape,
    int64_t* source_offsets, const int64_t* source_offsets_shape, int64_t* ranks,
    const int64_t* ranks_shape, int64_t single_rank, int64_t skip_restrict,
    int64_t same_capacity, int64_t interp_capacity,
    int64_t slot_capacity, int64_t restrict_capacity, int64_t columns, int64_t samples,
    int64_t* counts, const int64_t* counts_shape, int64_t* same, const int64_t* same_shape,
    int64_t* interp_target, const int64_t* interp_target_shape, int64_t* interp_slots,
    const int64_t* interp_slots_shape, double* interp_weights,
    const int64_t* interp_weights_shape, int64_t* slots, const int64_t* slots_shape,
    int64_t* restrict_target, const int64_t* restrict_target_shape, int64_t* restrict_samples,
    const int64_t* restrict_samples_shape) {
    (void)boxes_shape;
    (void)ratios_shape;
    (void)base_shape_shape;
    (void)nodal_shape;
    (void)offsets_shape;
    (void)source_offsets_shape;
    (void)ranks_shape;
    (void)counts_shape;
    (void)same_shape;
    (void)interp_target_shape;
    (void)interp_slots_shape;
    (void)interp_weights_shape;
    (void)slots_shape;
    (void)restrict_target_shape;
    (void)restrict_samples_shape;
    Mesh mesh;
    mesh.ndim = ndim;
    mesh.ratios = ratios;
    mesh.width = width;
    mesh.source_width = source_width;
    mesh.levels = levels;
    mesh.boxes = boxes;
    mesh.npatches = levels_shape[0];
    for (int k = 0; k < D3; ++k) {
        mesh.base[k] = base_shape[k];
        mesh.nodal[k] = nodal[k] != 0;
    }
    for (int k = 0; k < 5; ++k) counts[k] = 0;
    if (mesh.npatches == 0) return;
    mesh.setup();
    if (ndim == 1) {
        fill_halos<1>(mesh, offsets, source_offsets, ranks, single_rank, counts,
                      same_capacity, interp_capacity, slot_capacity, columns, same,
                      interp_target, interp_slots, interp_weights, slots);
        if (!skip_restrict)
            fill_restriction<1>(mesh, offsets, ranks, single_rank, counts, restrict_capacity,
                                samples, restrict_target, restrict_samples);
    } else if (ndim == 2) {
        fill_halos<2>(mesh, offsets, source_offsets, ranks, single_rank, counts,
                      same_capacity, interp_capacity, slot_capacity, columns, same,
                      interp_target, interp_slots, interp_weights, slots);
        if (!skip_restrict)
            fill_restriction<2>(mesh, offsets, ranks, single_rank, counts, restrict_capacity,
                                samples, restrict_target, restrict_samples);
    } else {
        fill_halos<3>(mesh, offsets, source_offsets, ranks, single_rank, counts,
                      same_capacity, interp_capacity, slot_capacity, columns, same,
                      interp_target, interp_slots, interp_weights, slots);
        if (!skip_restrict)
            fill_restriction<3>(mesh, offsets, ranks, single_rank, counts, restrict_capacity,
                                samples, restrict_target, restrict_samples);
    }
}
