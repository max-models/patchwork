// The geometry of the halo exchange and the restriction of one field on a patch
// hierarchy, as rows of point indices: the C++ version of the mesh_schedules kernel
// (mesh_schedules_pyccel.py has the same algorithm, arguments and results, and
// documents them).
//
// A point of a patch is numbered by its index in the patch's storage box: its own
// points (cells, or nodes along the nodal axes) with `width` more on every side,
// in C order. The patches come ordered by level and then box, as
// AMRHierarchy.patches; three axes always (1D and 2D with one cell along the others).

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

// the index of point `x` in box `b` (C order)
inline i64 index_in(const Box& b, const i64* x) {
    return ((x[0] - b.lo[0]) * (b.hi[1] - b.lo[1]) + (x[1] - b.lo[1])) * (b.hi[2] - b.lo[2]) +
           (x[2] - b.lo[2]);
}

// every point of box `b`, in C order
template <typename F>
inline void each_point(const Box& b, F&& visit) {
    i64 x[D3];
    for (x[0] = b.lo[0]; x[0] < b.hi[0]; ++x[0])
        for (x[1] = b.lo[1]; x[1] < b.hi[1]; ++x[1])
            for (x[2] = b.lo[2]; x[2] < b.hi[2]; ++x[2]) visit(x);
}

struct Level {
    i64 first = 0, count = 0;  // the level's patches: first .. first + count
    i64 shape[D3] = {1, 1, 1};  // cells of the level
    i64 scale[D3] = {1, 1, 1};  // cells of the level in one of the base
    i64 size[D3] = {1, 1, 1};   // bin extent per axis
    i64 nbins[D3] = {1, 1, 1};
    std::vector<i64> start, members;  // the bins as CSR: patch positions in the level
    std::vector<i64> stamp;
    i64 query = 0;
    std::vector<i64> shifts;  // periodic images, three entries each
};

struct Mesh {
    i64 ndim, width, source_width;
    const i64* ratios;  // (levels, 3): cells of a level along one of the level below
    const i64* levels;
    const i64* boxes;
    i64 npatches;
    i64 base[D3];
    bool periodic[D3], nodal[D3];
    std::vector<Level> level;
    std::vector<uint8_t> domain;  // the base cells of the level-0 patches
    bool whole = true;

    const i64* ratio(i64 l) const { return ratios + D3 * l; }

    Box own(i64 p) const {
        Box b;
        for (int k = 0; k < D3; ++k) {
            b.lo[k] = boxes[(p * D3 + k) * 2];
            b.hi[k] = boxes[(p * D3 + k) * 2 + 1] + nodal[k];
        }
        return b;
    }

    Box storage(i64 p, i64 w) const {
        Box b = own(p);
        for (int k = 0; k < ndim; ++k) {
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
                for (i64 d = lo[2]; d <= hi[2]; ++d) visit((a * L.nbins[1] + c) * L.nbins[2] + d);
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
        for (i64 l = 0; l <= top; ++l) {
            Level& L = level[l];
            i64 total = 1;
            for (int k = 0; k < D3; ++k) {
                if (l > 0 && k < ndim) L.scale[k] = level[l - 1].scale[k] * ratio(l)[k];
                L.shape[k] = k < ndim ? base[k] * L.scale[k] : 1;
                i64 extent = 0;  // the mean extent of the level's patches, rounded up
                for (i64 m = 0; m < L.count; ++m) {
                    Box b = own(L.first + m);
                    extent += b.hi[k] - b.lo[k];
                }
                L.size[k] = L.count ? std::max<i64>(1, (extent + L.count - 1) / L.count) : 1;
            }
            // at most about four bins per patch: a sparse fine level needs no more
            while (true) {
                total = 1;
                for (int k = 0; k < D3; ++k) {
                    L.nbins[k] = (L.shape[k] + nodal[k] - 1) / L.size[k] + 1;
                    total *= L.nbins[k];
                }
                if (total <= 4 * L.count + 64) break;
                for (int k = 0; k < ndim; ++k) L.size[k] *= 2;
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
            // shifts by periods on the periodic axes, axis 0 slowest: more than one period
            // where the halo (or the coarse points the interpolation of the level above
            // looks for, `reach` beyond the domain) is wider than the axis
            i64 periods[D3];
            for (int k = 0; k < D3; ++k) {
                const i64 r = ratio(std::min(l + 1, top))[k];
                const i64 reach = std::max(width, (width + r - 1) / r + 3);
                periods[k] = periodic[k] ? (L.shape[k] + nodal[k] + reach - 1) / L.shape[k] : 0;
            }
            for (i64 a = -periods[0]; a <= periods[0]; ++a)
                for (i64 c = -periods[1]; c <= periods[1]; ++c)
                    for (i64 d = -periods[2]; d <= periods[2]; ++d) {
                        L.shifts.push_back(a * L.shape[0]);
                        L.shifts.push_back(c * L.shape[1]);
                        L.shifts.push_back(d * L.shape[2]);
                    }
        }
        domain.assign(base[0] * base[1] * base[2], 0);
        const Level& L0 = level[0];
        Box whole_box{{0, 0, 0}, {base[0], base[1], base[2]}};
        for (i64 m = 0; m < L0.count; ++m) {
            Box cells = own(L0.first + m);
            for (int k = 0; k < D3; ++k) cells.hi[k] -= nodal[k];
            each_point(cells, [&](const i64* x) { domain[index_in(whole_box, x)] = 1; });
        }
        for (uint8_t v : domain) whole = whole && v;
    }

    // the patches of level `l` that may overlap `box` or a periodic image of it, in order
    void near(i64 l, const Box& box, std::vector<i64>& found) {
        Level& L = level[l];
        found.clear();
        ++L.query;
        for (size_t s = 0; s < L.shifts.size(); s += 3) {
            Box image = box;
            for (int k = 0; k < D3; ++k) {
                image.lo[k] -= L.shifts[s + k];
                image.hi[k] -= L.shifts[s + k];
            }
            each_bin(L, image, [&](i64 b) {
                for (i64 j = L.start[b]; j < L.start[b + 1]; ++j) {
                    i64 m = L.members[j];
                    if (L.stamp[m] != L.query) {
                        L.stamp[m] = L.query;
                        found.push_back(L.first + m);
                    }
                }
            });
        }
        std::sort(found.begin(), found.end());
    }

    // whether point `x` of level `l` is in the domain (a node if a cell around it is)
    bool in_domain(i64 l, const i64* x) const {
        const Level& L = level[l];
        if (whole) {
            for (int k = 0; k < ndim; ++k)
                if (!periodic[k] && (x[k] < 0 || x[k] >= L.shape[k] + nodal[k])) return false;
            return true;
        }
        Box whole_box{{0, 0, 0}, {base[0], base[1], base[2]}};
        for (int c = 0; c < 8; ++c) {
            bool valid = true;
            i64 cell[D3];
            for (int k = 0; k < D3; ++k) {
                i64 bit = (c >> (2 - k)) & 1;
                if (bit && !nodal[k]) {
                    valid = false;
                    break;
                }
                i64 v = x[k] - bit;
                if (periodic[k]) {
                    v = ((v % L.shape[k]) + L.shape[k]) % L.shape[k];
                } else if (v < 0 || v >= L.shape[k]) {
                    valid = false;
                    break;
                }
                cell[k] = floordiv(v, L.scale[k]);
                if (k >= ndim) cell[k] = 0;
            }
            if (valid && domain[index_in(whole_box, cell)]) return true;
        }
        return false;
    }

    // where index `f` of level `l` along axis `k` sits in the cells (or nodes) of the level below
    double position(i64 l, i64 f, int k) const {
        const double r = static_cast<double>(ratio(l)[k]);
        if (nodal[k]) return static_cast<double>(f) / r;
        return (static_cast<double>(f) + 0.5) / r - 0.5;
    }
};

struct Outputs {
    i64* counts;
    i64* same;
    i64 same_capacity;
    i64* interp_target;
    i64* interp_slots;
    double* interp_weights;
    i64 interp_capacity, columns;
    i64* slots;
    i64 slot_capacity;
    i64* restrict_target;
    i64* restrict_samples;
    i64 restrict_capacity, samples;
};

template <int D>
bool in_domain_dim(const Mesh& mesh, i64 l, const i64* x) {
    const Level& L = mesh.level[l];
    if (mesh.whole) {
        for (int k = 0; k < D; ++k)
            if (!mesh.periodic[k] && (x[k] < 0 || x[k] >= L.shape[k] + mesh.nodal[k]))
                return false;
        return true;
    }
    Box whole_box{{0, 0, 0}, {mesh.base[0], mesh.base[1], mesh.base[2]}};
    for (int c = 0; c < (1 << D); ++c) {
        bool valid = true;
        i64 cell[D3] = {0, 0, 0};
        for (int k = 0; k < D3; ++k) {
            i64 bit = (c >> (D - 1 - k)) & 1;
            if (bit && !mesh.nodal[k]) {
                valid = false;
                break;
            }
            i64 v = x[k] - bit;
            if (mesh.periodic[k]) {
                v = ((v % L.shape[k]) + L.shape[k]) % L.shape[k];
            } else if (v < 0 || v >= L.shape[k]) {
                valid = false;
                break;
            }
            cell[k] = k < D ? floordiv(v, L.scale[k]) : 0;
        }
        if (valid && mesh.domain[index_in(whole_box, cell)]) return true;
    }
    return false;
}

template <int D, bool Q>
void halos_dim(Mesh& mesh, i64 only_level, Outputs& out) {
    const i64 w = mesh.width;
    constexpr i64 corners = i64(1) << D;
    constexpr i64 points = (D == 1 ? 3 : (D == 2 ? 9 : 27));
    std::vector<i64> candidates, from_patch, from_index, coarse_patch, coarse_index, slot_of;
    for (i64 p = 0; p < mesh.npatches; ++p) {
        const i64 l = mesh.levels[p];
        if (only_level >= 0 && l != only_level) continue;
        const Box own = mesh.own(p);
        const Box store = mesh.storage(p, w);
        const i64 sx = store.hi[0] - store.lo[0];
        const i64 sy = store.hi[1] - store.lo[1];
        const i64 sz = store.hi[2] - store.lo[2];
        const i64 svolume = sx * sy * sz;
        // the patches of the level over each halo point: the last of them in order
        from_patch.assign(svolume, -1);
        from_index.resize(svolume);
        mesh.near(l, store, candidates);
        const Level& L = mesh.level[l];
        for (i64 q : candidates) {
            const Box theirs = mesh.own(q);
            const Box their_store = mesh.storage(q, w);
            for (size_t sh = 0; sh < L.shifts.size(); sh += 3) {
                const i64* shift = &L.shifts[sh];
                if (q == p && !shift[0] && !shift[1] && !shift[2]) continue;
                Box image = theirs, part;
                for (int k = 0; k < D3; ++k) {
                    image.lo[k] += shift[k];
                    image.hi[k] += shift[k];
                }
                if (!overlap(store, image, part)) continue;
                const i64 ty = their_store.hi[1] - their_store.lo[1];
                const i64 tz = their_store.hi[2] - their_store.lo[2];
                i64 t_col =
                    ((part.lo[0] - store.lo[0]) * sy + (part.lo[1] - store.lo[1])) * sz +
                    (part.lo[2] - store.lo[2]);
                i64 u_col = ((part.lo[0] - shift[0] - their_store.lo[0]) * ty +
                             (part.lo[1] - shift[1] - their_store.lo[1])) *
                                tz +
                            (part.lo[2] - shift[2] - their_store.lo[2]);
                for (i64 x0 = part.lo[0]; x0 < part.hi[0]; ++x0) {
                    i64 t_row = t_col, u_row = u_col;
                    for (i64 x1 = part.lo[1]; x1 < part.hi[1]; ++x1) {
                        i64 t = t_row, u = u_row;
                        for (i64 x2 = part.lo[2]; x2 < part.hi[2]; ++x2, ++t, ++u) {
                            from_patch[t] = q;
                            from_index[t] = u;
                        }
                        t_row += sz;
                        u_row += tz;
                    }
                    t_col += sy * sz;
                    u_col += ty * tz;
                }
            }
        }
        // the coarse points the interpolation may need, found on first use
        bool coarse_found = false;
        Box buffer{};
        i64 by = 1, bz = 1;
        auto find_coarse = [&]() {
            coarse_found = true;
            for (int k = 0; k < D3; ++k) {
                if (k < D) {
                    const i64 r = mesh.ratio(l)[k];
                    buffer.lo[k] = floordiv(own.lo[k] - w, r) - 2;
                    buffer.hi[k] = floordiv(own.hi[k] + w - 1, r) + 3;
                } else {
                    buffer.lo[k] = 0;
                    buffer.hi[k] = 1;
                }
            }
            by = buffer.hi[1] - buffer.lo[1];
            bz = buffer.hi[2] - buffer.lo[2];
            const i64 bvolume = (buffer.hi[0] - buffer.lo[0]) * by * bz;
            coarse_patch.assign(bvolume, -1);
            coarse_index.resize(bvolume);
            slot_of.assign(bvolume, -1);
            mesh.near(l - 1, buffer, candidates);
            const Level& C = mesh.level[l - 1];
            for (i64 c : candidates) {
                const Box theirs = mesh.own(c);
                const Box their_store = mesh.storage(c, mesh.source_width);
                for (size_t sh = 0; sh < C.shifts.size(); sh += 3) {
                    const i64* shift = &C.shifts[sh];
                    Box image = theirs, part;
                    for (int k = 0; k < D3; ++k) {
                        image.lo[k] += shift[k];
                        image.hi[k] += shift[k];
                    }
                    if (!overlap(buffer, image, part)) continue;
                    const i64 ty = their_store.hi[1] - their_store.lo[1];
                    const i64 tz = their_store.hi[2] - their_store.lo[2];
                    i64 b_col =
                        ((part.lo[0] - buffer.lo[0]) * by + (part.lo[1] - buffer.lo[1])) * bz +
                        (part.lo[2] - buffer.lo[2]);
                    i64 u_col = ((part.lo[0] - shift[0] - their_store.lo[0]) * ty +
                                 (part.lo[1] - shift[1] - their_store.lo[1])) *
                                    tz +
                                (part.lo[2] - shift[2] - their_store.lo[2]);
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
            }
        };
        auto slot = [&](i64 b) {
            if (slot_of[b] < 0) {
                i64 n = out.counts[2]++;
                slot_of[b] = n;
                if (n < out.slot_capacity) {
                    out.slots[3 * n] = p;
                    out.slots[3 * n + 1] = coarse_patch[b];
                    out.slots[3 * n + 2] = coarse_index[b];
                }
            }
            return slot_of[b];
        };
        i64 t_here = 0;
        i64 x[D3] = {store.lo[0], store.lo[1], store.lo[2]};
        for (x[0] = store.lo[0]; x[0] < store.hi[0]; ++x[0])
            for (x[1] = store.lo[1]; x[1] < store.hi[1]; ++x[1])
                for (x[2] = store.lo[2]; x[2] < store.hi[2]; ++x[2], ++t_here) {
                    bool inside = true;
                    for (int k = 0; k < D; ++k)
                        inside = inside && x[k] >= own.lo[k] && x[k] < own.hi[k];
                    if (inside) continue;
                    if (from_patch[t_here] >= 0) {
                        i64 n = out.counts[0]++;
                        if (n < out.same_capacity) {
                            out.same[4 * n] = p;
                            out.same[4 * n + 1] = t_here;
                            out.same[4 * n + 2] = from_patch[t_here];
                            out.same[4 * n + 3] = from_index[t_here];
                        }
                        continue;
                    }
                    if (l == 0 || !in_domain_dim<D>(mesh, l, x)) continue;
                    if (!coarse_found) find_coarse();
                    i64 lower[D3] = {0, 0, 0}, first[D3] = {0, 0, 0};
                    double fraction[D3] = {0.0, 0.0, 0.0}, lagrange[D3][3] = {};
                    for (int k = 0; k < D; ++k) {
                        double at = mesh.position(l, x[k], k);
                        i64 low = static_cast<i64>(std::floor(at));
                        i64 count = mesh.level[l - 1].shape[k] + mesh.nodal[k];
                        lower[k] = low;
                        if (!mesh.periodic[k] && count >= 2)
                            lower[k] = std::min(std::max(low, i64{0}), count - 2);
                        fraction[k] = at - static_cast<double>(lower[k]);
                        if constexpr (Q) {
                            i64 f = (at - static_cast<double>(low) <= 0.5) ? low - 1 : low;
                            if (!mesh.periodic[k] && count >= 3)
                                f = std::min(std::max(f, i64{0}), count - 3);
                            first[k] = f;
                            double u = at - static_cast<double>(f);
                            lagrange[k][0] = 0.5 * (u - 1.0) * (u - 2.0);
                            lagrange[k][1] = -u * (u - 2.0);
                            lagrange[k][2] = 0.5 * u * (u - 1.0);
                        }
                    }
                    const i64 row = out.counts[1];
                    i64 cols[27];
                    double weights[27];
                    const i64 ncols = Q ? points : corners;
                    if (row < out.interp_capacity) {
                        out.interp_target[2 * row] = p;
                        out.interp_target[2 * row + 1] = t_here;
                    }
                    bool complete = false;
                    if constexpr (Q) {
                        for (i64 c = 0; c < ncols; ++c) {
                            cols[c] = -1;
                            weights[c] = 0.0;
                        }
                        complete = true;
                        for (i64 m = 0; m < points && complete; ++m) {
                            i64 y[D3] = {0, 0, 0};
                            i64 rest = m;
                            for (int k = D - 1; k >= 0; --k) {
                                y[k] = first[k] + rest % 3 - buffer.lo[k];
                                rest /= 3;
                            }
                            complete = coarse_patch[(y[0] * by + y[1]) * bz + y[2]] >= 0;
                        }
                        if (complete) {
                            for (i64 m = 0; m < points; ++m) {
                                i64 y[D3] = {0, 0, 0}, digits[D3] = {0, 0, 0};
                                i64 rest = m;
                                for (int k = D - 1; k >= 0; --k) {
                                    digits[k] = rest % 3;
                                    rest /= 3;
                                    y[k] = first[k] + digits[k] - buffer.lo[k];
                                }
                                double weight = 1.0;
                                for (int k = 0; k < D; ++k) weight *= lagrange[k][digits[k]];
                                i64 b = (y[0] * by + y[1]) * bz + y[2];
                                cols[m] = slot(b);
                                weights[m] = weight;
                            }
                        }
                    }
                    if (!complete) {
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
                            } else {
                                weights[m] = 0.0;
                                cols[m] = -1;
                            }
                        }
                        if (!(total > 0.0)) continue;
                        for (i64 m = 0; m < corners; ++m)
                            if (cols[m] >= 0) {
                                cols[m] = slot(cols[m]);
                                weights[m] /= total;
                            }
                        fallback = slot(fallback);
                        for (i64 c = 0; c < ncols; ++c)
                            if (cols[c] < 0) cols[c] = fallback;
                    }
                    out.counts[1] = row + 1;
                    if (row < out.interp_capacity) {
                        for (i64 c = 0; c < ncols; ++c) {
                            out.interp_slots[row * out.columns + c] = cols[c];
                            out.interp_weights[row * out.columns + c] = weights[c];
                        }
                    }
                }
    }
}

void halos(Mesh& mesh, i64 quadratic, i64 only_level, Outputs& out) {
    if (mesh.ndim == 1) {
        if (quadratic) halos_dim<1, true>(mesh, only_level, out);
        else halos_dim<1, false>(mesh, only_level, out);
    } else if (mesh.ndim == 2) {
        if (quadratic) halos_dim<2, true>(mesh, only_level, out);
        else halos_dim<2, false>(mesh, only_level, out);
    } else {
        if (quadratic) halos_dim<3, true>(mesh, only_level, out);
        else halos_dim<3, false>(mesh, only_level, out);
    }
}

void restriction(Mesh& mesh, Outputs& out) {
    const int D = static_cast<int>(mesh.ndim);
    std::vector<i64> candidates;
    for (i64 f = 0; f < mesh.npatches; ++f) {
        const i64 l = mesh.levels[f];
        if (l == 0) continue;
        const i64* r = mesh.ratio(l);
        const Box fine_store = mesh.storage(f, mesh.width);
        Box under = mesh.own(f);
        for (int k = 0; k < D; ++k) {
            under.lo[k] = mesh.boxes[(f * D3 + k) * 2] / r[k];
            under.hi[k] = mesh.boxes[(f * D3 + k) * 2 + 1] / r[k] + mesh.nodal[k];
        }
        mesh.near(l - 1, under, candidates);
        const Level& C = mesh.level[l - 1];
        for (i64 c : candidates) {
            const Box theirs = mesh.own(c);
            const Box their_store = mesh.storage(c, mesh.width);
            for (size_t s = 0; s < C.shifts.size(); s += 3) {
                const i64* shift = &C.shifts[s];
                Box image = under, part;
                for (int k = 0; k < D3; ++k) {
                    image.lo[k] += shift[k];
                    image.hi[k] += shift[k];
                }
                if (!overlap(image, theirs, part)) continue;
                each_point(part, [&](const i64* y) {
                    i64 n = out.counts[3]++;
                    if (n >= out.restrict_capacity) return;
                    out.restrict_target[3 * n] = c;
                    out.restrict_target[3 * n + 1] = index_in(their_store, y);
                    out.restrict_target[3 * n + 2] = f;
                    // the fine points: the coinciding one along nodal axes, r[k] along the others
                    i64 lo[D3], hi[D3];
                    for (int k = 0; k < D3; ++k) {
                        i64 back = y[k] - shift[k];
                        lo[k] = k < D ? back * r[k] : back;
                        hi[k] = (k < D && !mesh.nodal[k]) ? lo[k] + r[k] : lo[k] + 1;
                    }
                    i64 m = 0;
                    i64 x[D3];
                    for (x[0] = lo[0]; x[0] < hi[0]; ++x[0])
                        for (x[1] = lo[1]; x[1] < hi[1]; ++x[1])
                            for (x[2] = lo[2]; x[2] < hi[2]; ++x[2])
                                out.restrict_samples[n * out.samples + m++] = index_in(fine_store, x);
                });
            }
        }
    }
}

}  // namespace

extern "C" void mesh_schedules(
    int64_t what, int64_t ndim, int64_t* levels, const int64_t* levels_shape, int64_t* boxes,
    const int64_t* boxes_shape, int64_t* ratios, const int64_t* ratios_shape, int64_t* base_shape,
    const int64_t* base_shape_shape,
    int64_t* periodic, const int64_t* periodic_shape, int64_t* nodal, const int64_t* nodal_shape,
    int64_t width, int64_t source_width, int64_t quadratic, int64_t only_level, int64_t* counts,
    const int64_t* counts_shape, int64_t* same, const int64_t* same_shape, int64_t* interp_target,
    const int64_t* interp_target_shape, int64_t* interp_slots, const int64_t* interp_slots_shape,
    double* interp_weights, const int64_t* interp_weights_shape, int64_t* slots,
    const int64_t* slots_shape, int64_t* restrict_target, const int64_t* restrict_target_shape,
    int64_t* restrict_samples, const int64_t* restrict_samples_shape) {
    (void)boxes_shape;
    (void)ratios_shape;
    (void)base_shape_shape;
    (void)periodic_shape;
    (void)nodal_shape;
    (void)counts_shape;
    (void)interp_target_shape;
    (void)interp_weights_shape;
    (void)restrict_target_shape;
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
        mesh.periodic[k] = periodic[k] != 0;
        mesh.nodal[k] = nodal[k] != 0;
    }
    for (int k = 0; k < 4; ++k) counts[k] = 0;
    if (mesh.npatches == 0) return;
    mesh.setup();
    Outputs out{counts,
                same,
                same_shape[0],
                interp_target,
                interp_slots,
                interp_weights,
                interp_slots_shape[0],
                interp_slots_shape[1],
                slots,
                slots_shape[0],
                restrict_target,
                restrict_samples,
                restrict_samples_shape[0],
                restrict_samples_shape[1]};
    if (what & 1) halos(mesh, quadratic, only_level, out);
    if (what & 2) restriction(mesh, out);
}
