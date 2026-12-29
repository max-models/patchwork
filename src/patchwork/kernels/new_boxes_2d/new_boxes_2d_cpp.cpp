// The boxes of the refined levels of a 2D full rectangular non-periodic hierarchy:
// the Berger-Rigoutsos clustering of patchwork.mesh.regrid.new_boxes, with any
// per-level and per-axis ratios, min_size 1 and no forbidden cells. The tags of the levels
// are packed in one flat boolean buffer. Masks are kept as row bitsets, so dilations,
// erosions and block coarsening touch a few words per row instead of every cell. The
// masks of a level cover a window around its tags, as deep levels are refined in a small
// part of the domain.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using i64 = int64_t;
using u8 = uint8_t;
using u64 = uint64_t;

inline u64 end_mask(i64 ny) {
    const i64 r = ny & 63;
    return r ? ((u64(1) << r) - 1) : ~u64(0);
}

inline u64 range_mask(i64 w, i64 y0, i64 y1) {
    const i64 start = w * 64;
    const i64 lo = std::max(y0, start) - start;
    const i64 hi = std::min(y1, start + 64) - start;
    if (lo >= hi) return 0;
    const u64 high = hi == 64 ? ~u64(0) : ((u64(1) << hi) - 1);
    return (~u64(0) << lo) & high;
}

struct BitMat {
    i64 nx = 0, ny = 0, words = 0;
    std::vector<u64> bits;

    BitMat() = default;
    BitMat(i64 x, i64 y)
        : nx(x), ny(y), words((y + 63) / 64), bits((size_t)(x * words), 0) {}

    void reset(i64 x, i64 y) {
        nx = x;
        ny = y;
        words = (y + 63) / 64;
        bits.assign((size_t)(x * words), 0);
    }

    void shape_only(i64 x, i64 y) {
        nx = x;
        ny = y;
        words = (y + 63) / 64;
        bits.resize((size_t)(x * words));
    }

    inline u64* row(i64 i) { return bits.data() + (size_t)(i * words); }
    inline const u64* row(i64 i) const { return bits.data() + (size_t)(i * words); }
    inline void set(i64 i, i64 j) { row(i)[j >> 6] |= u64(1) << (j & 63); }

    void set_range(i64 i, i64 y0, i64 y1) {
        if (y0 >= y1) return;
        u64* r = row(i);
        for (i64 w = y0 >> 6; w <= ((y1 - 1) >> 6); ++w)
            r[w] |= range_mask(w, y0, y1);
    }

    void trim() {
        if (words) {
            const u64 mask = end_mask(ny);
            if (mask == ~u64(0)) return;
            for (i64 i = 0; i < nx; ++i) row(i)[words - 1] &= mask;
        }
    }
};

void grow1_into(const BitMat& mask, BitMat& result) {
    const i64 nx = mask.nx, ny = mask.ny, W = mask.words;
    result.shape_only(nx, ny);
    for (i64 i = 0; i < nx; ++i) {
        u64* out = result.row(i);
        const u64* mid = mask.row(i);
        const u64* up = i > 0 ? mask.row(i - 1) : nullptr;
        const u64* down = i + 1 < nx ? mask.row(i + 1) : nullptr;
        u64 previous = 0;
        u64 current = mid[0] | (up ? up[0] : 0) | (down ? down[0] : 0);
        if (up && down) {
            for (i64 w = 0; w < W; ++w) {
                const u64 next = w + 1 < W
                    ? mid[w + 1] | up[w + 1] | down[w + 1] : 0;
                out[w] = current | (current << 1) | (current >> 1) |
                         (previous >> 63) | (next << 63);
                previous = current;
                current = next;
            }
        } else if (up) {
            for (i64 w = 0; w < W; ++w) {
                const u64 next = w + 1 < W ? mid[w + 1] | up[w + 1] : 0;
                out[w] = current | (current << 1) | (current >> 1) |
                         (previous >> 63) | (next << 63);
                previous = current;
                current = next;
            }
        } else if (down) {
            for (i64 w = 0; w < W; ++w) {
                const u64 next = w + 1 < W ? mid[w + 1] | down[w + 1] : 0;
                out[w] = current | (current << 1) | (current >> 1) |
                         (previous >> 63) | (next << 63);
                previous = current;
                current = next;
            }
        } else {
            for (i64 w = 0; w < W; ++w) {
                const u64 next = w + 1 < W ? mid[w + 1] : 0;
                out[w] = current | (current << 1) | (current >> 1) |
                         (previous >> 63) | (next << 63);
                previous = current;
                current = next;
            }
        }
    }
    result.trim();
}

BitMat grow(const BitMat& mask, i64 width) {
    if (width <= 0) return mask;
    if (width == 1) {
        BitMat result;
        grow1_into(mask, result);
        return result;
    }
    BitMat result = mask;
    const i64 nx = mask.nx, ny = mask.ny, W = mask.words;
    // axis 0 (rows)
    {
        const std::vector<u64> orig = result.bits;
        const i64 max_d = std::min<i64>(width, nx - 1);
        for (i64 d = 1; d <= max_d; ++d) {
            for (i64 i = 0; i < nx; ++i) {
                u64* out = result.row(i);
                const u64* src = orig.data() + (size_t)(i * W);
                if (i >= d) {
                    const u64* up = orig.data() + (size_t)((i - d) * W);
                    for (i64 w = 0; w < W; ++w) out[w] |= up[w];
                }
                if (i + d < nx) {
                    const u64* down = orig.data() + (size_t)((i + d) * W);
                    for (i64 w = 0; w < W; ++w) out[w] |= down[w];
                }
                (void)src;
            }
        }
    }
    // axis 1 (columns)
    {
        const std::vector<u64> orig = result.bits;
        const i64 max_d = std::min<i64>(width, ny - 1);
        for (i64 d = 1; d <= max_d; ++d) {
            const i64 q = d >> 6, r = d & 63;
            for (i64 i = 0; i < nx; ++i) {
                const u64* src = orig.data() + (size_t)(i * W);
                u64* out = result.row(i);
                // shift toward larger columns
                for (i64 k = 0; k < W; ++k) {
                    const u64 v = src[k];
                    if (!v) continue;
                    const i64 dst = k + q;
                    if (dst >= W) break;
                    out[dst] |= v << r;
                    if (r && dst + 1 < W) out[dst + 1] |= v >> (64 - r);
                }
                // shift toward smaller columns
                for (i64 k = W - 1; k >= 0; --k) {
                    const u64 v = src[k];
                    if (!v) continue;
                    if (k < q) break;
                    const i64 dst = k - q;
                    out[dst] |= v >> r;
                    if (r && dst - 1 >= 0) out[dst - 1] |= v << (64 - r);
                }
            }
        }
    }
    result.trim();
    return result;
}

BitMat invert(const BitMat& mask) {
    BitMat result = mask;
    for (u64& v : result.bits) v = ~v;
    result.trim();
    return result;
}

BitMat shrink(const BitMat& mask, i64 width) {
    if (width <= 0) return mask;
    if (width == 1) {
        const i64 nx = mask.nx, ny = mask.ny, W = mask.words;
        BitMat result(nx, ny);
        // axis 0: rows, outside the grid counts as inside
        for (i64 i = 0; i < nx; ++i) {
            const u64* row = mask.row(i);
            const u64* up = i > 0 ? mask.row(i - 1) : nullptr;
            const u64* down = i + 1 < nx ? mask.row(i + 1) : nullptr;
            u64* out = result.row(i);
            if (up && down) {
                for (i64 w = 0; w < W; ++w) out[w] = row[w] & up[w] & down[w];
            } else if (up) {
                for (i64 w = 0; w < W; ++w) out[w] = row[w] & up[w];
            } else if (down) {
                for (i64 w = 0; w < W; ++w) out[w] = row[w] & down[w];
            } else {
                for (i64 w = 0; w < W; ++w) out[w] = row[w];
            }
        }
        // axis 1: columns within each row, in place
        const i64 top_bit = (ny - 1) & 63;
        u64 small[16];
        std::vector<u64> large;
        u64* buffer = small;
        if (W > 16) {
            large.resize((size_t)W);
            buffer = large.data();
        }
        for (i64 i = 0; i < nx; ++i) {
            u64* row = result.row(i);
            for (i64 k = 0; k < W; ++k) {
                const u64 v = row[k];
                u64 left = v << 1;
                if (k > 0) left |= row[k - 1] >> 63;
                else left |= 1ULL;
                u64 right = v >> 1;
                if (k + 1 < W) right |= row[k + 1] << 63;
                if (k == W - 1) right |= u64(1) << top_bit;
                buffer[(size_t)k] = v & left & right;
            }
            for (i64 k = 0; k < W; ++k) row[k] = buffer[(size_t)k];
        }
        result.trim();
        return result;
    }
    BitMat inv = invert(mask);
    BitMat grown = grow(inv, width);
    return invert(grown);
}

void shrink1_into(const BitMat& mask, BitMat& result) {
    const i64 nx = mask.nx, ny = mask.ny, W = mask.words;
    result.shape_only(nx, ny);
    const i64 top_bit = (ny - 1) & 63;
    for (i64 i = 0; i < nx; ++i) {
        const u64* mid = mask.row(i);
        const u64* up = i > 0 ? mask.row(i - 1) : nullptr;
        const u64* down = i + 1 < nx ? mask.row(i + 1) : nullptr;
        u64* out = result.row(i);
        auto cword = [&](i64 w) {
            u64 v = mid[w];
            if (up) v &= up[w];
            if (down) v &= down[w];
            return v;
        };
        u64 prev = 0;
        u64 cur = cword(0);
        for (i64 k = 0; k < W; ++k) {
            const u64 next = k + 1 < W ? cword(k + 1) : 0;
            u64 left = (cur << 1) | (k > 0 ? (prev >> 63) : 1ULL);
            u64 right = (cur >> 1) | (k + 1 < W ? (next << 63) : (u64(1) << top_bit));
            out[k] = cur & left & right;
            prev = cur;
            cur = next;
        }
    }
    result.trim();
}

void grow_into(const BitMat& mask, i64 width, BitMat& result) {
    if (width <= 0) {
        result = mask;
        return;
    }
    if (width == 1) {
        grow1_into(mask, result);
        return;
    }
    result = grow(mask, width);
}

inline u64 compact_even_bits(u64 x) {
    x &= 0x5555555555555555ULL;
    x = (x | (x >> 1)) & 0x3333333333333333ULL;
    x = (x | (x >> 2)) & 0x0F0F0F0F0F0F0F0FULL;
    x = (x | (x >> 4)) & 0x00FF00FF00FF00FFULL;
    x = (x | (x >> 8)) & 0x0000FFFF0000FFFFULL;
    x = (x | (x >> 16)) & 0x00000000FFFFFFFFULL;
    return x;
}

void coarsen2_into(const BitMat& mask, BitMat& result) {
    const i64 nx = mask.nx / 2, ny = mask.ny / 2;
    result.shape_only(nx, ny);
    const i64 inW = mask.words, outW = result.words;
    for (i64 i = 0; i < nx; ++i) {
        const u64* a = mask.row(2 * i);
        const u64* b = mask.row(2 * i + 1);
        u64* out = result.row(i);
        for (i64 k = 0; k < outW; ++k) {
            const i64 j0 = 2 * k, j1 = 2 * k + 1;
            u64 v = 0;
            if (j0 < inW) {
                u64 x = a[j0] | b[j0];
                x |= x >> 1;
                v |= compact_even_bits(x);
            }
            if (j1 < inW) {
                u64 x = a[j1] | b[j1];
                x |= x >> 1;
                v |= compact_even_bits(x) << 32;
            }
            out[k] = v;
        }
    }
    result.trim();
}

void coarsen_into(const BitMat& mask, i64 rx, i64 ry, BitMat& result) {
    if (rx == 2 && ry == 2) {
        coarsen2_into(mask, result);
        return;
    }
    const i64 nx = mask.nx / rx, ny = mask.ny / ry;
    result.reset(nx, ny);
    if (nx <= 0 || ny <= 0) return;
    const i64 inW = mask.words;
    thread_local std::vector<u64> or_row;
    or_row.assign((size_t)inW, 0);
    for (i64 i = 0; i < nx; ++i) {
        std::fill(or_row.begin(), or_row.end(), 0);
        for (i64 r = 0; r < rx; ++r) {
            const u64* src = mask.row(i * rx + r);
            for (i64 w = 0; w < inW; ++w) or_row[(size_t)w] |= src[w];
        }
        u64* out = result.row(i);
        for (i64 j = 0; j < ny; ++j) {
            const i64 y0 = j * ry, y1 = y0 + ry;
            const i64 w0 = y0 >> 6, w1 = (y1 - 1) >> 6;
            bool any = false;
            for (i64 w = w0; w <= w1 && !any; ++w)
                any = (or_row[(size_t)w] & range_mask(w, y0, y1)) != 0;
            if (any) out[j >> 6] |= u64(1) << (j & 63);
        }
    }
    result.trim();
}

struct Box2 {
    i64 x0, x1, y0, y1;
};

inline bool box_less(const Box2& a, const Box2& b) {
    if (a.x0 != b.x0) return a.x0 < b.x0;
    if (a.x1 != b.x1) return a.x1 < b.x1;
    if (a.y0 != b.y0) return a.y0 < b.y0;
    return a.y1 < b.y1;
}

inline i64 count_range(const u64* row, i64 y0, i64 y1) {
    i64 count = 0;
    const i64 last = (y1 - 1) >> 6;
    for (i64 w = y0 >> 6; w <= last; ++w) {
        const u64 v = row[w] & range_mask(w, y0, y1);
        if (v) count += __builtin_popcountll(v);
    }
    return count;
}

bool shrink_to_tags(const BitMat& tags, const Box2& box, Box2& out,
                    i64& tag_count) {
    const i64 first_w = box.y0 >> 6, last_w = (box.y1 - 1) >> 6;
    i64 xmin = box.x1, xmax = -1, ymin = box.y1, ymax = -1;
    tag_count = 0;
    for (i64 i = box.x0; i < box.x1; ++i) {
        const u64* row = tags.row(i);
        bool any = false;
        for (i64 word = first_w; word <= last_w; ++word) {
            u64 v = row[word] & range_mask(word, box.y0, box.y1);
            if (!v) continue;
            any = true;
            tag_count += __builtin_popcountll(v);
            const i64 base = word * 64;
            const i64 low = base + __builtin_ctzll(v);
            const i64 high = base + 63 - __builtin_clzll(v);
            if (low < ymin) ymin = low;
            if (high > ymax) ymax = high;
        }
        if (any) {
            if (xmin == box.x1) xmin = i;
            xmax = i;
        }
    }
    if (xmax < 0) return false;
    out = {xmin, xmax + 1, ymin, ymax + 1};
    return true;
}

void fill_sums(const BitMat& tags, const Box2& box, std::vector<i64>& row_sum,
               std::vector<i64>& col_sum) {
    const i64 w = box.x1 - box.x0, h = box.y1 - box.y0;
    row_sum.assign((size_t)w, 0);
    col_sum.assign((size_t)h, 0);
    const i64 first_w = box.y0 >> 6, last_w = (box.y1 - 1) >> 6;
    for (i64 i = 0; i < w; ++i) {
        const u64* row = tags.row(box.x0 + i);
        i64 total = 0;
        for (i64 word = first_w; word <= last_w; ++word) {
            u64 v = row[word] & range_mask(word, box.y0, box.y1);
            if (!v) continue;
            total += __builtin_popcountll(v);
            while (v) {
                const int bit = __builtin_ctzll(v);
                col_sum[(size_t)(word * 64 + bit - box.y0)]++;
                v &= v - 1;
            }
        }
        row_sum[(size_t)i] = total;
    }
}

void cut_sums(const i64* row_sum, const i64* col_sum, i64 w, i64 h,
              int& axis, i64& offset) {
    const i64* sig[2] = {row_sum, col_sum};
    const i64 n_sig[2] = {w, h};
    bool have = false;
    i64 best_score = 0, best_axis = 0, best_k = 0;
    for (int a = 0; a < 2; ++a) {
        const i64 n = n_sig[a];
        for (i64 k = 0; k < n; ++k) {
            if (sig[a][k] == 0) {
                const i64 score = std::abs(2 * k - n);
                if (!have || score < best_score) {
                    have = true;
                    best_score = score;
                    best_axis = a;
                    best_k = k;
                }
            }
        }
    }
    if (have) { axis = (int)best_axis; offset = best_k; return; }
    thread_local std::vector<i64> lap;
    i64 best_strength = -1, best_dist = 0;
    have = false;
    for (int a = 0; a < 2; ++a) {
        const i64 n = n_sig[a];
        if (n < 4) continue;
        lap.resize((size_t)(n - 2));
        for (i64 k = 0; k < n - 2; ++k)
            lap[(size_t)k] = sig[a][k + 2] - 2 * sig[a][k + 1] + sig[a][k];
        for (i64 k = 0; k < n - 3; ++k) {
            if (lap[(size_t)k] * lap[(size_t)(k + 1)] < 0) {
                const i64 strength = std::llabs(lap[(size_t)(k + 1)] - lap[(size_t)k]);
                const i64 c = k + 2;
                const i64 dist = std::abs(2 * c - n);
                if (!have || strength > best_strength ||
                    (strength == best_strength && dist < best_dist)) {
                    have = true;
                    best_strength = strength;
                    best_dist = dist;
                    best_axis = a;
                    best_k = c;
                }
            }
        }
    }
    if (have) { axis = (int)best_axis; offset = best_k; return; }
    if (w >= h) { axis = 0; offset = w / 2; }
    else { axis = 1; offset = h / 2; }
}

void chop(const Box2& box, i64 max_x, i64 max_y, std::vector<Box2>& out) {
    if (max_x <= 0 && max_y <= 0) { out.push_back(box); return; }
    const i64 ex = box.x1 - box.x0, ey = box.y1 - box.y0;
    const i64 px = max_x > 0 ? (ex + max_x - 1) / max_x : 1;
    const i64 py = max_y > 0 ? (ey + max_y - 1) / max_y : 1;
    for (i64 i = 0; i < px; ++i) {
        const i64 x0 = box.x0 + ex * i / px;
        const i64 x1 = box.x0 + ex * (i + 1) / px;
        for (i64 j = 0; j < py; ++j) {
            const i64 y0 = box.y0 + ey * j / py;
            const i64 y1 = box.y0 + ey * (j + 1) / py;
            out.push_back({x0, x1, y0, y1});
        }
    }
}

void cluster(const BitMat& tags, const BitMat& allowed, double efficiency, i64 max_x,
             i64 max_y, std::vector<Box2>& out) {
    bool allowed_full = true;
    for (i64 i = 0; i < allowed.nx && allowed_full; ++i) {
        const u64* row = allowed.row(i);
        for (i64 w = 0; w < allowed.words; ++w) {
            u64 want = ~u64(0);
            if (w == allowed.words - 1) want &= end_mask(allowed.ny);
            if (row[w] != want) {
                allowed_full = false;
                break;
            }
        }
    }
    std::vector<Box2> pending, found;
    std::vector<i64> row_sum, col_sum;
    pending.push_back({0, tags.nx, 0, tags.ny});
    while (!pending.empty()) {
        Box2 original = pending.back();
        pending.pop_back();
        Box2 shrunk;
        i64 tagged = 0;
        if (!shrink_to_tags(tags, original, shrunk, tagged)) continue;
        const i64 w = shrunk.x1 - shrunk.x0, h = shrunk.y1 - shrunk.y0;
        bool fits = true;
        if (!allowed_full) {
            i64 allowed_count = 0;
            for (i64 i = shrunk.x0; i < shrunk.x1; ++i)
                allowed_count += count_range(allowed.row(i), shrunk.y0, shrunk.y1);
            fits = allowed_count == w * h;
        }
        if ((double)tagged / (double)(w * h) >= efficiency && fits) {
            chop(shrunk, max_x, max_y, found);
            continue;
        }
        fill_sums(tags, shrunk, row_sum, col_sum);
        int axis = 0;
        i64 offset = 0;
        cut_sums(row_sum.data(), col_sum.data(), w, h, axis, offset);
        Box2 first = shrunk, second = shrunk;
        if (axis == 0) {
            first.x1 = shrunk.x0 + offset;
            second.x0 = shrunk.x0 + offset;
        } else {
            first.y1 = shrunk.y0 + offset;
            second.y0 = shrunk.y0 + offset;
        }
        pending.push_back(second);
        pending.push_back(first);
    }
    std::sort(found.begin(), found.end(), box_less);
    out.insert(out.end(), found.begin(), found.end());
}

inline bool any_word(const uint64_t* words, i64 count) {
    return std::any_of(words, words + count, [](uint64_t word) { return word != 0; });
}

// Cells [x0, x1) x [y0, y1) of a level.
struct Window {
    i64 x0, x1, y0, y1;

    void widen(i64 width) { x0 -= width; x1 += width; y0 -= width; y1 += width; }

    void clip(i64 nx, i64 ny) {
        x0 = std::max<i64>(x0, 0);
        x1 = std::min(x1, nx);
        y0 = std::max<i64>(y0, 0);
        y1 = std::min(y1, ny);
    }

    void include(const Window& other) {
        x0 = std::min(x0, other.x0);
        x1 = std::max(x1, other.x1);
        y0 = std::min(y0, other.y0);
        y1 = std::max(y1, other.y1);
    }
};

// The windows of the masks, from the bounds of the tagged patches of each level. Tags, grown
// by `buffer`, stay `nesting` cells away from an edge that is not one of the domain: there
// `grow` loses nothing, and `shrink`, for which all outside is covered, is wrong only
// where no cell is tagged.
inline i64 align_down(i64 value, i64 step) {
    return (value / step) * step;
}

inline i64 align_up(i64 value, i64 step) {
    return ((value + step - 1) / step) * step;
}

std::vector<Window> windows(std::vector<Window> bounds, const std::vector<i64>& sx,
                            const std::vector<i64>& sy, const i64* ratios, i64 buffer,
                            i64 nesting) {
    std::vector<Window> result(bounds.size());
    for (size_t level = bounds.size(); level-- > 0;) {
        Window& grown = bounds[level];
        if (level + 1 < bounds.size()) {
            const i64 rx = ratios[2 * (level + 1)];
            const i64 ry = ratios[2 * (level + 1) + 1];
            Window finer = bounds[level + 1];
            finer.widen(nesting);
            finer.clip(sx[level + 1], sy[level + 1]);
            grown.include({finer.x0 / rx, (finer.x1 + rx - 1) / rx, finer.y0 / ry,
                           (finer.y1 + ry - 1) / ry});
        }
        grown.widen(buffer);
        grown.clip(sx[level], sy[level]);
        Window& window = result[level] = grown;
        window.widen(nesting);
        window.clip(sx[level], sy[level]);
        // Keep the window aligned so that coarsening a finer window starts on a word
        // and covers whole coarse cells.
        const i64 ax = level ? ratios[2 * level] : 1;
        const i64 ay = level ? 64 * ratios[2 * level + 1] : 64;
        window = {align_down(window.x0, ax), align_up(window.x1, ax),
                  align_down(window.y0, ay), align_up(window.y1, ay)};
        window.clip(sx[level], sy[level]);
    }
    return result;
}

}  // namespace

extern "C" void new_boxes_2d(
    int64_t* tag_words, const int64_t* tag_words_shape,
    int64_t* patch_word_offsets, const int64_t* patch_word_offsets_shape,
    int64_t* boxes, const int64_t* boxes_shape,
    int64_t* levels, const int64_t* levels_shape,
    int64_t* shapes, const int64_t* shapes_shape,
    int64_t nlevels, int64_t* ratios, const int64_t* ratios_shape,
    double efficiency, int64_t buffer, int64_t nesting, int64_t max_size,
    int64_t* boxes_out, const int64_t* boxes_out_shape,
    int64_t* counts_out, const int64_t* counts_out_shape,
    int64_t capacity) {
    (void)tag_words_shape; (void)patch_word_offsets_shape; (void)boxes_shape;
    (void)levels_shape; (void)shapes_shape;
    (void)boxes_out_shape; (void)counts_out_shape; (void)ratios_shape;
    for (int64_t i = 0; i < nlevels + 1; ++i) counts_out[i] = 0;
    const uint64_t* word_data = reinterpret_cast<const uint64_t*>(tag_words);
    const i64 npatches = levels_shape[0];
    i64 top = 0;
    const Window empty{INT64_MAX, 0, INT64_MAX, 0};
    std::vector<Window> bounds((size_t)nlevels, empty);
    for (i64 p = 0; p < npatches; ++p) {
        const i64 level = levels[p];
        if (level >= nlevels) continue;
        const i64 x0 = boxes[4 * p], x1 = boxes[4 * p + 1];
        const i64 y0 = boxes[4 * p + 2], y1 = boxes[4 * p + 3];
        const i64 nx = x1 - x0, ny = y1 - y0;
        if (nx <= 0 || ny <= 0) continue;
        const i64 cw = (ny + 63) >> 6;
        const uint64_t* src = word_data + patch_word_offsets[p];
        if (!any_word(src, nx * cw)) continue;
        top = std::max(top, level + 1);
        bounds[(size_t)level].include({x0, x1, y0, y1});
    }
    counts_out[0] = top;
    if (top == 0) return;
    std::vector<i64> sx((size_t)top + 1), sy((size_t)top + 1);
    sx[0] = shapes[0];
    sy[0] = shapes[1];
    for (i64 level = 1; level <= top; ++level) {
        sx[(size_t)level] = sx[(size_t)(level - 1)] * ratios[2 * level];
        sy[(size_t)level] = sy[(size_t)(level - 1)] * ratios[2 * level + 1];
    }
    bounds.resize((size_t)top);
    const std::vector<Window> window = windows(bounds, sx, sy, ratios, buffer, nesting);
    std::vector<BitMat> grown((size_t)top);
    BitMat current, finer, coarse;
    for (i64 level = top - 1; level >= 0; --level) {
        const Window& here = window[(size_t)level];
        current.reset(here.x1 - here.x0, here.y1 - here.y0);
        if (level < nlevels) {
            const i64 full_words = current.words;
            for (i64 p = 0; p < npatches; ++p) {
                if (levels[p] != level) continue;
                const i64 x0 = boxes[4 * p], x1 = boxes[4 * p + 1];
                const i64 y0 = boxes[4 * p + 2], y1 = boxes[4 * p + 3];
                const i64 nx = x1 - x0, ny = y1 - y0;
                if (nx <= 0 || ny <= 0) continue;
                const i64 cw = (ny + 63) >> 6;
                const uint64_t* src = word_data + patch_word_offsets[p];
                // a patch without tags may lie outside the window
                if (x0 < here.x0 || x1 > here.x1 || y0 < here.y0 || y1 > here.y1) {
                    if (!any_word(src, nx * cw)) continue;
                }
                const i64 wshift = (y0 - here.y0) >> 6;
                const i64 shift = y0 & 63;
                for (i64 i = 0; i < nx; ++i) {
                    const uint64_t* srow = src + i * cw;
                    u64* drow = current.row(x0 - here.x0 + i);
                    for (i64 k = 0; k < cw; ++k) {
                        const u64 value = srow[k];
                        if (!value) continue;
                        const i64 tw = wshift + k;
                        if (shift == 0) {
                            if (tw < full_words) drow[tw] |= value;
                        } else {
                            if (tw < full_words) drow[tw] |= value << shift;
                            if (tw + 1 < full_words)
                                drow[tw + 1] |= value >> (64 - shift);
                        }
                    }
                }
            }
            current.trim();
        }
        if (level + 1 < top) {
            const i64 rx = ratios[2 * (level + 1)];
            const i64 ry = ratios[2 * (level + 1) + 1];
            grow_into(grown[(size_t)(level + 1)], nesting, finer);
            coarsen_into(finer, rx, ry, coarse);
            // the finer window can reach beyond this one, by its alignment, without tags
            const Window& above = window[(size_t)(level + 1)];
            const i64 dx = above.x0 / rx - here.x0,
                      dw = (above.y0 / ry - here.y0) / 64;
            const i64 i0 = std::max<i64>(0, -dx), i1 = std::min(coarse.nx, current.nx - dx);
            const i64 w0 = std::max<i64>(0, -dw), w1 = std::min(coarse.words, current.words - dw);
            for (i64 i = i0; i < i1; ++i) {
                const u64* from = coarse.row(i);
                u64* to = current.row(i + dx) + dw;
                for (i64 w = w0; w < w1; ++w) to[w] |= from[w];
            }
        }
        grow_into(current, buffer, grown[(size_t)level]);
    }
    BitMat covered(window[0].x1 - window[0].x0, window[0].y1 - window[0].y0);
    for (i64 i = 0; i < covered.nx; ++i) covered.set_range(i, 0, covered.ny);
    BitMat allowed, tagged, next;
    for (i64 level = 0; level < top; ++level) {
        const Window& here = window[(size_t)level];
        if (nesting == 1) {
            shrink1_into(covered, allowed);
        } else {
            allowed = shrink(covered, nesting);
        }
        tagged.shape_only(covered.nx, covered.ny);
        const std::vector<u64>& fine = grown[(size_t)level].bits;
        for (size_t q = 0; q < tagged.bits.size(); ++q)
            tagged.bits[q] = allowed.bits[q] & fine[q];
        const i64 rx = ratios[2 * (level + 1)];
        const i64 ry = ratios[2 * (level + 1) + 1];
        i64 mx = -1, my = -1;
        if (max_size > 0) {
            mx = std::max<i64>(1, max_size / rx);
            my = std::max<i64>(1, max_size / ry);
        }
        std::vector<Box2> coarse_boxes;
        cluster(tagged, allowed, efficiency, mx, my, coarse_boxes);
        for (Box2& b : coarse_boxes)
            b = {b.x0 + here.x0, b.x1 + here.x0, b.y0 + here.y0, b.y1 + here.y0};
        const i64 out_level = level + 1;
        const i64 count = (i64)coarse_boxes.size();
        counts_out[out_level] = count;
        const i64 cap = std::min(count, capacity);
        for (i64 k = 0; k < cap; ++k) {
            const Box2 b = coarse_boxes[(size_t)k];
            int64_t* row = boxes_out + (out_level * capacity + k) * 4;
            row[0] = b.x0 * rx;
            row[1] = b.x1 * rx;
            row[2] = b.y0 * ry;
            row[3] = b.y1 * ry;
        }
        if (count == 0) break;
        if (level + 1 < top) {
            const Window& above = window[(size_t)(level + 1)];
            next.reset(above.x1 - above.x0, above.y1 - above.y0);
            for (const Box2& b : coarse_boxes) {
                Window box{b.x0 * rx - above.x0, b.x1 * rx - above.x0,
                           b.y0 * ry - above.y0, b.y1 * ry - above.y0};
                box.clip(next.nx, next.ny);
                for (i64 i = box.x0; i < box.x1; ++i) next.set_range(i, box.y0, box.y1);
            }
            std::swap(covered, next);
        }
    }

}
