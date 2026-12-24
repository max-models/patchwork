// The boxes of the refined levels of a 2D full rectangular non-periodic hierarchy:
// the Berger-Rigoutsos clustering of patchwork.mesh.regrid.new_boxes, for ratio 2,
// min_size 1 and no forbidden cells. The tags of the levels are packed in one flat
// boolean buffer. Masks are kept as row bitsets, so dilations, erosions and block
// coarsening touch a few words per row instead of every cell.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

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

struct BitsPool {
    std::vector<std::vector<u64>> slots;
    size_t next = 0;
    void reset() { next = 0; }
    u64* get(size_t n) {
        if (next == slots.size()) slots.emplace_back();
        std::vector<u64>& slot = slots[next++];
        if (slot.size() < n) slot.resize(n);
        return slot.data();
    }
};

thread_local BitsPool pool;

struct BitMat {
    i64 nx = 0, ny = 0, words = 0;
    u64* bits = nullptr;

    BitMat() = default;
    BitMat(i64 x, i64 y, bool zero = true)
        : nx(x), ny(y), words((y + 63) / 64),
          bits(pool.get((size_t)(x * ((y + 63) / 64)))) {
        if (zero && nx && words)
            std::memset(bits, 0, (size_t)(nx * words) * sizeof(u64));
    }

    inline u64* row(i64 i) { return bits + (size_t)(i * words); }
    inline const u64* row(i64 i) const { return bits + (size_t)(i * words); }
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
            for (i64 i = 0; i < nx; ++i) row(i)[words - 1] &= mask;
        }
    }
};

BitMat copy_mat(const BitMat& mask) {
    BitMat result(mask.nx, mask.ny, false);
    if (mask.nx && mask.words)
        std::memcpy(result.bits, mask.bits,
                    (size_t)(mask.nx * mask.words) * sizeof(u64));
    return result;
}

BitMat grow(const BitMat& mask, i64 width) {
    const i64 nx = mask.nx, ny = mask.ny, W = mask.words;
    if (width <= 0) return copy_mat(mask);
    if (width == 1) {
        BitMat result(nx, ny, false);
        // axis 0: rows
        for (i64 i = 0; i < nx; ++i) {
            const u64* row = mask.row(i);
            const u64* up = i > 0 ? mask.row(i - 1) : nullptr;
            const u64* down = i + 1 < nx ? mask.row(i + 1) : nullptr;
            u64* out = result.row(i);
            if (up && down) {
                for (i64 w = 0; w < W; ++w) out[w] = row[w] | up[w] | down[w];
            } else if (up) {
                for (i64 w = 0; w < W; ++w) out[w] = row[w] | up[w];
            } else if (down) {
                for (i64 w = 0; w < W; ++w) out[w] = row[w] | down[w];
            } else {
                for (i64 w = 0; w < W; ++w) out[w] = row[w];
            }
        }
        // axis 1: columns, in place with rolling old words
        for (i64 i = 0; i < nx; ++i) {
            u64* row = result.row(i);
            u64 previous = 0;
            for (i64 k = 0; k < W; ++k) {
                const u64 current = row[k];
                const u64 following = k + 1 < W ? row[k + 1] : 0;
                u64 v = current | (current << 1) | (current >> 1);
                if (k > 0) v |= previous >> 63;
                if (k + 1 < W) v |= following << 63;
                row[k] = v;
                previous = current;
            }
        }
        result.trim();
        return result;
    }
    BitMat result = copy_mat(mask);
    // axis 0 (rows)
    {
        const BitMat orig = copy_mat(result);
        const i64 max_d = std::min<i64>(width, nx - 1);
        for (i64 d = 1; d <= max_d; ++d) {
            for (i64 i = 0; i < nx; ++i) {
                u64* out = result.row(i);
                if (i >= d) {
                    const u64* up = orig.row(i - d);
                    for (i64 w = 0; w < W; ++w) out[w] |= up[w];
                }
                if (i + d < nx) {
                    const u64* down = orig.row(i + d);
                    for (i64 w = 0; w < W; ++w) out[w] |= down[w];
                }
            }
        }
    }
    // axis 1 (columns)
    {
        const BitMat orig = copy_mat(result);
        const i64 max_d = std::min<i64>(width, ny - 1);
        for (i64 d = 1; d <= max_d; ++d) {
            const i64 q = d >> 6, r = d & 63;
            for (i64 i = 0; i < nx; ++i) {
                const u64* src = orig.row(i);
                u64* out = result.row(i);
                for (i64 k = 0; k < W; ++k) {
                    const u64 v = src[k];
                    if (!v) continue;
                    const i64 dst = k + q;
                    if (dst >= W) break;
                    out[dst] |= v << r;
                    if (r && dst + 1 < W) out[dst + 1] |= v >> (64 - r);
                }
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
    BitMat result(mask.nx, mask.ny, false);
    for (i64 q = 0; q < mask.nx * mask.words; ++q) result.bits[q] = ~mask.bits[q];
    result.trim();
    return result;
}

BitMat shrink(const BitMat& mask, i64 width) {
    if (width <= 0) return copy_mat(mask);
    if (width == 1) {
        const i64 nx = mask.nx, ny = mask.ny, W = mask.words;
        BitMat result(nx, ny, false);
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
        const i64 top_bit = (ny - 1) & 63;
        for (i64 i = 0; i < nx; ++i) {
            u64* row = result.row(i);
            u64 previous = 0;
            for (i64 k = 0; k < W; ++k) {
                const u64 v = row[k];
                const u64 following = k + 1 < W ? row[k + 1] : 0;
                u64 left = v << 1;
                if (k > 0) left |= previous >> 63;
                else left |= 1ULL;
                u64 right = v >> 1;
                if (k + 1 < W) right |= following << 63;
                if (k == W - 1) right |= u64(1) << top_bit;
                row[k] = v & left & right;
                previous = v;
            }
        }
        result.trim();
        return result;
    }
    BitMat inv = invert(mask);
    BitMat grown = grow(inv, width);
    return invert(grown);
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

BitMat coarsen2(const BitMat& mask) {
    const i64 nx = mask.nx / 2, ny = mask.ny / 2;
    BitMat result(nx, ny, false);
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
    return result;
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

bool shrink_to_tags(const BitMat& tags, const Box2& box, Box2& out) {
    std::vector<u64> cols((size_t)tags.words, 0);
    i64 xmin = box.x1, xmax = -1;
    const i64 first_w = box.y0 >> 6, last_w = (box.y1 - 1) >> 6;
    for (i64 i = box.x0; i < box.x1; ++i) {
        const u64* row = tags.row(i);
        bool any = false;
        for (i64 w = first_w; w <= last_w; ++w) {
            const u64 v = row[w] & range_mask(w, box.y0, box.y1);
            if (v) {
                any = true;
                cols[(size_t)w] |= v;
            }
        }
        if (any) {
            if (xmin == box.x1) xmin = i;
            xmax = i;
        }
    }
    if (xmax < 0) return false;
    i64 ymin = box.y1, ymax = -1;
    for (i64 w = first_w; w <= last_w; ++w) {
        const u64 v = cols[(size_t)w];
        if (v) {
            const i64 low = w * 64 + __builtin_ctzll(v);
            const i64 high = w * 64 + 63 - __builtin_clzll(v);
            if (low < ymin) ymin = low;
            if (high > ymax) ymax = high;
        }
    }
    out = {xmin, xmax + 1, ymin, ymax + 1};
    return true;
}

void cut(const BitMat& tags, const Box2& box, int& axis, i64& offset) {
    const i64 w = box.x1 - box.x0, h = box.y1 - box.y0;
    std::vector<i64> row_sum((size_t)w, 0);
    std::vector<i64> col_sum((size_t)h, 0);
    const i64 first_w = box.y0 >> 6, last_w = (box.y1 - 1) >> 6;
    for (i64 i = 0; i < w; ++i) {
        const u64* row = tags.row(box.x0 + i);
        i64 total = 0;
        for (i64 word = first_w; word <= last_w; ++word) {
            u64 v = row[word] & range_mask(word, box.y0, box.y1);
            if (!v) continue;
            while (v) {
                const int bit = __builtin_ctzll(v);
                const i64 j = word * 64 + bit - box.y0;
                col_sum[(size_t)j]++;
                total++;
                v &= v - 1;
            }
        }
        row_sum[(size_t)i] = total;
    }
    std::vector<i64>* sig[2] = {&row_sum, &col_sum};
    // 1. a row or column without tags, nearest the middle
    bool have = false;
    i64 best_score = 0, best_axis = 0, best_k = 0;
    for (int a = 0; a < 2; ++a) {
        const i64 n = (i64)sig[a]->size();
        for (i64 k = 0; k < n; ++k) {
            if ((*sig[a])[(size_t)k] == 0) {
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
    // 2. the strongest zero crossing of the second difference
    i64 best_strength = -1, best_dist = 0;
    have = false;
    for (int a = 0; a < 2; ++a) {
        const i64 n = (i64)sig[a]->size();
        if (n < 4) continue;
        std::vector<i64> lap((size_t)(n - 2));
        for (i64 k = 0; k < n - 2; ++k)
            lap[(size_t)k] = (*sig[a])[(size_t)(k + 2)] - 2 * (*sig[a])[(size_t)(k + 1)] + (*sig[a])[(size_t)k];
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
    // 3. the middle of the longest side
    if (w >= h) { axis = 0; offset = w / 2; }
    else { axis = 1; offset = h / 2; }
}

void chop(const Box2& box, i64 max_size, std::vector<Box2>& out) {
    if (max_size <= 0) { out.push_back(box); return; }
    const i64 ex = box.x1 - box.x0, ey = box.y1 - box.y0;
    const i64 px = (ex + max_size - 1) / max_size;
    const i64 py = (ey + max_size - 1) / max_size;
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

void cluster(const BitMat& tags, const BitMat& allowed, double efficiency, i64 max_size,
             std::vector<Box2>& out) {
    std::vector<Box2> pending, found;
    pending.push_back({0, tags.nx, 0, tags.ny});
    while (!pending.empty()) {
        Box2 box = pending.back();
        pending.pop_back();
        Box2 shrunk;
        if (!shrink_to_tags(tags, box, shrunk)) continue;
        box = shrunk;
        const i64 w = box.x1 - box.x0, h = box.y1 - box.y0;
        i64 tagged = 0, allowed_count = 0;
        for (i64 i = box.x0; i < box.x1; ++i) {
            tagged += count_range(tags.row(i), box.y0, box.y1);
            allowed_count += count_range(allowed.row(i), box.y0, box.y1);
        }
        const bool fits = allowed_count == w * h;
        if ((double)tagged / (double)(w * h) >= efficiency && fits) {
            chop(box, max_size, found);
            continue;
        }
        int axis = 0;
        i64 offset = 0;
        cut(tags, box, axis, offset);
        Box2 first = box, second = box;
        if (axis == 0) {
            first.x1 = box.x0 + offset;
            second.x0 = box.x0 + offset;
        } else {
            first.y1 = box.y0 + offset;
            second.y0 = box.y0 + offset;
        }
        pending.push_back(second);
        pending.push_back(first);
    }
    std::sort(found.begin(), found.end(), box_less);
    out.insert(out.end(), found.begin(), found.end());
}

}  // namespace

extern "C" void new_boxes_2d(
    bool* tags, const int64_t* tags_shape,
    int64_t* tag_offsets, const int64_t* tag_offsets_shape,
    int64_t* shapes, const int64_t* shapes_shape,
    int64_t nlevels, int64_t ratio, double efficiency,
    int64_t buffer, int64_t nesting, int64_t max_size,
    int64_t* boxes_out, const int64_t* boxes_out_shape,
    int64_t* counts_out, const int64_t* counts_out_shape,
    int64_t capacity) {
    (void)tags_shape; (void)tag_offsets_shape; (void)shapes_shape;
    (void)boxes_out_shape; (void)counts_out_shape; (void)ratio;
    for (int64_t i = 0; i < nlevels + 1; ++i) counts_out[i] = 0;
    pool.reset();
    const u8* tag_data = reinterpret_cast<const u8*>(tags);
    // top: the highest level with a tag, plus one (fastest first: the high levels are empty)
    i64 top = 0;
    for (i64 level = nlevels - 1; level >= 0; --level) {
        const i64 x = shapes[2 * level], y = shapes[2 * level + 1];
        if (x * y && std::memchr(tag_data + tag_offsets[level], 1, (size_t)(x * y))) {
            top = level + 1;
            break;
        }
    }
    if (top == 0) return;
    std::vector<i64> sx((size_t)top + 1), sy((size_t)top + 1);
    sx[0] = shapes[0];
    sy[0] = shapes[1];
    for (i64 level = 1; level <= top; ++level) {
        sx[(size_t)level] = sx[(size_t)(level - 1)] * 2;
        sy[(size_t)level] = sy[(size_t)(level - 1)] * 2;
    }
    std::vector<BitMat> grown((size_t)top);
    for (i64 level = top - 1; level >= 0; --level) {
        const i64 x = sx[(size_t)level], y = sy[(size_t)level];
        BitMat current(x, y);
        if (level < nlevels) {
            const u8* source = tag_data + tag_offsets[level];
#if defined(__SSE2__)
            const __m128i zero = _mm_setzero_si128();
            for (i64 i = 0; i < x; ++i) {
                const u8* row = source + (size_t)(i * y);
                u64* out = current.row(i);
                i64 j = 0, k = 0;
                for (; j + 64 <= y; j += 64, ++k) {
                    u64 mask = 0;
                    for (int c = 0; c < 4; ++c) {
                        const __m128i v = _mm_loadu_si128(
                            reinterpret_cast<const __m128i*>(row + j + 16 * c));
                        const int bits =
                            (~_mm_movemask_epi8(_mm_cmpeq_epi8(v, zero))) & 0xFFFF;
                        mask |= (u64)(unsigned int)bits << (16 * c);
                    }
                    out[k] = mask;
                }
                for (; j < y; ++j)
                    if (row[j]) out[k] |= u64(1) << (j & 63);
            }
#else
            const u8* end = source + (size_t)(x * y);
            const u8* p = source;
            while (p < end) {
                const u8* found = (const u8*)std::memchr(p, 1, (size_t)(end - p));
                if (!found) break;
                const i64 offset = (i64)(found - source);
                const i64 i = offset / y;
                current.set(i, offset - i * y);
                p = found + 1;
            }
#endif
        }
        if (level + 1 < top) {
            BitMat finer = grow(grown[(size_t)(level + 1)], nesting);
            BitMat coarse = coarsen2(finer);
            for (i64 q = 0; q < x * current.words; ++q)
                current.bits[q] |= coarse.bits[q];
        }
        grown[(size_t)level] = grow(current, buffer);
    }
    BitMat covered(sx[0], sy[0]);
    for (i64 i = 0; i < sx[0]; ++i) covered.set_range(i, 0, sy[0]);
    for (i64 level = 0; level < top; ++level) {
        BitMat shrunk = shrink(covered, nesting);
        BitMat allowed(sx[(size_t)level], sy[(size_t)level], false);
        for (i64 q = 0; q < sx[(size_t)level] * allowed.words; ++q)
            allowed.bits[q] = shrunk.bits[q] & covered.bits[q];
        BitMat tagged(sx[(size_t)level], sy[(size_t)level], false);
        for (i64 q = 0; q < sx[(size_t)level] * tagged.words; ++q)
            tagged.bits[q] = allowed.bits[q] & grown[(size_t)level].bits[q];
        std::vector<Box2> coarse_boxes;
        cluster(tagged, allowed, efficiency, max_size, coarse_boxes);
        const i64 out_level = level + 1;
        const i64 count = (i64)coarse_boxes.size();
        counts_out[out_level] = count;
        const i64 cap = std::min(count, capacity);
        for (i64 k = 0; k < cap; ++k) {
            const Box2 b = coarse_boxes[(size_t)k];
            int64_t* row = boxes_out + (out_level * capacity + k) * 4;
            row[0] = b.x0 * 2;
            row[1] = b.x1 * 2;
            row[2] = b.y0 * 2;
            row[3] = b.y1 * 2;
        }
        if (count == 0) break;
        if (level + 1 < top) {
            BitMat next(sx[(size_t)(level + 1)], sy[(size_t)(level + 1)]);
            for (const Box2& b : coarse_boxes) {
                const i64 x0 = b.x0 * 2, x1 = b.x1 * 2;
                const i64 y0 = b.y0 * 2, y1 = b.y1 * 2;
                for (i64 i = x0; i < x1; ++i) next.set_range(i, y0, y1);
            }
            covered = std::move(next);
        }
    }
}
