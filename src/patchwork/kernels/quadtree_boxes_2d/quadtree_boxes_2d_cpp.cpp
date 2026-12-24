// The full-domain rectangular 2D non-periodic quadtree blocks (ratio 2):
// for each level and each aligned block of block_size cells of the new level
// (size = block_size / 2 cells of the level below) whether it holds a grown
// tag or the nesting margin of a finer block. Bit matrices as in new_boxes_2d.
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
            for (i64 i = 0; i < nx; ++i) row(i)[words - 1] &= mask;
        }
    }
};

BitMat from_bool(const u8* src, i64 nx, i64 ny) {
    BitMat result(nx, ny);
    for (i64 i = 0; i < nx; ++i) {
        const u8* p = src + (size_t)(i * ny);
        const u8* end = p + ny;
        while (p < end) {
            const u8* found = (const u8*)std::memchr(p, 1, (size_t)(end - p));
            if (!found) break;
            const i64 j = (i64)(found - (src + (size_t)(i * ny)));
            result.set(i, j);
            p = found + 1;
        }
    }
    return result;
}

BitMat grow(const BitMat& mask, i64 width) {
    BitMat result = mask;
    if (width <= 0) return result;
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
        std::vector<u64> buffer((size_t)W);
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
    BitMat result(nx, ny);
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


inline i64 count_range(const u64* row, i64 y0, i64 y1) {
    i64 count = 0;
    const i64 last = (y1 - 1) >> 6;
    for (i64 w = y0 >> 6; w <= last; ++w) {
        const u64 v = row[w] & range_mask(w, y0, y1);
        if (v) count += __builtin_popcountll(v);
    }
    return count;
}

inline bool any_bits(const BitMat& m) {
    for (u64 v : m.bits) if (v) return true;
    return false;
}

BitMat blocks_of(const BitMat& mask, i64 size) {
    const i64 bx = mask.nx / size, by = mask.ny / size;
    BitMat result(bx, by);
    for (i64 i = 0; i < bx; ++i) {
        u64* out = result.row(i);
        for (i64 j = 0; j < by; ++j) {
            bool hit = false;
            const i64 y0 = j * size, y1 = y0 + size;
            for (i64 ii = i * size; ii < (i + 1) * size && !hit; ++ii) {
                const u64* row = mask.row(ii);
                if (count_range(row, y0, y1) > 0) hit = true;
            }
            if (hit) out[j >> 6] |= u64(1) << (j & 63);
        }
    }
    return result;
}

BitMat expand_blocks(const BitMat& blocks, i64 size, i64 nx, i64 ny) {
    BitMat result(nx, ny);
    for (i64 i = 0; i < blocks.nx; ++i) {
        const u64* row = blocks.row(i);
        for (i64 j = 0; j < blocks.ny; ++j) {
            if (!((row[j >> 6] >> (j & 63)) & 1)) continue;
            for (i64 ii = i * size; ii < (i + 1) * size; ++ii)
                result.set_range(ii, j * size, (j + 1) * size);
        }
    }
    return result;
}

inline BitMat bit_or(const BitMat& a, const BitMat& b) {
    BitMat result = a;
    for (size_t k = 0; k < result.bits.size(); ++k) result.bits[k] |= b.bits[k];
    return result;
}

}  // namespace

extern "C" void quadtree_boxes_2d(
    bool* tags, const int64_t* tags_shape,
    int64_t* tag_offsets, const int64_t* tag_offsets_shape,
    int64_t* shapes, const int64_t* shapes_shape,
    int64_t nlevels, int64_t block_size, int64_t buffer, int64_t nesting,
    int64_t* boxes_out, const int64_t* boxes_out_shape,
    int64_t* counts_out, const int64_t* counts_out_shape,
    int64_t capacity) {
    (void)tags_shape; (void)tag_offsets_shape; (void)shapes_shape;
    (void)boxes_out_shape; (void)counts_out_shape;
    for (int64_t i = 0; i < nlevels + 1; ++i) counts_out[i] = 0;
    if (nlevels <= 0) return;
    std::vector<BitMat> level_tags;
    level_tags.reserve((size_t)nlevels);
    int64_t top = 0;
    for (int64_t level = 0; level < nlevels; ++level) {
        const i64 nx = shapes[2 * level], ny = shapes[2 * level + 1];
        const u8* p = (const u8*)(tags + tag_offsets[level]);
        BitMat m = from_bool(p, nx, ny);
        if (any_bits(m)) top = level + 1;
        level_tags.push_back(std::move(m));
    }
    if (top == 0) return;
    const i64 size = block_size / 2;
    std::vector<BitMat> refined((size_t)top + 1);
    bool have_margin = false;
    BitMat margin;
    for (i64 level = top - 1; level >= 0; --level) {
        const BitMat& tag = level_tags[(size_t)level];
        BitMat need = tag;
        if (buffer > 0) need = grow(need, buffer);
        if (have_margin) {
            BitMat coarse = coarsen2(margin);
            need = bit_or(need, coarse);
        }
        BitMat blocks = blocks_of(need, size);
        refined[(size_t)(level + 1)] = blocks;
        BitMat cells = expand_blocks(blocks, size, need.nx, need.ny);
        margin = nesting > 0 ? grow(cells, nesting) : cells;
        have_margin = true;
    }
    for (int64_t level = 0; level < top; ++level) {
        const BitMat& blocks = refined[(size_t)(level + 1)];
        i64 count = 0;
        for (i64 i = 0; i < blocks.nx; ++i) {
            const u64* row = blocks.row(i);
            for (i64 j = 0; j < blocks.ny; ++j) {
                if (!((row[j >> 6] >> (j & 63)) & 1)) continue;
                if (count < capacity) {
                    const i64 slot = count;
                    int64_t* out = boxes_out + ((level + 1) * capacity + slot) * 4;
                    out[0] = i * block_size;
                    out[1] = (i + 1) * block_size;
                    out[2] = j * block_size;
                    out[3] = (j + 1) * block_size;
                }
                ++count;
            }
        }
        counts_out[level + 1] = count;
        if (count == 0) break;
    }
}
