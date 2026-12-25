// Pack the boolean cell tags of 2D patches into compact row-bitset words.
#include <cstdint>
#include <cstring>

extern "C" void pack_tags_2d(
    bool* tags, const int64_t* tags_shape,
    int64_t* tag_offsets, const int64_t* tag_offsets_shape,
    int64_t* tag_shapes, const int64_t* tag_shapes_shape,
    int64_t* boxes, const int64_t* boxes_shape,
    int64_t* levels, const int64_t* levels_shape,
    int64_t* patch_word_offsets, const int64_t* patch_word_offsets_shape,
    int64_t* words, const int64_t* words_shape,
    int64_t npatches) {
    (void)tags_shape; (void)tag_offsets_shape; (void)tag_shapes_shape;
    (void)boxes_shape; (void)levels_shape; (void)patch_word_offsets_shape;
    (void)words_shape;
    uint64_t* word_out = reinterpret_cast<uint64_t*>(words);
    for (int64_t p = 0; p < npatches; ++p) {
        const int64_t level = levels[p];
        const int64_t x0 = boxes[4 * p], x1 = boxes[4 * p + 1];
        const int64_t y0 = boxes[4 * p + 2], y1 = boxes[4 * p + 3];
        const int64_t nx = x1 - x0, ny = y1 - y0;
        if (nx <= 0 || ny <= 0) continue;
        const int64_t cw = (ny + 63) >> 6;
        const int64_t wbase = patch_word_offsets[p];
        std::memset(word_out + wbase, 0, (size_t)(nx * cw) * sizeof(uint64_t));
        const int64_t sy = tag_shapes[2 * level + 1];
        const int64_t tbase = tag_offsets[level];
        for (int64_t i = 0; i < nx; ++i) {
            const bool* row = tags + tbase + (x0 + i) * sy + y0;
            uint64_t* wrow = word_out + wbase + i * cw;
            for (int64_t j = 0; j < ny; ++j) {
                if (row[j]) wrow[j >> 6] |= uint64_t(1) << (j & 63);
            }
        }
    }
}
