// Tag the cells of 2D cell-centered patches where a value changes by more than a threshold
// from a neighbour in the same patch (the cell-centered 2D case of gradient_tags).
// The tags of each patch are written as compact row-bitset words.
#include <cmath>
#include <cstdint>

namespace {
inline bool over(const double* row, const double* up, const double* down,
                 int64_t j, int64_t ny, double threshold) {
    const double d0 = std::fabs(row[j] - up[j]);
    const double d1 = std::fabs(row[j] - down[j]);
    double change = d0 > d1 ? d0 : d1;
    double total = d0 + d1;
    if (j > 0) {
        const double d2 = std::fabs(row[j] - row[j - 1]);
        total += d2;
        if (d2 > change) change = d2;
    }
    if (j + 1 < ny) {
        const double d3 = std::fabs(row[j] - row[j + 1]);
        total += d3;
        if (d3 > change) change = d3;
    }
    return total == total && change > threshold;
}
}  // namespace

extern "C" void gradient_tags_2d(
    double* data, const int64_t* data_shape,
    int64_t* boxes, const int64_t* boxes_shape,
    int64_t* levels, const int64_t* levels_shape,
    int64_t* offsets, const int64_t* offsets_shape,
    int64_t halo_x, int64_t halo_y, double threshold,
    int64_t* words, const int64_t* words_shape,
    int64_t* word_offsets, const int64_t* word_offsets_shape,
    int64_t* present, const int64_t* present_shape) {
    (void)present_shape;
    (void)data_shape; (void)boxes_shape; (void)levels_shape; (void)offsets_shape;
    (void)words_shape; (void)word_offsets_shape;
    const int64_t n = levels_shape[0];
    uint64_t* word_out = reinterpret_cast<uint64_t*>(words);
    int64_t top = 0;
    for (int64_t p = 0; p < n; ++p) {
        if (offsets[p] < 0) continue;
        const int64_t level = levels[p];
        const int64_t x0 = boxes[4 * p], x1 = boxes[4 * p + 1];
        const int64_t y0 = boxes[4 * p + 2], y1 = boxes[4 * p + 3];
        const int64_t nx = x1 - x0, ny = y1 - y0;
        if (nx <= 0 || ny <= 0) continue;
        const int64_t stride_y = ny + 2 * halo_y;
        const double* own = data + offsets[p] + halo_x * stride_y + halo_y;
        const int64_t words_per_row = (ny + 63) >> 6;
        uint64_t* word_base = word_out + word_offsets[p];
        bool any = false;
        for (int64_t i = 0; i < nx; ++i) {
            const double* row = own + i * stride_y;
            const double* up = i > 0 ? row - stride_y : row;
            const double* down = i + 1 < nx ? row + stride_y : row;
            uint64_t* wrow = word_base + i * words_per_row;
            if (nx == 1 && ny == 1) {
                if (0.0 > threshold) {
                    wrow[0] |= uint64_t(1);
                    any = true;
                }
                continue;
            }
            if (ny == 1) {
                const double v = row[0];
                const double d0 = std::fabs(v - up[0]);
                const double d1 = std::fabs(v - down[0]);
                const double total = d0 + d1;
                if (total == total && (d0 > d1 ? d0 : d1) > threshold) {
                    wrow[0] |= uint64_t(1);
                    any = true;
                }
                continue;
            }
            if (over(row, up, down, 0, ny, threshold)) {
                wrow[0] |= uint64_t(1);
                any = true;
            }
            for (int64_t j = 1; j + 1 < ny; ++j) {
                if (over(row, up, down, j, ny, threshold)) {
                    wrow[j >> 6] |= uint64_t(1) << (j & 63);
                    any = true;
                }
            }
            {
                const int64_t j = ny - 1;
                if (over(row, up, down, j, ny, threshold)) {
                    wrow[j >> 6] |= uint64_t(1) << (j & 63);
                    any = true;
                }
            }
        }
        if (any && level + 1 > top) top = level + 1;
    }
    present[0] = top;
}
