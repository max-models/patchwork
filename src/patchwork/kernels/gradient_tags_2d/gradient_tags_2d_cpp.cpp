// Tag the cells of 2D cell-centered patches where a value changes by more than a threshold
// from a neighbour in the same patch (the cell-centered 2D case of gradient_tags).
#include <cmath>
#include <cstdint>

extern "C" void gradient_tags_2d(
    double* data, const int64_t* data_shape,
    int64_t* boxes, const int64_t* boxes_shape,
    int64_t* levels, const int64_t* levels_shape,
    int64_t* offsets, const int64_t* offsets_shape,
    int64_t halo_x, int64_t halo_y, double threshold,
    bool* tags, const int64_t* tags_shape,
    int64_t* tag_offsets, const int64_t* tag_offsets_shape,
    int64_t* tag_shapes, const int64_t* tag_shapes_shape) {
    (void)data_shape; (void)boxes_shape; (void)levels_shape; (void)offsets_shape;
    (void)tags_shape; (void)tag_offsets_shape; (void)tag_shapes_shape;
    const int64_t n = levels_shape[0];
    for (int64_t p = 0; p < n; ++p) {
        const int64_t level = levels[p];
        const int64_t x0 = boxes[4 * p], x1 = boxes[4 * p + 1];
        const int64_t y0 = boxes[4 * p + 2], y1 = boxes[4 * p + 3];
        const int64_t nx = x1 - x0, ny = y1 - y0;
        const int64_t stride_y = ny + 2 * halo_y;
        const double* own = data + offsets[p] + halo_x * stride_y + halo_y;
        const int64_t sx = tag_shapes[2 * level], sy = tag_shapes[2 * level + 1];
        bool* out = tags + tag_offsets[level];
        for (int64_t i = 0; i < nx; ++i) {
            const double* row = own + i * stride_y;
            const double* up = i > 0 ? row - stride_y : row;
            const double* down = i + 1 < nx ? row + stride_y : row;
            for (int64_t j = 0; j < ny; ++j) {
                const double v = row[j];
                double change = 0.0;
                double d;
                if (i > 0) {
                    d = std::fabs(v - up[j]);
                    if (std::isnan(d)) goto skip;
                    if (d > change) change = d;
                }
                if (i + 1 < nx) {
                    d = std::fabs(v - down[j]);
                    if (std::isnan(d)) goto skip;
                    if (d > change) change = d;
                }
                if (j > 0) {
                    d = std::fabs(v - row[j - 1]);
                    if (std::isnan(d)) goto skip;
                    if (d > change) change = d;
                }
                if (j + 1 < ny) {
                    d = std::fabs(v - row[j + 1]);
                    if (std::isnan(d)) goto skip;
                    if (d > change) change = d;
                }
                if (change > threshold)
                    out[(x0 + i) * sy + (y0 + j)] = true;
            skip:;
            }
        }
    }
}
