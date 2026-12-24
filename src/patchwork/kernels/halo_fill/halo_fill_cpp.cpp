// Single-rank halo fill: copy same-level halo values, then write the weighted
// interpolated halo values from the source field into the flat field array.
#include <cstdint>

extern "C" void halo_fill(
    double* data, const int64_t* data_shape,
    double* source, const int64_t* source_shape,
    int64_t* from_index, const int64_t* from_index_shape,
    int64_t* to_index, const int64_t* to_index_shape,
    int64_t* target, const int64_t* target_shape,
    int64_t* stencil, const int64_t* stencil_shape,
    double* weights, const int64_t* weights_shape) {
    (void)data_shape; (void)source_shape; (void)to_index_shape; (void)target_shape;
    (void)weights_shape;
    const int64_t copies = from_index_shape[0];
    for (int64_t k = 0; k < copies; ++k) data[to_index[k]] = data[from_index[k]];
    const int64_t rows = stencil_shape[0];
    const int64_t width = stencil_shape[1];
    for (int64_t row = 0; row < rows; ++row) {
        const int64_t* s = stencil + row * width;
        const double* w = weights + row * width;
        double total = 0.0;
        for (int64_t k = 0; k < width; ++k) total += source[s[k]] * w[k];
        data[target[row]] = total;
    }
}
