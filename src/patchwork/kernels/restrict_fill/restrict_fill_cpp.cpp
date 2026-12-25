// Single-rank restriction: all steps in one call over the flat field array,
// preserving the finest-first order between steps.
#include <cstdint>

extern "C" void restrict_fill(
    double* data, const int64_t* data_shape,
    int64_t* places, const int64_t* places_shape,
    int64_t* samples, const int64_t* samples_shape,
    double* weights, const int64_t* weights_shape,
    int64_t* offsets, const int64_t* offsets_shape) {
    (void)data_shape; (void)places_shape; (void)weights_shape;
    const int64_t steps = offsets_shape[0] - 1;
    const int64_t width = samples_shape[1];
    for (int64_t step = 0; step < steps; ++step) {
        const int64_t first = offsets[step], last = offsets[step + 1];
        for (int64_t row = first; row < last; ++row) {
            const int64_t* s = samples + row * width;
            const double* w = weights + row * width;
            double total = 0.0;
            for (int64_t k = 0; k < width; ++k) total += data[s[k]] * w[k];
            data[places[row]] = total;
        }
    }
}
