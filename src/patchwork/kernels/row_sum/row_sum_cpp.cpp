// Weighted row sums of a flat array: result[i] = sum_k source[samples[i, k]] * weights[i, k].
#include <cstdint>

extern "C" void row_sum(
    double* source, const int64_t* source_shape,
    int64_t* samples, const int64_t* samples_shape,
    double* weights, const int64_t* weights_shape,
    double* result, const int64_t* result_shape) {
    (void)source_shape; (void)weights_shape; (void)result_shape;
    const int64_t rows = samples_shape[0], width = samples_shape[1];
    for (int64_t i = 0; i < rows; ++i) {
        double total = 0.0;
        const int64_t* index = samples + i * width;
        const double* weight = weights + i * width;
        for (int64_t k = 0; k < width; ++k) total += source[index[k]] * weight[k];
        result[i] = total;
    }
}
