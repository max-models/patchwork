// Copies within a flat field, then weighted sums of `source` written into it: see
// flat_rows_numpy.py. No point is written twice, and none that is written is read. The indices
// are those of points, which have `components` values each, one after the other.
#include <cstdint>

extern "C" void flat_rows(
    double* result, const int64_t* result_shape,
    double* source, const int64_t* source_shape,
    int32_t* copy_from, const int64_t* copy_from_shape,
    int32_t* copy_to, const int64_t* copy_to_shape,
    int32_t* target, const int64_t* target_shape,
    int32_t* samples, const int64_t* samples_shape,
    double* weights, const int64_t* weights_shape, int64_t components) {
    (void)result_shape;
    (void)source_shape;
    (void)copy_to_shape;
    const int64_t copies = copy_from_shape[0], rows = target_shape[0];
    const int64_t width = samples_shape[1];
    const int64_t stride = weights_shape[0] == 1 ? 0 : width;
    for (int64_t i = 0; i < copies; ++i)
        for (int64_t c = 0; c < components; ++c)
            result[copy_to[i] * components + c] = result[copy_from[i] * components + c];
    for (int64_t row = 0; row < rows; ++row) {
        const int32_t* from = samples + row * width;
        const double* weight = weights + row * stride;
        for (int64_t c = 0; c < components; ++c) {
            double total = 0.0;
            for (int64_t k = 0; k < width; ++k)
                total += source[from[k] * components + c] * weight[k];
            result[target[row] * components + c] = total;
        }
    }
}
