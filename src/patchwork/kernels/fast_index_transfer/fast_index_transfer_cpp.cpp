// Pack data[indices] into buffer or scatter buffer into data[indices].
#include <cstdint>

extern "C" void fast_index_transfer(
    int64_t mode, double* data, const int64_t* data_shape, int32_t* indices,
    const int64_t* indices_shape, double* buffer, const int64_t* buffer_shape) {
    (void)data_shape;
    (void)buffer_shape;
    const int64_t count = indices_shape[0];
    int64_t k = 0;
    if (mode == 0) {
        for (; k + 4 <= count; k += 4) {
            buffer[k] = data[indices[k]];
            buffer[k + 1] = data[indices[k + 1]];
            buffer[k + 2] = data[indices[k + 2]];
            buffer[k + 3] = data[indices[k + 3]];
        }
        for (; k < count; ++k) buffer[k] = data[indices[k]];
    } else {
        while (k < count) {
            int64_t j = k + 1;
            while (j < count && indices[j] == indices[j - 1] + 1) ++j;
            if (j - k >= 4) {
                double* dst = data + indices[k];
                const double* src = buffer + k;
                const int64_t length = j - k;
                for (int64_t i = 0; i < length; ++i) dst[i] = src[i];
            } else {
                for (; k < j; ++k) data[indices[k]] = buffer[k];
                continue;
            }
            k = j;
        }
    }
}
