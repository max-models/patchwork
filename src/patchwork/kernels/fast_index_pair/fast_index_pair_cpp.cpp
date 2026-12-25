// Gather paired flat indices from one host array and scatter them into another.
#include <cstdint>

extern "C" void fast_index_pair(
    double* source, const int64_t* source_shape, int32_t* from_index,
    const int64_t* from_index_shape, double* target,
    const int64_t* target_shape, int32_t* to_index,
    const int64_t* to_index_shape) {
    (void)source_shape;
    (void)target_shape;
    (void)to_index_shape;
    const int64_t count = from_index_shape[0];
    int64_t k = 0;
    for (; k + 4 <= count; k += 4) {
        target[to_index[k]] = source[from_index[k]];
        target[to_index[k + 1]] = source[from_index[k + 1]];
        target[to_index[k + 2]] = source[from_index[k + 2]];
        target[to_index[k + 3]] = source[from_index[k + 3]];
    }
    for (; k < count; ++k) target[to_index[k]] = source[from_index[k]];
}
