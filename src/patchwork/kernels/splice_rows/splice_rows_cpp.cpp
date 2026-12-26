// A CSR matrix from rows of an old one, their columns renumbered, and fresh rows.
#include <cstdint>
#include <cstring>

extern "C" void splice_rows(
    const int32_t* old_indptr, const int64_t* old_indptr_shape,
    const int32_t* old_indices, const int64_t* old_indices_shape,
    const double* old_data, const int64_t* old_data_shape,
    const int32_t* fresh_indptr, const int64_t* fresh_indptr_shape,
    const int32_t* fresh_indices, const int64_t* fresh_indices_shape,
    const double* fresh_data, const int64_t* fresh_data_shape,
    const int64_t* source, const int64_t* source_shape,
    const int64_t* columns, const int64_t* columns_shape,
    int32_t* indptr, const int64_t* indptr_shape,
    int32_t* indices, const int64_t* indices_shape,
    double* data, const int64_t* data_shape) {
    (void)old_indptr_shape;
    (void)old_indices_shape;
    (void)old_data_shape;
    (void)fresh_indptr_shape;
    (void)fresh_indices_shape;
    (void)fresh_data_shape;
    (void)columns_shape;
    (void)indptr_shape;
    (void)indices_shape;
    (void)data_shape;
    const int64_t rows = source_shape[0];
    int64_t at = 0;
    int64_t fresh = 0;
    indptr[0] = 0;
    for (int64_t row = 0; row < rows; ++row) {
        const int64_t from = source[row];
        if (from >= 0) {
            const int64_t start = old_indptr[from];
            const int64_t count = old_indptr[from + 1] - start;
            for (int64_t k = 0; k < count; ++k) {
                indices[at + k] = static_cast<int32_t>(columns[old_indices[start + k]]);
                data[at + k] = old_data[start + k];
            }
            at += count;
        } else {
            const int64_t start = fresh_indptr[fresh];
            const int64_t count = fresh_indptr[fresh + 1] - start;
            std::memcpy(indices + at, fresh_indices + start, count * sizeof(int32_t));
            std::memcpy(data + at, fresh_data + start, count * sizeof(double));
            at += count;
            ++fresh;
        }
        indptr[row + 1] = static_cast<int32_t>(at);
    }
}
