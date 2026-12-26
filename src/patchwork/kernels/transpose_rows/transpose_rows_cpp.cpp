// Some columns of a CSR matrix as the rows of another: rows of its transpose.
#include <cstdint>

extern "C" void transpose_rows(
    const int32_t* indptr, const int64_t* indptr_shape,
    const int32_t* indices, const int64_t* indices_shape,
    const double* data, const int64_t* data_shape,
    const int64_t* place, const int64_t* place_shape,
    int32_t* out_indptr, const int64_t* out_indptr_shape,
    int32_t* out_indices, const int64_t* out_indices_shape,
    double* out_data, const int64_t* out_data_shape) {
    (void)data_shape;
    (void)place_shape;
    (void)out_indices_shape;
    (void)out_data_shape;
    const int64_t rows = indptr_shape[0] - 1;
    const int64_t entries = indices_shape[0];
    const int64_t chosen = out_indptr_shape[0] - 1;
    for (int64_t row = 0; row <= chosen; ++row) out_indptr[row] = 0;
    // out_indptr[row + 1] is where the next entry of the row goes while they are written
    for (int64_t k = 0; k < entries; ++k) {
        const int64_t row = place[indices[k]];
        if (row >= 0 && row + 2 <= chosen) ++out_indptr[row + 2];
    }
    for (int64_t row = 2; row <= chosen; ++row) out_indptr[row] += out_indptr[row - 1];
    for (int64_t from = 0; from < rows; ++from) {
        for (int64_t k = indptr[from]; k < indptr[from + 1]; ++k) {
            const int64_t row = place[indices[k]];
            if (row < 0) continue;
            const int64_t at = out_indptr[row + 1]++;
            out_indices[at] = static_cast<int32_t>(from);
            out_data[at] = data[k];
        }
    }
}
