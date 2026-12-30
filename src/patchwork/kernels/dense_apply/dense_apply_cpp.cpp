// The C++ version (CPU) of the dense_apply kernel: out = A x for a dense matrix in C order.

#include <cstdint>

template <typename S>
void dense_apply(
    S* matrix, const int64_t* /*matrix_shape*/,
    S* x, const int64_t* x_shape,
    S* out, const int64_t* out_shape) {
    const int64_t rows = out_shape[0], columns = x_shape[0];
    for (int64_t row = 0; row < rows; ++row) {
        const S* values = matrix + row * columns;
        S total = 0;
        for (int64_t k = 0; k < columns; ++k) total += values[k] * x[k];
        out[row] = total;
    }
}
