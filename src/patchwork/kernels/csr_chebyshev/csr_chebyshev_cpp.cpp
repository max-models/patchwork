// One Chebyshev step with Jacobi scaling on CSR rows with 32-bit indices: see
// csr_chebyshev_numpy.py.
#include <cstdint>

extern "C" void csr_chebyshev(
    int32_t* ptr, const int64_t* ptr_shape,
    int32_t* idx, const int64_t* idx_shape,
    double* val, const int64_t* val_shape,
    double* inverse_diagonal, const int64_t* inverse_diagonal_shape,
    double a,
    double c,
    double* b, const int64_t* b_shape,
    double* x, const int64_t* x_shape,
    double* d, const int64_t* d_shape,
    double* out, const int64_t* out_shape) {
    (void)ptr_shape;
    (void)idx_shape;
    (void)val_shape;
    (void)inverse_diagonal_shape;
    (void)b_shape;
    (void)x_shape;
    (void)d_shape;
    for (int64_t row = 0; row < out_shape[0]; ++row) {
        double product = 0.0;
        for (int32_t k = ptr[row]; k < ptr[row + 1]; ++k) product += val[k] * x[idx[k]];
        double change = c * inverse_diagonal[row] * (b[row] - product);
        if (a != 0.0) change += a * d[row];
        d[row] = change;
        out[row] = x[row] + change;
    }
}
