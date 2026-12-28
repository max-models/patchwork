// out = alpha b + beta A x for a CSR matrix with 32-bit indices: see csr_combine_numpy.py.
#include <cstdint>

extern "C" void csr_combine(
    int32_t* ptr, const int64_t* ptr_shape,
    int32_t* idx, const int64_t* idx_shape,
    double* val, const int64_t* val_shape,
    double alpha,
    double beta,
    double* b, const int64_t* b_shape,
    double* x, const int64_t* x_shape,
    double* out, const int64_t* out_shape) {
    (void)ptr_shape;
    (void)idx_shape;
    (void)val_shape;
    (void)b_shape;
    (void)x_shape;
    for (int64_t row = 0; row < out_shape[0]; ++row) {
        double total = 0.0;
        for (int32_t k = ptr[row]; k < ptr[row + 1]; ++k) total += val[k] * x[idx[k]];
        total *= beta;
        out[row] = alpha == 0.0 ? total : alpha * b[row] + total;
    }
}
