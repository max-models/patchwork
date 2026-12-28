// The C++ version (CPU) of the csr_relax kernel.
//
// One Gauss-Seidel update of the rows [low, high) of one colour of a CSR matrix.

#include "patchwork/kernels/csr_rows.hpp"

extern "C" void csr_relax(
    int64_t* ptr, const int64_t* /*ptr_shape*/,
    int64_t* idx, const int64_t* /*idx_shape*/,
    double* val, const int64_t* /*val_shape*/,
    int64_t low, int64_t high, int64_t num_threads,
    double* b, const int64_t* /*b_shape*/,
    double* x, const int64_t* /*x_shape*/) {
    const patchwork_csr::Matrix<> a{ptr, idx, val};
    patchwork_csr::relax(a, low, high, num_threads, b, x);
}
