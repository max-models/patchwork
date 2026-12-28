// The C++ version (CPU) of the csr_apply kernel.
//
// out = keep * out + scale * A x for a CSR matrix A.

#include "patchwork/kernels/csr_rows.hpp"

extern "C" void csr_apply(
    int64_t* ptr, const int64_t* /*ptr_shape*/,
    int64_t* idx, const int64_t* /*idx_shape*/,
    double* val, const int64_t* /*val_shape*/,
    double keep, double scale, int64_t num_threads,
    double* x, const int64_t* /*x_shape*/,
    double* out, const int64_t* out_shape) {
    using namespace patchwork_csr;
    const Matrix<> a{ptr, idx, val};
    each_row(0, out_shape[0], num_threads, [&](i64 row) {
        out[row] = keep * out[row] + scale * a.row_times(row, x);
    });
}
