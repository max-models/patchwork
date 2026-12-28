// The C++ version (CPU) of the csr_apply kernel.
//
// out = keep * out + scale * A x for a CSR matrix A with 4- or 8-byte indices, all in
// single or in double precision. With keep = 0 the old out is not read.

#include "patchwork/kernels/csr_rows.hpp"

template <typename Index, typename Real>
void csr_apply(
    Index* ptr, const int64_t* /*ptr_shape*/,
    Index* idx, const int64_t* /*idx_shape*/,
    Real* val, const int64_t* /*val_shape*/,
    double keep, double scale, int64_t num_threads,
    Real* x, const int64_t* /*x_shape*/,
    Real* out, const int64_t* out_shape) {
    using namespace patchwork_csr;
    const Matrix<Index, Real, Index> a{ptr, idx, val};
    const Real a_keep = Real(keep), a_scale = Real(scale);
    if (keep == 0.0)
        each_row(0, out_shape[0], num_threads,
                 [&](i64 row) { out[row] = a_scale * a.row_times(row, x); });
    else
        each_row(0, out_shape[0], num_threads, [&](i64 row) {
            out[row] = a_keep * out[row] + a_scale * a.row_times(row, x);
        });
}
