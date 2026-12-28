// The C++ version (CPU) of the csr_apply kernel.
//
// out = keep * out + scale * A x for a CSR matrix A, whose indices and values may
// be 4 bytes; the sums are double. With keep = 0 the old out is not read.

#include "patchwork/kernels/csr_rows.hpp"

template <typename Index, typename Value>
void csr_apply(
    Index* ptr, const int64_t* /*ptr_shape*/,
    Index* idx, const int64_t* /*idx_shape*/,
    Value* val, const int64_t* /*val_shape*/,
    double keep, double scale, int64_t num_threads,
    double* x, const int64_t* /*x_shape*/,
    double* out, const int64_t* out_shape) {
    using namespace patchwork_csr;
    const Matrix<Index, Value, Index> a{ptr, idx, val};
    if (keep == 0.0)
        each_row(0, out_shape[0], num_threads,
                 [&](i64 row) { out[row] = scale * a.row_times(row, x); });
    else
        each_row(0, out_shape[0], num_threads, [&](i64 row) {
            out[row] = keep * out[row] + scale * a.row_times(row, x);
        });
}
