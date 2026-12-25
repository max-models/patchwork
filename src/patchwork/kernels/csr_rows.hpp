// Loops over the rows of a CSR matrix, for the C++ versions of csr_apply, csr_relax and
// multigrid_vcycle.

#ifndef PATCHWORK_KERNELS_CSR_ROWS_HPP
#define PATCHWORK_KERNELS_CSR_ROWS_HPP

#include <cstdint>

namespace patchwork_csr {

using i64 = std::int64_t;

struct Matrix {
    const i64* ptr;
    const i64* idx;
    const double* val;

    double row_times(i64 row, const double* x) const {
        double total = 0.0;
        for (i64 k = ptr[row]; k < ptr[row + 1]; ++k) total += val[k] * x[idx[k]];
        return total;
    }
};

// Calls body(row) for the rows [low, high) on the threads.
template <typename Body>
inline void each_row(i64 low, i64 high, i64 num_threads, Body&& body) {
#pragma omp parallel for num_threads(num_threads) if (num_threads > 1) schedule(static)
    for (i64 row = low; row < high; ++row) body(row);
}

// One Gauss-Seidel update of the rows [low, high) of one colour, which do not couple.
inline void relax(const Matrix& a, i64 low, i64 high, i64 num_threads, const double* b,
                  double* x) {
    each_row(low, high, num_threads, [&](i64 row) {
        double total = b[row], diagonal = 0.0;
        for (i64 k = a.ptr[row]; k < a.ptr[row + 1]; ++k) {
            if (a.idx[k] == row) diagonal += a.val[k];
            else total -= a.val[k] * x[a.idx[k]];
        }
        x[row] = total / diagonal;
    });
}

}  // namespace patchwork_csr

#endif  // PATCHWORK_KERNELS_CSR_ROWS_HPP
