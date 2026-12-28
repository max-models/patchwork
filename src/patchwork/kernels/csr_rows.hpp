// Loops over the rows of a CSR matrix, for the C++ versions of csr_apply, csr_relax,
// csr_smooth and multigrid_vcycle.

#ifndef PATCHWORK_KERNELS_CSR_ROWS_HPP
#define PATCHWORK_KERNELS_CSR_ROWS_HPP

#include <cstdint>

namespace patchwork_csr {

using i64 = std::int64_t;

// The columns and values may be narrower than the vectors; the sums have the type of the
// vectors (multigrid_vcycle: single precision throughout needs no conversions).
template <typename Index = i64, typename Value = double, typename Pointer = i64>
struct Matrix {
    const Pointer* ptr;
    const Index* idx;
    const Value* val;

    template <typename Real>
    Real row_times(i64 row, const Real* x) const {
        Real total = 0;
        for (i64 k = ptr[row]; k < i64(ptr[row + 1]); ++k) total += Real(val[k]) * x[idx[k]];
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
template <typename Index, typename Value, typename Pointer, typename Real>
inline void relax(const Matrix<Index, Value, Pointer>& a, i64 low, i64 high, i64 num_threads,
                  const Real* b, Real* x) {
    each_row(low, high, num_threads, [&](i64 row) {
        Real total = b[row], diagonal = 0;
        for (i64 k = a.ptr[row]; k < i64(a.ptr[row + 1]); ++k) {
            if (a.idx[k] == row) diagonal += a.val[k];
            else total -= Real(a.val[k]) * x[a.idx[k]];
        }
        x[row] = total / diagonal;
    });
}

}  // namespace patchwork_csr

#endif  // PATCHWORK_KERNELS_CSR_ROWS_HPP
