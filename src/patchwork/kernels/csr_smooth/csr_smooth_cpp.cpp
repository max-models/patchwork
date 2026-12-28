// The C++ version (CPU) of the csr_smooth kernel (see csr_smooth_numpy.py).
//
// Two passes: every row reads the old x, so x changes only after all steps are known.

#include <algorithm>

#include "patchwork/kernels/csr_rows.hpp"
#include "patchwork/kernels/threads.hpp"

// Matrix entries below which starting the threads costs more than they save.
constexpr patchwork_threads::i64 MIN_ENTRIES = 20000;

template <typename Index, typename Real>
void csr_smooth(
    Index* ptr, const int64_t* ptr_shape,
    Index* idx, const int64_t* /*idx_shape*/,
    Real* val, const int64_t* /*val_shape*/,
    Real* inverse_diagonal, const int64_t* /*inverse_diagonal_shape*/,
    double keep, double scale, int64_t from_zero, int64_t num_threads,
    Real* b, const int64_t* /*b_shape*/,
    Real* step, const int64_t* /*step_shape*/,
    Real* x, const int64_t* /*x_shape*/) {
    using patchwork_threads::i64;
    const i64 rows = ptr_shape[0] - 1;
    const int threads =
        i64(ptr[rows]) < MIN_ENTRIES ? 1 : int(std::max<int64_t>(num_threads, 1));
    const Real a = Real(keep), c = Real(scale);
    const patchwork_csr::Matrix<Index, Real, Index> matrix{ptr, idx, val};
    if (from_zero) {
        patchwork_threads::split(rows, threads, [&](i64 first, i64 last) {
            for (i64 i = first; i < last; ++i) x[i] = step[i] = c * inverse_diagonal[i] * b[i];
        });
        return;
    }
    patchwork_threads::split(rows, threads, [&](i64 first, i64 last) {
        for (i64 i = first; i < last; ++i) {
            const Real change = c * inverse_diagonal[i] * (b[i] - matrix.row_times(i, x));
            step[i] = a == Real(0) ? change : a * step[i] + change;
        }
    });
    patchwork_threads::split(rows, threads, [&](i64 first, i64 last) {
        for (i64 i = first; i < last; ++i) x[i] += step[i];
    });
}
