// The C++ version (CPU) of the cg_dot kernel (see cg_dot_numpy.py).

#include <algorithm>
#include <cstdint>

#include "patchwork/kernels/threads.hpp"

// Rows below which starting the threads costs more than they save.
constexpr patchwork_threads::i64 MIN_ROWS = 8192;

template <typename Real>
void cg_dot(
    int64_t num_threads,
    Real* a, const int64_t* a_shape,
    double* b, const int64_t* /*b_shape*/,
    double* total, const int64_t* /*total_shape*/) {
    using patchwork_threads::i64;
    const i64 rows = a_shape[0];
    const int threads = rows < MIN_ROWS ? 1 : int(std::max<int64_t>(num_threads, 1));
    total[0] = patchwork_threads::sum_rows(rows, threads,
                                           [&](i64 i) { return double(a[i]) * b[i]; });
}
