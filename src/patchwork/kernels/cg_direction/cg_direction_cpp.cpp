// The C++ version (CPU) of the cg_direction kernel (see cg_direction_numpy.py).

#include <algorithm>
#include <cstdint>

#include "patchwork/kernels/threads.hpp"

// Rows below which starting the threads costs more than they save.
constexpr patchwork_threads::i64 MIN_ROWS = 8192;

template <typename Real>
void cg_direction(
    double keep, double scale, int64_t num_threads,
    Real* z, const int64_t* z_shape,
    double* direction, const int64_t* /*direction_shape*/) {
    using patchwork_threads::i64;
    const i64 rows = z_shape[0];
    const int threads = rows < MIN_ROWS ? 1 : int(std::max<int64_t>(num_threads, 1));
    patchwork_threads::split(rows, threads, [&](i64 first, i64 last) {
        if (keep == 0.0)
            for (i64 i = first; i < last; ++i) direction[i] = scale * z[i];
        else
            for (i64 i = first; i < last; ++i)
                direction[i] = keep * direction[i] + scale * z[i];
    });
}
