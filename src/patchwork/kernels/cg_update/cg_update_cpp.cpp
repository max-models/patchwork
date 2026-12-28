// The C++ version (CPU) of the cg_update kernel (see cg_update_numpy.py).

#include <algorithm>
#include <cstdint>

#include "patchwork/kernels/threads.hpp"

// Rows below which starting the threads costs more than they save.
constexpr patchwork_threads::i64 MIN_ROWS = 8192;

extern "C" void cg_update(
    double alpha, int64_t num_threads,
    double* direction, const int64_t* /*direction_shape*/,
    double* image, const int64_t* /*image_shape*/,
    double* x, const int64_t* x_shape,
    double* residual, const int64_t* /*residual_shape*/,
    double* square, const int64_t* /*square_shape*/) {
    using patchwork_threads::i64;
    const i64 rows = x_shape[0];
    const int threads = rows < MIN_ROWS ? 1 : int(std::max<int64_t>(num_threads, 1));
    square[0] = patchwork_threads::sum_rows(rows, threads, [&](i64 i) {
        x[i] += alpha * direction[i];
        residual[i] -= alpha * image[i];
        return residual[i] * residual[i];
    });
}
