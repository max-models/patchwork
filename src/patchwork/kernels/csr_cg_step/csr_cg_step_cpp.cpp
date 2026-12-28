// The C++ version (CPU) of the csr_cg_step kernel (see csr_cg_step_numpy.py).

#include <algorithm>
#include <cstdint>

#include "patchwork/kernels/threads.hpp"

namespace {

using patchwork_threads::i64;
using patchwork_threads::sum_rows;

// Rows below which starting the threads costs more than they save.
constexpr i64 MIN_ROWS = 8192;

}  // namespace

template <typename Index>
void csr_cg_step(
    Index* ptr, const int64_t* /*ptr_shape*/,
    Index* idx, const int64_t* /*idx_shape*/,
    double* val, const int64_t* /*val_shape*/,
    int64_t num_threads,
    double* z, const int64_t* /*z_shape*/,
    double* direction, const int64_t* /*direction_shape*/,
    double* image, const int64_t* /*image_shape*/,
    double* x, const int64_t* x_shape,
    double* residual, const int64_t* /*residual_shape*/,
    double* sums, const int64_t* /*sums_shape*/) {
    const i64 rows = x_shape[0];
    const int threads = rows < MIN_ROWS ? 1 : int(std::max<int64_t>(num_threads, 1));
    const double rz = sum_rows(rows, threads, [&](i64 i) { return residual[i] * z[i]; });
    const double beta = sums[0] != 0.0 ? rz / sums[0] : 0.0;
    patchwork_threads::split(rows, threads, [&](i64 first, i64 last) {
        for (i64 i = first; i < last; ++i) direction[i] = z[i] + beta * direction[i];
    });
    const double product = sum_rows(rows, threads, [&](i64 i) {
        double total = 0.0;
        for (i64 k = ptr[i]; k < i64(ptr[i + 1]); ++k) total += val[k] * direction[idx[k]];
        image[i] = total;
        return total * direction[i];
    });
    const double alpha = rz / product;
    sums[2] = sum_rows(rows, threads, [&](i64 i) {
        x[i] += alpha * direction[i];
        residual[i] -= alpha * image[i];
        return residual[i] * residual[i];
    });
    sums[0] = rz;
    sums[1] = product;
}
