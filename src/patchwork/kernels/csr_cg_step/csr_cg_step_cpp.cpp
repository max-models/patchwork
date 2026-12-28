// The C++ version (CPU) of the csr_cg_step kernel (see csr_cg_step_numpy.py).
//
// The sums are added per thread and then in thread order: the bits repeat at one thread
// count, between counts the rounding differs.

#include <algorithm>
#include <cstdint>
#include <vector>

#include "patchwork/kernels/threads.hpp"

namespace {

using patchwork_threads::i64;

// Rows below which starting the threads costs more than they save.
constexpr i64 MIN_ROWS = 8192;

// body(row) for every row; returns the sum of its results.
template <typename Body>
double sum_rows(i64 rows, int threads, Body&& body) {
    const auto part = [&](i64 first, i64 last) {
        double total = 0.0;
        #pragma omp simd reduction(+ : total)
        for (i64 row = first; row < last; ++row) total += body(row);
        return total;
    };
    if (threads <= 1) return part(0, rows);
    std::vector<double> totals(threads, 0.0);
    patchwork_threads::split(threads, threads, [&](i64 begin, i64 end) {
        for (i64 share = begin; share < end; ++share)
            totals[share] = part(rows * share / threads, rows * (share + 1) / threads);
    });
    double total = 0.0;
    for (const double one : totals) total += one;
    return total;
}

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
