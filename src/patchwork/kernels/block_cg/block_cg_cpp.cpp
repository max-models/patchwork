// The C++ version (CPU) of the block_cg kernel.
//
// The vector updates of a conjugate-gradient step on a block: x += alpha d and r -= alpha
// q (direction 0), or d = q + alpha d, copied into the box with ghosts.

#include "patchwork/kernels/block_rows.hpp"

extern "C" void block_cg(
    int64_t* shape, const int64_t* /*shape_shape*/,
    int64_t* ghost, const int64_t* /*ghost_shape*/,
    double alpha, int64_t direction, int64_t num_threads,
    double* d, const int64_t* /*d_shape*/,
    double* q, const int64_t* /*q_shape*/,
    double* x, const int64_t* /*x_shape*/,
    double* box, const int64_t* /*box_shape*/,
    double* r, const int64_t* /*r_shape*/) {
    using namespace patchwork_blocks;
    const Block block(shape);
    const i64 n = block.n2;
    if (direction != 0) {
        block.each_row(num_threads, [&](i64 i, i64 j) {
            const i64 row = block.row(i, j);
            double* to = box + block.boxed(i, j, ghost);
    #pragma omp simd
            for (i64 k = 0; k < n; ++k) {
                const double value = q[row + k] + alpha * d[row + k];
                d[row + k] = value;
                to[k] = value;
            }
        });
    } else {
        block.each_row(num_threads, [&](i64 i, i64 j) {
            const i64 row = block.row(i, j);
    #pragma omp simd
            for (i64 k = row; k < row + n; ++k) {
                x[k] += alpha * d[k];
                r[k] -= alpha * q[k];
            }
        });
    }
}
