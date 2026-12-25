// The C++ version (CPU) of the block_prolong kernel.
//
// Adds the coarse box, interpolated linearly along every axis, to the active nodes of a
// block.

#include "patchwork/kernels/block_rows.hpp"

extern "C" void block_prolong(
    int64_t* shape, const int64_t* /*shape_shape*/,
    int64_t* cbox, const int64_t* /*cbox_shape*/,
    int64_t* left, const int64_t* left_shape,
    int64_t* right, const int64_t* /*right_shape*/,
    double* weight, const int64_t* /*weight_shape*/,
    double* active, const int64_t* /*active_shape*/,
    double* coarse, const int64_t* /*coarse_shape*/,
    int64_t* ghost, const int64_t* /*ghost_shape*/,
    int64_t num_threads,
    double* x, const int64_t* /*x_shape*/) {
    using namespace patchwork_blocks;
    const Block block(shape);
    // left, right and weight have one row per axis
    const i64 n = block.n2, across = left_shape[1];
    const i64* left_z = left + 2 * across;
    const i64* right_z = right + 2 * across;
    const double* weight_z = weight + 2 * across;
    block.each_row(num_threads, [&](i64 i, i64 j) {
        const double w0 = weight[i], w1 = weight[across + j];
        const i64 l0 = left[i] * cbox[1], r0 = right[i] * cbox[1];
        const i64 l1 = left[across + j], r1 = right[across + j];
        const double* ll = coarse + (l0 + l1) * cbox[2];
        const double* lr = coarse + (l0 + r1) * cbox[2];
        const double* rl = coarse + (r0 + l1) * cbox[2];
        const double* rr = coarse + (r0 + r1) * cbox[2];
        const double* on = active + block.row(i, j);
        double* to = x + block.boxed(i, j, ghost);
    #pragma omp simd
        for (i64 k = 0; k < n; ++k) {
            const i64 l = left_z[k], r = right_z[k];
            const double w = weight_z[k], v = 1.0 - w;
            const double total = w0 * (w1 * (w * ll[l] + v * ll[r])
                                       + (1.0 - w1) * (w * lr[l] + v * lr[r]))
                               + (1.0 - w0) * (w1 * (w * rl[l] + v * rl[r])
                                               + (1.0 - w1) * (w * rr[l] + v * rr[r]));
            to[k] += on[k] * total;
        }
    });
}
