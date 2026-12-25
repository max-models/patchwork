// The C++ version (CPU) of the block_stencil kernel.
//
// out = A x, or b - A x with `residual`, for a stencil on a block.

#include "patchwork/kernels/block_rows.hpp"

extern "C" void block_stencil(
    int64_t* shape, const int64_t* /*shape_shape*/,
    int64_t* ghost, const int64_t* /*ghost_shape*/,
    int64_t* shifts, const int64_t* shifts_shape,
    double* coef, const int64_t* coef_shape,
    double* x, const int64_t* /*x_shape*/,
    double* b, const int64_t* /*b_shape*/,
    int64_t residual, int64_t num_threads,
    double* out, const int64_t* /*out_shape*/) {
    using namespace patchwork_blocks;
    const Block block(shape);
    const i64 n = block.n2, nodes = coef_shape[1];
    block.each_row(num_threads, [&](i64 i, i64 j) {
        const i64 row = block.row(i, j);
        double* to = out + row;
        subtract_stencil(n, shifts_shape[0], shifts, coef + row, nodes,
                         x + block.boxed(i, j, ghost), residual ? b + row : nullptr, to);
        if (!residual)
            for (i64 k = 0; k < n; ++k) to[k] = -to[k];
    });
}
