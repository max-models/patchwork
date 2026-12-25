// The C++ version (CPU) of the block_chebyshev kernel.
//
// One Chebyshev-Jacobi step on a block: out = x + step with step = a d + c (b - A x) /
// diagonal; `zero` marks x = 0, `keep` stores the step in d.

#include "patchwork/kernels/block_rows.hpp"

extern "C" void block_chebyshev(
    int64_t* shape, const int64_t* /*shape_shape*/,
    int64_t* ghost, const int64_t* /*ghost_shape*/,
    int64_t* shifts, const int64_t* shifts_shape,
    double* coef, const int64_t* coef_shape,
    double a, double c, int64_t zero, int64_t keep, int64_t num_threads,
    double* b, const int64_t* /*b_shape*/,
    double* x, const int64_t* /*x_shape*/,
    double* d, const int64_t* /*d_shape*/,
    int64_t* out_ghost, const int64_t* /*out_ghost_shape*/,
    double* out, const int64_t* /*out_shape*/) {
    using namespace patchwork_blocks;
    const Block block(shape);
    const i64 n = block.n2, nodes = coef_shape[1], count = shifts_shape[0];
    i64 middle = 0;
    for (i64 q = 0; q < count; ++q)
        if (shifts[q] == 0) middle = q;
    block.each_row(num_threads, [&](i64 i, i64 j) {
        const i64 row = block.row(i, j);
        const double* from = x + block.boxed(i, j, ghost);
        const double* diagonal = coef + middle * nodes + row;
        double* last = d + row;
        double* to = out + block.boxed(i, j, out_ghost);
        subtract_stencil(n, zero ? 0 : count, shifts, coef + row, nodes, from, b + row, to);
    #pragma omp simd
        for (i64 k = 0; k < n; ++k) to[k] = c * to[k] / diagonal[k];
        if (a != 0.0)
    #pragma omp simd
            for (i64 k = 0; k < n; ++k) to[k] += a * last[k];
        if (keep)
    #pragma omp simd
            for (i64 k = 0; k < n; ++k) last[k] = to[k];
        if (!zero)
    #pragma omp simd
            for (i64 k = 0; k < n; ++k) to[k] += from[k];
    });
}
