// The rows of a rank's block, for the C++ versions of the block_* kernels.
//
// A block has shape[0] x shape[1] x shape[2] own nodes in C order; a boxed array adds
// ghost[d] nodes on both sides of every axis. A stencil has one coefficient per own node
// and shift, the shifts being offsets in the boxed array.

#ifndef PATCHWORK_KERNELS_BLOCK_ROWS_HPP
#define PATCHWORK_KERNELS_BLOCK_ROWS_HPP

#include <cstdint>

namespace patchwork_blocks {

using i64 = std::int64_t;

struct Block {
    i64 n0, n1, n2;

    explicit Block(const i64* shape) : n0(shape[0]), n1(shape[1]), n2(shape[2]) {}

    // The first own node of row (i, j) in an array without ghosts.
    i64 row(i64 i, i64 j) const { return (i * n1 + j) * n2; }

    // The same in an array with ghosts.
    i64 boxed(i64 i, i64 j, const i64* ghost) const {
        return ((i + ghost[0]) * (n1 + 2 * ghost[1]) + j + ghost[1]) * (n2 + 2 * ghost[2])
               + ghost[2];
    }

    // Calls body(i, j) for every row on the threads.
    template <typename Body>
    void each_row(i64 num_threads, Body&& body) const {
#pragma omp parallel for num_threads(num_threads) if (num_threads > 1) schedule(static)
        for (i64 i = 0; i < n0; ++i)
            for (i64 j = 0; j < n1; ++j) body(i, j);
    }
};

// out[k] = start[k] - sum_q coef[q][k] x[k + shifts[q]] for COUNT shifts (`start` 0 if null).
template <int COUNT>
inline void subtract_fixed(i64 n, const i64* shifts, const double* coef, i64 nodes,
                           const double* x, const double* start, double* out) {
    const double* c[COUNT];
    const double* v[COUNT];
    for (int q = 0; q < COUNT; ++q) {
        c[q] = coef + q * nodes;
        v[q] = x + shifts[q];
    }
    if (start) {
#pragma omp simd
        for (i64 k = 0; k < n; ++k) {
            double total = start[k];
            for (int q = 0; q < COUNT; ++q) total -= c[q][k] * v[q][k];
            out[k] = total;
        }
    } else {
#pragma omp simd
        for (i64 k = 0; k < n; ++k) {
            double total = 0.0;
            for (int q = 0; q < COUNT; ++q) total -= c[q][k] * v[q][k];
            out[k] = total;
        }
    }
}

// The same for any number of shifts; 5 and 7 (2D and 3D) in one pass over the row.
inline void subtract_stencil(i64 n, i64 count, const i64* shifts, const double* coef,
                             i64 nodes, const double* x, const double* start, double* out) {
    if (count == 7) {
        subtract_fixed<7>(n, shifts, coef, nodes, x, start, out);
        return;
    }
    if (count == 5) {
        subtract_fixed<5>(n, shifts, coef, nodes, x, start, out);
        return;
    }
    for (i64 k = 0; k < n; ++k) out[k] = start ? start[k] : 0.0;
    for (i64 q = 0; q < count; ++q) {
        const double* c = coef + q * nodes;
        const double* v = x + shifts[q];
#pragma omp simd
        for (i64 k = 0; k < n; ++k) out[k] -= c[k] * v[k];
    }
}

}  // namespace patchwork_blocks

#endif  // PATCHWORK_KERNELS_BLOCK_ROWS_HPP
