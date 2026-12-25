/* The C version (CPU) of the scatter_rows_3d kernel: see scatter_rows_3d_pyccel.py.
 *
 * With one OpenMP thread the markers are deposited straight into the field; with more,
 * each thread deposits a contiguous share of them into its own zeroed grid and the grids
 * are summed into the field (no atomics; the order of the sum, hence the last bits,
 * depends on the number of threads). The weights of the two nodes along z share one
 * factor: w * (gz * v) instead of w * gz * v (round-off; a build with -march=native fuses
 * multiply-adds too).
 *
 * Generic over the element type of the markers' rows and values (the Pyccel type
 * variable S): scatter_rows_3d_float64 and scatter_rows_3d_float32, from the body in
 * patchwork/kernels/scatter_rows_3d_body.h; the field and the arithmetic are double.
 *
 * Where the grid's node indices fit in 32 bits (`deposit_i32`), the markers go in blocks
 * of SUB, in two vector passes (AVX2 has no double-to-int64 conversion, so the 64-bit
 * version stays scalar): each marker's cell, node offsets and eight weights. Sorted
 * markers come in runs of one cell; the weights of a run are summed, four markers at a
 * time in vector lanes, and added to its eight nodes once (the sums change the order of
 * the additions: round-off). A block whose runs are short (more than one cell change in
 * four markers) adds each marker to its nodes from the weights instead. The 64-bit
 * version (`deposit_i64`) takes the grids too large for 32-bit indices.
 */
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* GCC keeps floating-point comparisons out of vectorised selects unless it may assume
 * that the code never reads the floating-point exception flags (Clang assumes that by
 * default). The results do not change. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-trapping-math")
#endif

static inline double wrapped(double rel, int64_t num, int64_t periodic) {
    const double n = (double)num;
    if (periodic == 0 || (rel >= 0.0 && rel < n)) return rel;
    return rel - n * floor(rel / n);
}

static inline int64_t left_of(double rel, int64_t last) {
    const int64_t i = (int64_t)rel;
    return i < 0 ? 0 : (i > last ? last : i);
}

static inline int64_t right_of(int64_t left, int64_t num) {
    return left + 1 == num ? 0 : left + 1;
}

static inline double fraction(double rel, int64_t left) {
    const double f = rel - (double)left;
    return f < 0.0 ? 0.0 : (f > 1.0 ? 1.0 : f);
}

/* Two neighbouring nodes along z in one 16-byte add (SSE2 on x86, NEON on Arm): half
 * the loads and stores of the scalar adds, and half the products. */
typedef double pair_t __attribute__((vector_size(16)));

static inline void add_pair(double *node, pair_t add) {
    pair_t sum;
    __builtin_memcpy(&sum, node, sizeof sum);
    sum += add;
    __builtin_memcpy(node, &sum, sizeof sum);
}

#define SUB 256
#define PAD (SUB + 24) /* rows not 4 kB apart: no false store-to-load aliasing */

typedef double v4d __attribute__((vector_size(32)));

/* A run of markers in one cell: its eight sums, from the scalar adds and the four
 * lanes of the vector ones, added to its nodes; the sums reset. */
static inline void flush(double *restrict field, double acc[8], v4d lanes[8],
                         const int32_t node[8]) {
    for (int j = 0; j < 8; ++j) {
        const v4d l = lanes[j];
        field[node[j]] += acc[j] + ((l[0] + l[1]) + (l[2] + l[3]));
        acc[j] = 0.0;
        lanes[j] = (v4d){0.0, 0.0, 0.0, 0.0};
    }
}

/* A coordinate relative to the grid in cells, wrapped on a periodic axis: shifted by
 * whole periods, `period` being n there and 0 on other axes. The shift is zero inside
 * the axis, so it needs no select; it multiplies by 1 / n, as a vector division is slow,
 * which moves a position within round-off of a multiple of the period to the other side
 * of it (node n - 1 with fraction 1 instead of node 0 with fraction 0, or the reverse):
 * the same deposit to round-off. Then its left node, clamped as a double between -1 and
 * the last before the conversion to 32 bits and above 0 as an integer, and the fraction.
 * The selects are written as x86's min and max (`a < b ? a : b`), one instruction each;
 * a NaN gives the last node and fraction 0. */
static inline double cell_of(double rel, double period, double inverse_n, double last,
                             int32_t *left) {
    rel -= period * floor(rel * inverse_n);
    double c = rel < last ? rel : last;
    c = c > -1.0 ? c : -1.0;
    int32_t i = (int32_t)c;
    i = i > 0 ? i : 0;
    *left = i;
    double f = rel - (double)i;
    f = f > 0.0 ? f : 0.0;
    return f < 1.0 ? f : 1.0;
}

/* the kernel for float64 and float32 markers (patchwork/kernels/scatter_rows_3d_body.h) */
#define SR_REAL double
#define SR_SUFFIX float64
#include "patchwork/kernels/scatter_rows_3d_body.h"

#define SR_REAL float
#define SR_SUFFIX float32
#include "patchwork/kernels/scatter_rows_3d_body.h"
