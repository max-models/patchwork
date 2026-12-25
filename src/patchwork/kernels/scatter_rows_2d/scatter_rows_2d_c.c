/* The C version (CPU) of the scatter_rows_2d kernel: see scatter_rows_2d_pyccel.py.
 *
 * With one OpenMP thread the markers are deposited straight into the field; with more,
 * each thread deposits a contiguous share of them into its own zeroed grid and the grids
 * are summed into the field (no atomics; the order of the sum, hence the last bits,
 * depends on the number of threads). Indices are clamped as integers and the operations
 * are those of the Pyccel version, but for the weights of the two nodes along y, which
 * share one factor: gx * (gy * v) instead of gx * gy * v (round-off; a build with
 * -march=native fuses multiply-adds too).
 *
 * Generic over the element type of the markers' rows and values (the Pyccel type
 * variable S): scatter_rows_2d_float64 and scatter_rows_2d_float32, from the body in
 * patchwork/kernels/scatter_rows_2d_body.h; the field and the arithmetic are double.
 */
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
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

/* Two neighbouring nodes along y in one 16-byte add (SSE2 on x86, NEON on Arm): half
 * the loads and stores of the scalar adds. */
typedef double pair_t __attribute__((vector_size(16)));

static inline void add_pair(double *node, pair_t add) {
    pair_t sum;
    __builtin_memcpy(&sum, node, sizeof sum);
    sum += add;
    __builtin_memcpy(node, &sum, sizeof sum);
}

/* the kernel for float64 and float32 markers (patchwork/kernels/scatter_rows_2d_body.h) */
#define SR2_REAL double
#define SR2_SUFFIX float64
#include "patchwork/kernels/scatter_rows_2d_body.h"

#define SR2_REAL float
#define SR2_SUFFIX float32
#include "patchwork/kernels/scatter_rows_2d_body.h"
