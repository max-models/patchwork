// The C++ version (CPU) of the scatter_rows_2d kernel: see scatter_rows_2d_pyccel.py.
//
// With one OpenMP thread the markers are deposited straight into the field; with more,
// each contiguous share of them goes into its own zeroed grid and the grids
// are summed into the field (no atomics; the order of the sum, hence the last bits,
// depends on the number of threads). Indices are clamped as integers and the operations
// are those of the Pyccel version, but for the weights of the two nodes along y, which
// share one factor: gx * (gy * v) instead of gx * gy * v (round-off; a build with
// -march=native fuses multiply-adds too).
//
// Real is the element type of the markers' rows and values (the Pyccel type variable S),
// double or float; the field and the arithmetic are double.
#include <cstdint>
#include <cstdlib>
#include <cmath>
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

// Two neighbouring nodes along y in one 16-byte add (SSE2 on x86, NEON on Arm): half
// the loads and stores of the scalar adds.
typedef double pair_t __attribute__((vector_size(16)));

static inline void add_pair(double *node, pair_t add) {
    pair_t sum;
    __builtin_memcpy(&sum, node, sizeof sum);
    sum += add;
    __builtin_memcpy(node, &sum, sizeof sum);
}

template <typename Real>
static void deposit(int64_t first, int64_t last, const Real *__restrict px,
                    const Real *__restrict py, const Real *__restrict values,
                    double *__restrict field, double lower_x, double lower_y, double ix,
                    double iy, int64_t num_x, int64_t num_y, int64_t periodic_x,
                    int64_t periodic_y) {
    const int64_t last_x = num_x - 2 + periodic_x, last_y = num_y - 2 + periodic_y;
    for (int64_t m = first; m < last; ++m) {
        const double v = (double)values[m];
        if (v == 0.0) continue;
        const double rx = wrapped(((double)px[m] - lower_x) * ix, num_x, periodic_x);
        const int64_t il = left_of(rx, last_x);
        const double fx = fraction(rx, il);
        const int64_t ir = right_of(il, num_x);
        const double ry = wrapped(((double)py[m] - lower_y) * iy, num_y, periodic_y);
        const int64_t jl = left_of(ry, last_y);
        const double fy = fraction(ry, jl);
        const int64_t jr = right_of(jl, num_y);
        const double gx = 1.0 - fx, gy = 1.0 - fy;
        const int64_t rl = il * num_y, rr = ir * num_y;
        if (jr == jl + 1) {
            const pair_t along = {gy * v, fy * v};
            add_pair(field + rl + jl, gx * along);
            add_pair(field + rr + jl, fx * along);
        } else {
            // the periodic wrap along y: the upper node is the first one
            field[rl + jl] += gx * gy * v;
            field[rr + jl] += fx * gy * v;
            field[rl + jr] += gx * fy * v;
            field[rr + jr] += fx * fy * v;
        }
    }
}

template <typename Real>
void scatter_rows_2d(
    Real *px, const int64_t *px_shape, Real *py, const int64_t *py_shape,
    Real *values, const int64_t *values_shape, double *field,
    const int64_t *field_shape, double lower_x, double lower_y, double cell_size_x,
    double cell_size_y, int64_t num_x, int64_t num_y, int64_t periodic_x,
    int64_t periodic_y) {
    (void)py_shape; (void)values_shape;
    const int64_t n = px_shape[0], nodes = field_shape[0];
    const double ix = 1.0 / cell_size_x, iy = 1.0 / cell_size_y;
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    // a grid per thread pays only with many markers per node
    if (threads == 1 || n < 20000 || n < nodes) {
        deposit(0, n, px, py, values, field, lower_x, lower_y, ix, iy, num_x, num_y,
                periodic_x, periodic_y);
        return;
    }
    double *grids = static_cast<double *>(
        calloc((size_t)threads * (size_t)nodes, sizeof(double)));
    if (grids == nullptr) {
        deposit(0, n, px, py, values, field, lower_x, lower_y, ix, iy, num_x, num_y,
                periodic_x, periodic_y);
        return;
    }
    const int64_t share = (n + threads - 1) / threads;
    #pragma omp parallel num_threads(threads)
    {
        // a loop over the parts: the team may be smaller than asked for
        #pragma omp for schedule(static)
        for (int t = 0; t < threads; ++t) {
            const int64_t first = t * share < n ? t * share : n;
            const int64_t last = first + share < n ? first + share : n;
            deposit(first, last, px, py, values, grids + (size_t)t * nodes,
                    lower_x, lower_y, ix, iy, num_x, num_y, periodic_x, periodic_y);
        }
        #pragma omp for schedule(static)
        for (int64_t node = 0; node < nodes; ++node) {
            double total = field[node];
            for (int k = 0; k < threads; ++k) total += grids[(size_t)k * nodes + node];
            field[node] = total;
        }
    }
    free(grids);
}
