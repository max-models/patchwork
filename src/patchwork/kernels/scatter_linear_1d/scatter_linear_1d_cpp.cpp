// The C++ version (CPU) of the scatter_linear_1d kernel: see scatter_linear_1d_pyccel.py.
//
// The same nodes, weights and operations, without fused multiply-adds (the same field as
// a Pyccel build that does not contract them, on one thread). On several OpenMP threads
// each contiguous share of the markers, one per thread asked for, goes into its own grid
// and the grids are added to the field.
// Taken for C-contiguous arrays; cunumpy runs the Pyccel version for strided ones.
#include <cstdint>
#include <cstdlib>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

// MIN_PARALLEL_MARKERS of the Pyccel version
constexpr int64_t MIN_PARALLEL = 20000;

// the OpenMP thread count, 1 without OpenMP
static int scatter_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// Real is the element type of the markers (positions and values), double or float; the
// field and the arithmetic are double in both.
template <typename Real>
static void deposit(int64_t first, int64_t last, const Real *__restrict positions,
                    const Real *__restrict values, double *__restrict grid, double lower_x,
                    double cell_size, int64_t num, int64_t periodic) {
    const double n = (double)num;
    for (int64_t m = first; m < last; ++m) {
        const double value = (double)values[m];
        if (value == 0.0) continue;  // a dead marker, whatever its position
        double rel = ((double)positions[m] - lower_x) / cell_size;
        int64_t left, right;
        if (periodic == 1) {
            // patchwork's periodic_position, left_node and right_node
            if (!(rel >= 0.0 && rel < n)) rel = rel - n * floor(rel / n);
            left = (int64_t)rel >= num ? num - 1 : (int64_t)rel;
            right = left + 1 == num ? 0 : left + 1;
        } else {
            const int64_t i = rel >= 0.0 ? (int64_t)rel : 0;
            left = i > num - 2 ? num - 2 : i;
            right = left + 1;
        }
        const double d = rel - (double)left;
        const double fraction = d < 0.0 ? 0.0 : (d > 1.0 ? 1.0 : d);
        grid[left] += (1.0 - fraction) * value;
        grid[right] += fraction * value;
    }
}

template <typename Real>
void scatter_linear_1d(Real *positions, const int64_t *positions_shape, Real *values,
                       const int64_t *values_shape, double *field,
                       const int64_t *field_shape, double lower_x, double cell_size,
                       int64_t num_gridpoints, int64_t periodic_x) {
    (void)values_shape;
    const int64_t n = positions_shape[0], nodes = field_shape[0];
    int threads = scatter_threads();
    if (threads == 1 || n < MIN_PARALLEL || n < nodes) {
        deposit(0, n, positions, values, field, lower_x, cell_size, num_gridpoints,
                periodic_x);
        return;
    }
    double *grids = static_cast<double *>(
        calloc((size_t)threads * (size_t)num_gridpoints, sizeof(double)));
    if (grids == nullptr) {
        deposit(0, n, positions, values, field, lower_x, cell_size, num_gridpoints,
                periodic_x);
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
            deposit(first, last, positions, values,
                    grids + (size_t)t * num_gridpoints, lower_x, cell_size,
                    num_gridpoints, periodic_x);
        }
        #pragma omp for schedule(static)
        for (int64_t node = 0; node < nodes; ++node) {
            double total = 0.0;
            for (int k = 0; k < threads; ++k) total += grids[(size_t)k * num_gridpoints + node];
            field[node] += total;
        }
    }
    free(grids);
}
