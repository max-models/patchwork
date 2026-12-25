// The transposed interpolation of a fine block's nodes into a coarse block's box.
//
// The CUDA version of the block_restrict kernel, with the arguments of
// block_restrict_pyccel.py (see its docstring): one thread per coarse box cell,
// gathering its fine nodes (no atomics); left, right and weight are not used. num_threads (the OpenMP threads of the host
// version) is not used.

#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

extern "C" __global__ void block_restrict(
    Array1D<long long> shape,
    Array1D<long long> cbox,
    Array2D<long long> start,
    Array2D<long long> fine,
    Array2D<double> share,
    Array2D<long long> left,
    Array2D<long long> right,
    Array2D<double> weight,
    Array1D<double> active,
    Array1D<double> r,
    long long num_threads,
    Array1D<double> coarse
) {
    long long c1 = cbox(1), c2 = cbox(2);
    CUNUMPY_THREAD_1D(cell, cbox(0) * c1 * c2);
    long long c = cell % c2;
    long long b = (cell / c2) % c1;
    long long a = cell / (c1 * c2);
    long long n1 = shape(1), n2 = shape(2);
    double total = 0.0;
    for (long long p0 = start(0, a); p0 < start(0, a + 1); ++p0) {
        long long f0 = fine(0, p0) * n1;
        for (long long p1 = start(1, b); p1 < start(1, b + 1); ++p1) {
            long long f1 = (f0 + fine(1, p1)) * n2;
            double w01 = share(0, p0) * share(1, p1);
            for (long long p2 = start(2, c); p2 < start(2, c + 1); ++p2) {
                long long row = f1 + fine(2, p2);
                total += w01 * share(2, p2) * active(row) * r(row);
            }
        }
    }
    coarse(cell) = total;
}
