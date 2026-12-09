// One Chebyshev (or damped Jacobi) step on a block's box.
//
// The CUDA version of the block_chebyshev kernel, with the arguments of
// block_chebyshev_pyccel.py (see its docstring): one thread per own node of the
// block. num_threads (the OpenMP threads of the host version) is not used.

#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

extern "C" __global__ void block_chebyshev(
    Array1D<long long> shape,
    Array1D<long long> ghost,
    Array1D<long long> shifts,
    Array2D<double> coef,
    double a,
    double c,
    long long zero,
    long long keep,
    long long num_threads,
    Array1D<double> b,
    Array1D<double> x,
    Array1D<double> d,
    Array1D<long long> out_ghost,
    Array1D<double> out
) {
    long long n1 = shape(1), n2 = shape(2);
    CUNUMPY_THREAD_1D(row, shape(0) * n1 * n2);
    long long k = row % n2;
    long long j = (row / n2) % n1;
    long long i = row / (n1 * n2);
    long long e1 = n1 + 2 * ghost(1), e2 = n2 + 2 * ghost(2);
    long long center = ((i + ghost(0)) * e1 + j + ghost(1)) * e2 + k + ghost(2);
    long long f1 = n1 + 2 * out_ghost(1), f2 = n2 + 2 * out_ghost(2);
    long long place =
        ((i + out_ghost(0)) * f1 + j + out_ghost(1)) * f2 + k + out_ghost(2);
    double r = b(row);
    double diagonal = 0.0;
    for (long long q = 0; q < shifts.shape[0]; ++q) {
        if (shifts(q) == 0) {
            diagonal = coef(q, row);
        }
        if (zero == 0) {
            r -= coef(q, row) * x(center + shifts(q));
        }
    }
    double value = c * r / diagonal;
    if (a != 0.0) {
        value += a * d(row);
    }
    if (keep != 0) {
        d(row) = value;
    }
    out(place) = zero != 0 ? value : x(center) + value;
}
