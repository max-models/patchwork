// One Chebyshev (or damped Jacobi) step on a block with one ghost layer.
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
    Array1D<double> inverse,
    double a,
    double c,
    long long product,
    long long zero,
    long long num_threads,
    Array1D<double> b,
    Array1D<double> last,
    Array1D<double> residual,
    Array1D<double> x,
    Array1D<double> step
) {
    long long n1 = shape(1), n2 = shape(2);
    CUNUMPY_THREAD_1D(row, shape(0) * n1 * n2);
    long long k = row % n2;
    long long j = (row / n2) % n1;
    long long i = row / (n1 * n2);
    long long e1 = n1 + 2 * ghost(1), e2 = n2 + 2 * ghost(2);
    long long center = ((i + ghost(0)) * e1 + j + ghost(1)) * e2 + k + ghost(2);
    double r = product == 2 ? b(row) : residual(row);
    if (product != 0) {
        for (long long q = 0; q < shifts.shape[0]; ++q) {
            r -= coef(q, row) * last(center + shifts(q));
        }
        residual(row) = r;
    }
    double value = c * inverse(row) * r;
    if (a != 0.0) {
        value += a * last(center);
    }
    step(center) = value;
    x(row) = (zero != 0 && a == 0.0) ? value : x(row) + value;
}
