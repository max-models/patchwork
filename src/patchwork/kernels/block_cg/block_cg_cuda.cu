// The vector updates of a conjugate-gradient step, in one pass.
//
// The CUDA version of the block_cg kernel, with the arguments of block_cg_pyccel.py
// (see its docstring): one thread per own node. num_threads (the OpenMP threads of
// the host version) is not used.

#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

extern "C" __global__ void block_cg(
    Array1D<long long> shape,
    Array1D<long long> ghost,
    double alpha,
    long long direction,
    long long num_threads,
    Array1D<double> d,
    Array1D<double> q,
    Array1D<double> x,
    Array1D<double> box,
    Array1D<double> r
) {
    long long n1 = shape(1), n2 = shape(2);
    CUNUMPY_THREAD_1D(row, shape(0) * n1 * n2);
    if (direction != 0) {
        long long k = row % n2;
        long long j = (row / n2) % n1;
        long long i = row / (n1 * n2);
        long long e1 = n1 + 2 * ghost(1), e2 = n2 + 2 * ghost(2);
        long long center = ((i + ghost(0)) * e1 + j + ghost(1)) * e2 + k + ghost(2);
        double value = q(row) + alpha * d(row);
        d(row) = value;
        box(center) = value;
    } else {
        x(row) += alpha * d(row);
        r(row) -= alpha * q(row);
    }
}
