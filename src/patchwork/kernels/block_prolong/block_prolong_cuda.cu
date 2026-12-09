// Add the interpolation of a coarse block's box to a fine block's nodes.
//
// The CUDA version of the block_prolong kernel, with the arguments of
// block_prolong_pyccel.py (see its docstring): one thread per fine node.
// num_threads (the OpenMP threads of the host version) is not used.

#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

extern "C" __global__ void block_prolong(
    Array1D<long long> shape,
    Array1D<long long> cbox,
    Array2D<long long> left,
    Array2D<long long> right,
    Array2D<double> weight,
    Array1D<double> active,
    Array1D<double> coarse,
    Array1D<long long> ghost,
    long long num_threads,
    Array1D<double> x
) {
    long long n1 = shape(1), n2 = shape(2);
    CUNUMPY_THREAD_1D(row, shape(0) * n1 * n2);
    long long k = row % n2;
    long long j = (row / n2) % n1;
    long long i = row / (n1 * n2);
    long long cell[3][2] = {
        {left(0, i), right(0, i)}, {left(1, j), right(1, j)}, {left(2, k), right(2, k)}
    };
    double w[3][2] = {
        {weight(0, i), 1.0 - weight(0, i)},
        {weight(1, j), 1.0 - weight(1, j)},
        {weight(2, k), 1.0 - weight(2, k)}
    };
    double total = 0.0;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            long long base = (cell[0][a] * cbox(1) + cell[1][b]) * cbox(2);
            double wab = w[0][a] * w[1][b];
            for (int c = 0; c < 2; ++c) {
                total += wab * w[2][c] * coarse(base + cell[2][c]);
            }
        }
    }
    long long e1 = n1 + 2 * ghost(1), e2 = n2 + 2 * ghost(2);
    long long center = ((i + ghost(0)) * e1 + j + ghost(1)) * e2 + k + ghost(2);
    x(center) += active(row) * total;
}
