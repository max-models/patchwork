// The CUDA version of the csr_chebyshev kernel: one thread per row.
//
// See csr_chebyshev_numpy.py for the arguments. A row reads x and its own b and d, and x is
// not out, so the threads need no order.

#include <cunumpy/array_view.cuh>
#include <cunumpy/index.cuh>

extern "C" __global__ void csr_chebyshev(
    CArray1D<int> ptr,
    CArray1D<int> idx,
    CArray1D<double> val,
    CArray1D<double> inverse_diagonal,
    double a,
    double c,
    CArray1D<double> b,
    CArray1D<double> x,
    CArray1D<double> d,
    CArray1D<double> out
) {
    CUNUMPY_THREAD_1D(row, out.shape[0]);
    double product = 0.0;
    const int end = ptr(row + 1);
    for (int k = ptr(row); k < end; ++k) product += val(k) * x(idx(k));
    double change = c * inverse_diagonal(row) * (b(row) - product);
    if (a != 0.0) change += a * d(row);
    d(row) = change;
    out(row) = x(row) + change;
}
