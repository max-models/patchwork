// The CUDA version of the csr_combine kernel: one thread per row.
//
// See csr_combine_numpy.py for the arguments. A row reads x and its own b, and x is not out,
// so the threads need no order.

#include <cunumpy/array_view.cuh>
#include <cunumpy/index.cuh>

extern "C" __global__ void csr_combine(
    CArray1D<int> ptr,
    CArray1D<int> idx,
    CArray1D<double> val,
    double alpha,
    double beta,
    CArray1D<double> b,
    CArray1D<double> x,
    CArray1D<double> out
) {
    CUNUMPY_THREAD_1D(row, out.shape[0]);
    double total = 0.0;
    const int end = ptr(row + 1);
    for (int k = ptr(row); k < end; ++k) total += val(k) * x(idx(k));
    total *= beta;
    out(row) = alpha == 0.0 ? total : alpha * b(row) + total;
}
