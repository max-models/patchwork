// Gauss--Seidel over one colour of a CSR matrix's rows.
//
// The CUDA version of the csr_relax kernel, with the arguments of csr_relax_pyccel.py (see
// its docstring): one thread per row of the colour. num_threads (the OpenMP threads of the
// host version) is not used.

#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

template <typename Index>
__global__ void csr_relax(
    Array1D<Index> ptr,
    Array1D<Index> idx,
    Array1D<double> val,
    long long low,
    long long high,
    long long num_threads,
    Array1D<double> b,
    Array1D<double> x
) {
    CUNUMPY_THREAD_1D(place, high - low);
    long long row = low + place;
    double total = b(row);
    double diagonal = 0.0;
    for (long long k = ptr(row); k < ptr(row + 1); ++k) {
        long long column = idx(k);
        if (column == row) {
            diagonal += val(k);
        } else {
            total -= val(k) * x(column);
        }
    }
    x(row) = total / diagonal;
}
