// Add a CSR matrix's product to a vector: out = keep * out + scale * A x.
//
// The CUDA version of the csr_apply kernel, with the arguments of csr_apply_pyccel.py (see
// its docstring): one thread per row. num_threads (the OpenMP threads of the host version)
// is not used. A template over the types of the indices and of the
// values, vectors and sums.

#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

template <typename Index, typename Real>
__global__ void csr_apply(
    Array1D<Index> ptr,
    Array1D<Index> idx,
    Array1D<Real> val,
    double keep,
    double scale,
    long long num_threads,
    Array1D<Real> x,
    Array1D<Real> out
) {
    CUNUMPY_THREAD_1D(row, out.shape[0]);
    Real total = 0;
    for (long long k = ptr(row); k < ptr(row + 1); ++k) {
        total += val(k) * x(idx(k));
    }
    out(row) = keep == 0.0 ? Real(scale) * total : Real(keep) * out(row) + Real(scale) * total;
}
