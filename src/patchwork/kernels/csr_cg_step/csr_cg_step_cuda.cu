// One step of preconditioned conjugate gradients, the CUDA version (GPU) of the
// csr_cg_step kernel (see csr_cg_step_numpy.py): one thread block, its threads meeting at
// __syncthreads() between the phases that depend on each other.

#include "cunumpy/array_view.cuh"

namespace {

__device__ __forceinline__ double block_sum(double value, unsigned tid,
                                            unsigned nthreads, double* shared) {
    shared[tid] = value;
    __syncthreads();
    for (unsigned s = 1; s < nthreads; s <<= 1) {
        if (tid % (2 * s) == 0 && tid + s < nthreads) shared[tid] += shared[tid + s];
        __syncthreads();
    }
    const double total = shared[0];
    __syncthreads();
    return total;
}

}  // namespace

template <typename Index>
__global__ void csr_cg_step(
    Array1D<Index> ptr,
    Array1D<Index> idx,
    Array1D<double> val,
    long long num_threads,
    Array1D<double> z,
    Array1D<double> direction,
    Array1D<double> image,
    Array1D<double> x,
    Array1D<double> residual,
    Array1D<double> sums
) {
    __shared__ double shared[1024];
    const long long rows = x.shape[0];
    const unsigned tid = (unsigned)threadIdx.x;
    const unsigned nthreads = (unsigned)blockDim.x;
    double mine = 0.0;
    for (long long i = tid; i < rows; i += nthreads)
        mine += residual(i) * z(i);
    const double rz = block_sum(mine, tid, nthreads, shared);
    const double before = sums(0);
    const double beta = before != 0.0 ? rz / before : 0.0;
    for (long long i = tid; i < rows; i += nthreads)
        direction(i) = z(i) + beta * direction(i);
    __syncthreads();
    double total = 0.0;
    for (long long i = tid; i < rows; i += nthreads) {
        double row = 0.0;
        for (long long k = ptr(i); k < (long long)ptr(i + 1); ++k)
            row += val(k) * direction(idx(k));
        image(i) = row;
        total += row * direction(i);
    }
    const double product = block_sum(total, tid, nthreads, shared);
    const double alpha = rz / product;
    double square = 0.0;
    for (long long i = tid; i < rows; i += nthreads) {
        x(i) += alpha * direction(i);
        residual(i) -= alpha * image(i);
        square += residual(i) * residual(i);
    }
    const double norm = block_sum(square, tid, nthreads, shared);
    if (tid == 0) {
        sums(0) = rz;
        sums(1) = product;
        sums(2) = norm;
    }
}
