// The CUDA version of the dense_apply kernel: out = A x for a dense matrix in C order.
//
// One block of BLOCK = 32 threads (__init__.py) per row: the threads stride over the
// columns and add up their parts in shared memory. A kernel of our own, because CuPy
// refuses cuBLAS calls in the capture of a CUDA graph.

#include <cunumpy/array_view.cuh>

template <typename S>
__global__ void dense_apply(
    CArray2D<S> matrix,
    CArray1D<S> x,
    CArray1D<S> out
) {
    __shared__ S partial[32];
    const int lane = (int)threadIdx.x;
    const long long row = blockIdx.x;
    const long long columns = x.shape[0];
    S total = 0;
    for (long long k = lane; k < columns; k += 32) total += matrix(row, k) * x(k);
    partial[lane] = total;
    __syncthreads();
    for (int half = 16; half > 0; half >>= 1) {
        if (lane < half) partial[lane] += partial[lane + half];
        __syncthreads();
    }
    if (lane == 0) out(row) = partial[0];
}
