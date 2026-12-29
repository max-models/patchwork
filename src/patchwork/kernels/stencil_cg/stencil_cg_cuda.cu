// One step of conjugate gradients on the matrix-free nodal operator, the CUDA version (GPU)
// of the stencil_cg kernel (see stencil_cg_numpy.py and patchwork/kernels/stencil_levels.cuh).
// Runs as one thread block, its threads meeting at __syncthreads() between phases.

#include "patchwork/kernels/stencil_levels.cuh"

template <typename W>
__global__ void stencil_cg(
    Array2D<long long> levels,
    Array2D<long long> patches,
    Array2D<double> coefs,
    Array2D<long long> systems,
    Array2D<int> segments,
    Array1D<int> nodes,
    Array1D<int> counts,
    Array1D<int> link_nodes,
    Array1D<int> link_starts,
    Array1D<int> link_sources,
    Array1D<int> zeros,
    Array2D<long long> transfers,
    Array1D<double> inverse,
    Array1D<double> reaction,
    long long threads,
    double scale,
    Array1D<W> z,
    Array1D<double> direction,
    Array1D<double> image,
    Array1D<double> x,
    Array1D<double> residual,
    Array1D<double> sums
) {
    __shared__ double shared[1024];
    using namespace patchwork_stencil_dev;
    const unsigned tid = (unsigned)threadIdx.x;
    const unsigned nthreads = (unsigned)blockDim.x;
    const Mesh m{levels, patches, coefs, systems, segments, nodes, counts,
                 link_nodes, link_starts, link_sources, zeros, transfers, inverse,
                 reaction};
    conjugate_gradient<W>(m, scale, z, direction, image, x, residual, sums, tid,
                          nthreads, shared);
}
