// One half of a V-cycle of the matrix-free nodal multigrid, the CUDA version (GPU) of the
// stencil_cycle kernel (see stencil_cycle_numpy.py and patchwork/kernels/stencil_levels.cuh).
// Runs as one thread block, its threads meeting at __syncthreads() between phases.

#include "patchwork/kernels/stencil_levels.cuh"

template <typename W>
__global__ void stencil_cycle(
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
    long long up,
    long long steps,
    double lower,
    double upper,
    Array1D<W> xs,
    Array1D<W> bs,
    Array1D<W> step,
    Array1D<W> rest
) {
    using namespace patchwork_stencil_dev;
    const unsigned tid = (unsigned)threadIdx.x;
    const unsigned nthreads = (unsigned)blockDim.x;
    const Mesh m{levels, patches, coefs, systems, segments, nodes, counts,
                 link_nodes, link_starts, link_sources, zeros, transfers, inverse,
                 reaction};
    const i64 nsys = m.systems.shape[0];
    if (!up) {
        for (i64 sys = 0; sys + 1 < nsys; ++sys) {
            const System fine = system_of(m, sys);
            const System coarse = system_of(m, sys + 1);
            smooth_system<W>(fine, xs, fine.begin, bs, fine.begin, step, rest, steps,
                             lower, upper, true, tid, nthreads);
            fill_system<W>(fine, xs, fine.begin, tid, nthreads);
            runs_residual<W>(fine, xs, fine.begin, bs, fine.begin, rest, 0, tid,
                             nthreads);
            __syncthreads();
            irregular_system<W>(fine, true, xs, fine.begin, rest, 0, -1.0, tid,
                                nthreads);
            reduce_system<W>(fine, rest, 0, tid, nthreads);
            add_b_at_nodes<W>(fine, rest, 0, bs, fine.begin, tid, nthreads);
            restrict_rest<W>(fine, coarse, rest, 0, bs, coarse.begin, tid, nthreads);
        }
        return;
    }
    for (i64 sys = nsys - 2; sys >= 0; --sys) {
        const System fine = system_of(m, sys);
        const System coarse = system_of(m, sys + 1);
        fill_system<W>(coarse, xs, coarse.begin, tid, nthreads);
        if (coarse.lo == fine.lo)
            shared_live<W, true>(fine, coarse, fine, xs, coarse.begin, xs, fine.begin,
                                 tid, nthreads);
        prolong_add<W>(fine, coarse, xs, coarse.begin, fine.begin, tid, nthreads);
        __syncthreads();
        smooth_system<W>(fine, xs, fine.begin, bs, fine.begin, step, rest, steps,
                         lower, upper, false, tid, nthreads);
    }
}
