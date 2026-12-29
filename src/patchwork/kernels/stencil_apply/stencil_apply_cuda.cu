// The operator of the matrix-free nodal multigrid and its parts, the CUDA version (GPU) of
// the stencil_apply kernel (see stencil_apply_numpy.py and patchwork/kernels/stencil_levels.cuh).
// Runs as one thread block, its threads meeting at __syncthreads() between dependent phases.

#include "patchwork/kernels/stencil_levels.cuh"

extern "C" __global__ void stencil_apply(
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
    long long system,
    long long what,
    Array1D<double> x,
    Array1D<double> out
) {
    using namespace patchwork_stencil_dev;
    const unsigned tid = (unsigned)threadIdx.x;
    const unsigned nthreads = (unsigned)blockDim.x;
    const Mesh m{levels, patches, coefs, systems, segments, nodes, counts,
                 link_nodes, link_starts, link_sources, zeros, transfers, inverse,
                 reaction};
    const System s = system_of(m, system);
    if (what == 0) {
        fill_system<double>(s, x, 0, tid, nthreads);
        double unused = 0.0;
        runs_image<double, false>(s, x, 0, out, 0, tid, nthreads, unused);
        __syncthreads();
        irregular_system<double>(s, true, x, 0, out, 0, 1.0, tid, nthreads);
        reduce_system<double>(s, out, 0, tid, nthreads);
    } else if (what == 1) {
        irregular_system<double>(s, false, out, 0, out, 0, 1.0, tid, nthreads);
        reduce_system<double>(s, out, 0, tid, nthreads);
        if (tid == 0) {
            long long place = s.places;
            for (i64 level = s.lo; level <= s.hi; ++level)
                for (i64 p = m.levels(level, 0); p < m.levels(level, 1); ++p) {
                    i64 low, high;
                    node_range(m, s, level, p, low, high);
                    for (i64 k = low; k < high; ++k) {
                        const i64 local = (i64)m.nodes(k) - s.first;
                        const double value = out(local);
                        m.inverse(place++) = value > 0.0 ? 1.0 / value : 0.0;
                    }
                }
        }
    } else if (what == 2) {
        reduce_system<double>(s, x, 0, tid, nthreads);
    } else if (what == 3) {
        fill_system<double>(s, x, 0, tid, nthreads);
    } else {
        const System coarse = system_of(m, system + 1);
        restrict_rest<double>(s, coarse, x, 0, out, 0, tid, nthreads);
    }
}
