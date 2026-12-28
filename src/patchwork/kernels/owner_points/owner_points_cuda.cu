// The CUDA version of the owner_points kernel: one thread per point.

#include <cunumpy/array_view.cuh>
#include <cunumpy/index.cuh>

#include "patchwork/kernels/fine_lattice.cuh"

extern "C" __global__ void owner_points(
    Array1D<double> x,
    Array1D<double> y,
    Array1D<double> z,
    long long ndim,
    Array1D<double> lower,
    Array1D<double> upper,
    Array1D<long long> periodic,
    Array1D<double> finest_spacing,
    Array1D<long long> finest_cells,
    long long block_shift,
    Array1D<int> owner_map,
    Array1D<int> owners
) {
    CUNUMPY_THREAD_1D(point, x.shape[0]);
    long long fine[3];
    const bool inside = lattice_point(x, y, z, point, ndim, lower, upper, periodic,
                                      finest_spacing, finest_cells, fine);
    owners(point) = inside ? owner_map(lattice_block(fine, finest_cells, block_shift)) : -1;
}
