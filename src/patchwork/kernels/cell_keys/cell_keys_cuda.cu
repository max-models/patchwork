// The CUDA version of the cell_keys kernel: one thread per point.

#include <cunumpy/array_view.cuh>
#include <cunumpy/index.cuh>

#include "patchwork/kernels/fine_lattice.cuh"

extern "C" __global__ void cell_keys(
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
    Array1D<int> key_map,
    Array1D<long long> keys
) {
    CUNUMPY_THREAD_1D(point, x.shape[0]);
    long long fine[3];
    const bool inside = lattice_point(x, y, z, point, ndim, lower, upper, periodic,
                                      finest_spacing, finest_cells, fine);
    long long key = -1;
    if (inside) {
        const long long owner = key_map(lattice_block(fine, finest_cells, block_shift));
        if (owner >= 0)
            key = ((owner * finest_cells(0) + fine[0]) * finest_cells(1) + fine[1])
                * finest_cells(2) + fine[2];
    }
    keys(point) = key;
}
