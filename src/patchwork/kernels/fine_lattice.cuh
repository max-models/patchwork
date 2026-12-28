// The cell of the finest lattice that a position is in and its block of the marker maps,
// shared by the CUDA versions of the kernels cell_keys, owner_masks and owner_points; the
// C++ versions share fine_lattice.hpp, which gives the same cell.
#ifndef PATCHWORK_FINE_LATTICE_CUH
#define PATCHWORK_FINE_LATTICE_CUH

#include <cunumpy/array_view.cuh>

#include "patchwork/kernels/patch_cell.cuh"

// The cell along one axis; false outside the domain or for NaN. Double precision is slow on
// many GPUs, so the position is multiplied by `inverse` = 1 / spacing, and only next to a
// lattice plane or outside the domain do the comparisons and the division decide.
__device__ __forceinline__ bool lattice_cell(
    double x, double low, double high, double spacing, double inverse, long long cells,
    bool periodic, long long& cell
) {
    double part;
    if (patch_clear((x - low) * inverse, cells, cell, part)) return true;
    if (periodic && !(x >= low && x < high)) {
        // as the C++ version: fmod is exact and nothing is multiplied
        const double length = high - low;
        double rest = fmod(x - low, length);
        if (rest < 0.0) rest += length;
        x = low + rest;
        if (x > high) x = high;
    }
    if (!(x >= low && x <= high)) return false;
    cell = (long long)((x - low) / spacing);
    if (cell > cells - 1) cell = cells - 1;
    return true;
}

// The cell `fine` of a point on all axes (0 on the missing ones); `spacing` holds the three
// spacings and then their inverses.
__device__ __forceinline__ bool lattice_point(
    const Array1D<double>& x, const Array1D<double>& y, const Array1D<double>& z,
    long long point, long long ndim, const Array1D<double>& lower,
    const Array1D<double>& upper, const Array1D<long long>& periodic,
    const Array1D<double>& spacing, const Array1D<long long>& cells, long long fine[3]
) {
    fine[0] = fine[1] = fine[2] = 0;
    for (int axis = 0; axis < ndim; ++axis) {
        const double value = axis == 0 ? x(point) : axis == 1 ? y(point) : z(point);
        if (!lattice_cell(value, lower(axis), upper(axis), spacing(axis), spacing(3 + axis),
                          cells(axis), periodic(axis) == 1, fine[axis]))
            return false;
    }
    return true;
}

// The entry of a map with one value per block of 2^shift cells along each axis.
__device__ __forceinline__ long long lattice_block(
    const long long fine[3], const Array1D<long long>& cells, long long shift
) {
    long long blocks_y = cells(1) >> shift, blocks_z = cells(2) >> shift;
    if (blocks_y < 1) blocks_y = 1;
    if (blocks_z < 1) blocks_z = 1;
    return ((fine[0] >> shift) * blocks_y + (fine[1] >> shift)) * blocks_z
        + (fine[2] >> shift);
}

#endif
