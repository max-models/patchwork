// The cell of a marker on the finest lattice of a hierarchy, shared by the CUDA versions of
// the scatter_patches and gather_patches kernels.
#ifndef PATCHWORK_PATCH_CELL_CUH
#define PATCHWORK_PATCH_CELL_CUH

// The position in finest cells and the cell; false outside the domain or for NaN, and on a
// periodic axis `reach` or more cells away. The rule of `place` in scatter_patches.hpp and
// of the locate_points and owner_points kernels.
__device__ __forceinline__ bool patch_place(
    double x, double low, double high, double spacing, long long cells, int periodic,
    double reach, double& local, long long& cell
) {
    if (periodic && !(x >= low && x < high)) {
        const double length = high - low;
        if (!(fabs((x - low) / spacing) < reach)) return false;
        double rest = fmod(x - low, length);
        if (rest < 0.0) rest += length;
        x = low + rest;
        if (x > high) x = high;
    }
    if (!(x >= low && x <= high)) return false;
    local = (x - low) / spacing;
    cell = (long long)local;
    if (cell > cells - 1) cell = cells - 1;
    return true;
}

#endif
