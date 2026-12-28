// The cell of a marker on the finest lattice of a hierarchy, and the cell across the wall of
// a gap, shared by the CUDA versions of the scatter_patches and gather_patches kernels.
//
// Double precision is slow on many GPUs (1/64 of the float rate on consumer ones), so these
// functions divide only where the result depends on it.
#ifndef PATCHWORK_PATCH_CELL_CUH
#define PATCHWORK_PATCH_CELL_CUH

// The marker that this thread of a deposit takes. Groups of 4 neighbours go to different
// blocks: in sorted order they add to the same nodes, and the atomic additions of one block
// would queue up. (Single markers read the positions from memory less well.)
__device__ __forceinline__ long long patch_deposit_marker() {
    const long long group = threadIdx.x / 4;
    return (group * gridDim.x + blockIdx.x) * 4 + threadIdx.x % 4;
}

// The cell and `part` = local - cell of a position in finest cells that was multiplied by
// the inverse spacing: true if it is so far inside a cell of the domain that a division
// gives the same cell.
__device__ __forceinline__ bool patch_clear(
    double local, long long cells, long long& cell, double& part
) {
    // saturates; for NaN part is NaN or the cell negative
    const int near = (int)local;
    part = local - (double)near;
    // the product is within 2 eps * cells of the quotient; the margin is over twice that
    const float inside = (float)part, margin = fmaxf(1.0e-6f, 1.0e-15f * (float)cells);
    cell = near;
    return cell >= 0 && cell < cells && inside > margin && 1.0f - inside > margin;
}

// The position in finest cells, the cell and `part` = position - cell; false outside the
// domain or for NaN, and on a periodic axis `reach` or more cells away. The rule of `place`
// in scatter_patches.hpp and of the locate_points and owner_points kernels, with the same
// cell. Where the product with `inverse` = 1 / spacing is clearly inside a cell of the
// domain, that is all; the comparisons and the division of those kernels follow only next
// to a lattice plane, where the last bit decides, and outside the domain.
__device__ __forceinline__ bool patch_place(
    double x, double low, double high, double spacing, double inverse, long long cells,
    int periodic, double reach, double& local, long long& cell, double& part
) {
    local = (x - low) * inverse;
    if (patch_clear(local, cells, cell, part)) return true;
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
    part = local - (double)cell;
    return true;
}

// Where in the cell `node` of a patch 2^shift finest cells wide the position is, 0 to 1.
__device__ __forceinline__ double patch_fraction(
    double part, long long cell, long long node, int shift, double inverse
) {
    if (shift == 0) return part;
    return (part + (double)(int)(cell - (node << shift))) * inverse;
}

// The cell across the lattice plane a position is on, -1 if it is on none.
__device__ __forceinline__ long long patch_across(
    double local, long long cell, long long cells, int periodic, double low, double spacing
) {
    const double near = floor(local + 0.5);
    const double far = fabs(low) / spacing;
    if (!(fabs(local - near) <= 8.0 * 2.220446049250313e-16 * ((double)cells + far)))
        return -1;
    long long other = (long long)near;
    if (cell >= other) other -= 1;
    if (other < 0) return periodic ? cells - 1 : -1;
    if (other > cells - 1) return periodic ? 0 : -1;
    return other;
}

// That plane as an end of the cell across it.
__device__ __forceinline__ double patch_plane(double local, long long cell, long long across) {
    return floor(local + 0.5) <= (double)cell ? (double)across + 1.0 : (double)across;
}

#endif
