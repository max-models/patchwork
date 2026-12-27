// The CUDA version (GPU) of the gather_patches_1d kernel; see
// gather_patches_1d_cpp.cpp for the arguments and the rule. One thread per
// marker, reading the flat node field; the marker type is a template parameter
// and the arithmetic is double.
#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"

namespace {

__device__ __forceinline__ long long gp_across_1d(
    double local, long long cell, long long cells, int periodic, double far
) {
    const double near = floor(local + 0.5);
    if (!(fabs(local - near) <= 8.0 * 2.220446049250313e-16 * ((double)cells + far)))
        return -1;
    long long other = (long long)near;
    if (cell >= other) other -= 1;
    if (other < 0) return periodic ? cells - 1 : -1;
    if (other > cells - 1) return periodic ? 0 : -1;
    return other;
}

__device__ __forceinline__ double gp_plane_1d(double local, long long cell, long long across) {
    return floor(local + 0.5) <= (double)cell ? (double)across + 1.0 : (double)across;
}

}  // namespace

template <typename Real>
__global__ void gather_patches_1d(
    Array2D<Real> points,
    Array1D<double> origin,
    Array1D<double> spacing,
    Array1D<long long> cells,
    Array1D<long long> periodic,
    int map_shift,
    Array1D<int> patch_map,
    Array1D<long long> patch_base,
    Array2D<long long> patch_strides,
    Array1D<int> patch_shift,
    Array1D<double> patch_inv_span,
    Array1D<double> field,
    Array1D<double> result,
    Array1D<long long> status
) {
    const long long point = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (point >= result.shape[0]) return;
    result(point) = 0.0;
    const long long num_x = cells(0);
    const double inverse_x = 1.0 / spacing(0);
    const double origin_x = origin(0);
    const double far_x = fabs(origin_x) / spacing(0);
    const int periodic_x = periodic(0) == 1;
    double local_x = ((double)points(0, point) - origin_x) * inverse_x;
    if (!isfinite(local_x)) return;
    long long cell_x;
    if (periodic_x) {
        if (!(local_x >= 0.0 && local_x < (double)num_x))
            local_x = local_x - (double)num_x * floor(local_x / (double)num_x);
        cell_x = (long long)floor(local_x);
        if (cell_x > num_x - 1) cell_x = num_x - 1;
        if (cell_x < 0) cell_x = 0;
    } else {
        if (local_x < 0.0 || local_x > (double)num_x) return;
        cell_x = (long long)local_x;
        if (cell_x > num_x - 1) cell_x = num_x - 1;
    }
    long long patch = (long long)patch_map(cell_x >> map_shift);
    if (patch < 0) {
        const long long across_x = gp_across_1d(local_x, cell_x, num_x, periodic_x, far_x);
        if (across_x < 0) {
            if (patch == -2) cunumpy_atomic_add(&status(0), 1LL);
            return;
        }
        const long long found = (long long)patch_map(across_x >> map_shift);
        if (found < 0) {
            if (patch == -2) cunumpy_atomic_add(&status(0), 1LL);
            return;
        }
        patch = found;
        local_x = gp_plane_1d(local_x, cell_x, across_x);
        cell_x = across_x;
    }
    const long long shift = (long long)patch_shift(patch);
    const long long node = cell_x >> shift;
    const long long lower = node << shift;
    const long long sx = patch_strides(patch, 0);
    const double fraction_x = (local_x - (double)lower) * patch_inv_span(patch);
    const long long base = patch_base(patch) + node * sx;
    result(point) = (1.0 - fraction_x) * field(base) + fraction_x * field(base + sx);
}
