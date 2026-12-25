// The CUDA version (GPU) of the scatter_patches_2d kernel; see
// scatter_patches_2d_cpp.cpp for the arguments and the rule. One thread per
// marker, atomic additions into the flat node field; the marker type is a
// template parameter and the arithmetic is double.
#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"

namespace {

__device__ __forceinline__ long long sp_across_2d(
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

__device__ __forceinline__ double sp_plane_2d(double local, long long cell, long long across) {
    return floor(local + 0.5) <= (double)cell ? (double)across + 1.0 : (double)across;
}

}  // namespace

template <typename Real>
__global__ void scatter_patches_2d(
    Array2D<Real> points,
    Array1D<Real> values,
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
    Array1D<long long> status
) {
    const long long point = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (point >= values.shape[0]) return;
    const long long num_x = cells(0), num_y = cells(1);
    const long long map_y = num_y >> map_shift;
    const double nx = (double)num_x, ny = (double)num_y;
    const double inverse_x = 1.0 / spacing(0), inverse_y = 1.0 / spacing(1);
    const double origin_x = origin(0), origin_y = origin(1);
    const double far_x = fabs(origin_x) / spacing(0);
    const double far_y = fabs(origin_y) / spacing(1);
    const int periodic_x = periodic(0) == 1, periodic_y = periodic(1) == 1;
    const double position_x = ((double)points(0, point) - origin_x) * inverse_x;
    const double position_y = ((double)points(1, point) - origin_y) * inverse_y;
    if (!(position_x > -1.0e300 && position_x < 1.0e300)) return;
    if (!(position_y > -1.0e300 && position_y < 1.0e300)) return;
    double local_x = position_x, local_y = position_y;
    long long cell_x, cell_y;
    if (periodic_x) {
        if (!(position_x >= 0.0 && position_x < nx))
            local_x = position_x - nx * floor(position_x / nx);
        cell_x = (long long)floor(local_x);
        if (cell_x > num_x - 1) cell_x = num_x - 1;
        if (cell_x < 0) cell_x = 0;
    } else {
        if (position_x < 0.0 || position_x > nx) return;
        cell_x = (long long)position_x;
    }
    if (cell_x > num_x - 1) cell_x = num_x - 1;
    if (periodic_y) {
        if (!(position_y >= 0.0 && position_y < ny))
            local_y = position_y - ny * floor(position_y / ny);
        cell_y = (long long)floor(local_y);
        if (cell_y > num_y - 1) cell_y = num_y - 1;
        if (cell_y < 0) cell_y = 0;
    } else {
        if (position_y < 0.0 || position_y > ny) return;
        cell_y = (long long)position_y;
    }
    if (cell_y > num_y - 1) cell_y = num_y - 1;
    long long patch = (long long)patch_map((cell_x >> map_shift) * map_y + (cell_y >> map_shift));
    if (patch == -2) {
        cunumpy_atomic_add(&status(0), 1LL);
        return;
    }
    if (patch < 0) {
        const long long across_x = sp_across_2d(local_x, cell_x, num_x, periodic_x, far_x);
        const long long across_y = sp_across_2d(local_y, cell_y, num_y, periodic_y, far_y);
        int cross_x = 0, cross_y = 0;
        long long found = -1;
        if (across_x >= 0) {
            const long long q = (long long)patch_map((across_x >> map_shift) * map_y + (cell_y >> map_shift));
            if (q >= 0) {
                found = q;
                cross_x = 1;
            }
        }
        if (found < 0 && across_y >= 0) {
            const long long q = (long long)patch_map((cell_x >> map_shift) * map_y + (across_y >> map_shift));
            if (q >= 0) {
                found = q;
                cross_y = 1;
            }
        }
        if (found < 0 && across_x >= 0 && across_y >= 0) {
            const long long q = (long long)patch_map((across_x >> map_shift) * map_y + (across_y >> map_shift));
            if (q >= 0) {
                found = q;
                cross_x = cross_y = 1;
            }
        }
        if (found < 0) return;
        patch = found;
        if (cross_x) {
            local_x = sp_plane_2d(local_x, cell_x, across_x);
            cell_x = across_x;
        }
        if (cross_y) {
            local_y = sp_plane_2d(local_y, cell_y, across_y);
            cell_y = across_y;
        }
    }
    const long long shift = (long long)patch_shift(patch);
    const long long node_x = cell_x >> shift;
    const long long node_y = cell_y >> shift;
    const long long lower_x = node_x << shift;
    const long long lower_y = node_y << shift;
    const long long sx = patch_strides(patch, 0);
    const long long sy = patch_strides(patch, 1);
    const double inverse = patch_inv_span(patch);
    const double fraction_x = (local_x - (double)lower_x) * inverse;
    const double fraction_y = (local_y - (double)lower_y) * inverse;
    const long long base =
        patch_base(patch) + node_x * sx + node_y * sy;
    const double value = (double)values(point);
    const double lower = (1.0 - fraction_y) * value;
    const double upper = fraction_y * value;
    cunumpy_atomic_add(&field(base), (1.0 - fraction_x) * lower);
    cunumpy_atomic_add(&field(base + sx), fraction_x * lower);
    cunumpy_atomic_add(&field(base + sy), (1.0 - fraction_x) * upper);
    cunumpy_atomic_add(&field(base + sx + sy), fraction_x * upper);
}
