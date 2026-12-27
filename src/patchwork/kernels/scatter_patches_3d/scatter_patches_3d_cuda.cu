// The CUDA version (GPU) of the scatter_patches_3d kernel; see
// scatter_patches_3d_cpp.cpp for the arguments and the rule. One thread per
// marker, atomic additions into the flat node field; the marker type is a
// template parameter and the arithmetic is double.
#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "patchwork/kernels/patch_cell.cuh"

namespace {

__device__ __forceinline__ long long sp_across_3d(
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

__device__ __forceinline__ double sp_plane_3d(double local, long long cell, long long across) {
    return floor(local + 0.5) <= (double)cell ? (double)across + 1.0 : (double)across;
}

}  // namespace

template <typename Real>
__global__ void scatter_patches_3d(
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
    const long long num_x = cells(0), num_y = cells(1), num_z = cells(2);
    const long long map_y = num_y >> map_shift, map_z = num_z >> map_shift;
    const double spacing_x = spacing(0);
    const double spacing_y = spacing(1);
    const double spacing_z = spacing(2);
    const double origin_x = origin(0), origin_y = origin(1), origin_z = origin(2);
    const double far_x = fabs(origin_x) / spacing(0);
    const double far_y = fabs(origin_y) / spacing(1);
    const double far_z = fabs(origin_z) / spacing(2);
    const int periodic_x = periodic(0) == 1;
    const int periodic_y = periodic(1) == 1;
    const int periodic_z = periodic(2) == 1;
    double local_x, local_y, local_z;
    long long cell_x, cell_y, cell_z;
    if (!patch_place((double)points(0, point), origin_x, origin(3), spacing_x, num_x, periodic_x, 1.0e300, local_x, cell_x)) return;
    if (!patch_place((double)points(1, point), origin_y, origin(4), spacing_y, num_y, periodic_y, 1.0e300, local_y, cell_y)) return;
    if (!patch_place((double)points(2, point), origin_z, origin(5), spacing_z, num_z, periodic_z, 1.0e300, local_z, cell_z)) return;
    long long patch = (long long)patch_map(((cell_x >> map_shift) * map_y + (cell_y >> map_shift)) * map_z + (cell_z >> map_shift));
    if (patch < 0) {
        if (patch == -2) {
            cunumpy_atomic_add(&status(0), 1LL);
            return;
        }
        const long long ax = sp_across_3d(local_x, cell_x, num_x, periodic_x, far_x);
        const long long ay = sp_across_3d(local_y, cell_y, num_y, periodic_y, far_y);
        const long long az = sp_across_3d(local_z, cell_z, num_z, periodic_z, far_z);
        const int bits_list[7] = {1, 2, 4, 3, 5, 6, 7};
        for (int bi = 0; bi < 7; ++bi) {
            const int bits = bits_list[bi];
            if ((bits & 1) && ax < 0) continue;
            if ((bits & 2) && ay < 0) continue;
            if ((bits & 4) && az < 0) continue;
            const long long cx = (bits & 1) ? ax : cell_x;
            const long long cy = (bits & 2) ? ay : cell_y;
            const long long cz = (bits & 4) ? az : cell_z;
            const long long q = (long long)patch_map(((cx >> map_shift) * map_y + (cy >> map_shift)) * map_z + (cz >> map_shift));
            if (q >= 0) {
                patch = q;
                if (bits & 1) {
                    local_x = sp_plane_3d(local_x, cell_x, ax);
                    cell_x = ax;
                }
                if (bits & 2) {
                    local_y = sp_plane_3d(local_y, cell_y, ay);
                    cell_y = ay;
                }
                if (bits & 4) {
                    local_z = sp_plane_3d(local_z, cell_z, az);
                    cell_z = az;
                }
                break;
            }
        }
        if (patch < 0) return;
    }
    const long long shift = (long long)patch_shift(patch);
    const long long node_x = cell_x >> shift;
    const long long node_y = cell_y >> shift;
    const long long node_z = cell_z >> shift;
    const long long lower_x = node_x << shift;
    const long long lower_y = node_y << shift;
    const long long lower_z = node_z << shift;
    const long long sx = patch_strides(patch, 0);
    const long long sy = patch_strides(patch, 1);
    const long long sz = patch_strides(patch, 2);
    const double inverse = patch_inv_span(patch);
    const double fx = (local_x - (double)lower_x) * inverse;
    const double fy = (local_y - (double)lower_y) * inverse;
    const double fz = (local_z - (double)lower_z) * inverse;
    const long long base =
        patch_base(patch) + node_x * sx + node_y * sy + node_z * sz;
    const double gx = 1.0 - fx, gy = 1.0 - fy, gz = 1.0 - fz;
    const double value = (double)values(point);
    const double w00 = gx * gy * value;
    const double w10 = fx * gy * value;
    const double w01 = gx * fy * value;
    const double w11 = fx * fy * value;
    cunumpy_atomic_add(&field(base), w00 * gz);
    cunumpy_atomic_add(&field(base + sx), w10 * gz);
    cunumpy_atomic_add(&field(base + sy), w01 * gz);
    cunumpy_atomic_add(&field(base + sx + sy), w11 * gz);
    const long long top = base + sz;
    cunumpy_atomic_add(&field(top), w00 * fz);
    cunumpy_atomic_add(&field(top + sx), w10 * fz);
    cunumpy_atomic_add(&field(top + sy), w01 * fz);
    cunumpy_atomic_add(&field(top + sx + sy), w11 * fz);
}
