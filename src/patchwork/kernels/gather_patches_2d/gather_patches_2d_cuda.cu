// The CUDA version (GPU) of the gather_patches_2d kernel; see
// gather_patches_2d_cpp.cpp for the arguments and the rule. One thread per
// marker, reading the flat node field; the marker type is a template parameter
// and the arithmetic is double.
#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"

namespace {

__device__ __forceinline__ long long gp_across_2d(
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

__device__ __forceinline__ double gp_plane_2d(double local, long long cell, long long across) {
    return floor(local + 0.5) <= (double)cell ? (double)across + 1.0 : (double)across;
}

}  // namespace

template <typename Real>
__global__ void gather_patches_2d(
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
    const long long num_x = cells(0), num_y = cells(1);
    const long long map_y = num_y >> map_shift;
    const double nx = (double)num_x, ny = (double)num_y;
    const double inverse_x = 1.0 / spacing(0), inverse_y = 1.0 / spacing(1);
    const double origin_x = origin(0), origin_y = origin(1);
    const double far_x = fabs(origin_x) / spacing(0), far_y = fabs(origin_y) / spacing(1);
    const int periodic_x = periodic(0) == 1, periodic_y = periodic(1) == 1;
    double local_x = ((double)points(0, point) - origin_x) * inverse_x;
    double local_y = ((double)points(1, point) - origin_y) * inverse_y;
    if (!isfinite(local_x)) return;
    if (!isfinite(local_y)) return;
    long long cell_x, cell_y;
    if (periodic_x) {
        if (!(local_x >= 0.0 && local_x < nx))
            local_x = local_x - nx * floor(local_x / nx);
        cell_x = (long long)floor(local_x);
        if (cell_x > num_x - 1) cell_x = num_x - 1;
        if (cell_x < 0) cell_x = 0;
    } else {
        if (local_x < 0.0 || local_x > nx) return;
        cell_x = (long long)local_x;
        if (cell_x > num_x - 1) cell_x = num_x - 1;
    }
    if (periodic_y) {
        if (!(local_y >= 0.0 && local_y < ny))
            local_y = local_y - ny * floor(local_y / ny);
        cell_y = (long long)floor(local_y);
        if (cell_y > num_y - 1) cell_y = num_y - 1;
        if (cell_y < 0) cell_y = 0;
    } else {
        if (local_y < 0.0 || local_y > ny) return;
        cell_y = (long long)local_y;
        if (cell_y > num_y - 1) cell_y = num_y - 1;
    }
    long long patch = (long long)patch_map((cell_x >> map_shift) * map_y + (cell_y >> map_shift));
    if (patch < 0) {
        if (patch == -2) {
            cunumpy_atomic_add(&status(0), 1LL);
            return;
        }
        const long long ax = gp_across_2d(local_x, cell_x, num_x, periodic_x, far_x);
        const long long ay = gp_across_2d(local_y, cell_y, num_y, periodic_y, far_y);
        int cross_x = 0, cross_y = 0;
        long long found = -1;
        if (ax >= 0) {
            const long long q = (long long)patch_map((ax >> map_shift) * map_y + (cell_y >> map_shift));
            if (q >= 0) {
                found = q;
                cross_x = 1;
            }
        }
        if (found < 0 && ay >= 0) {
            const long long q = (long long)patch_map((cell_x >> map_shift) * map_y + (ay >> map_shift));
            if (q >= 0) {
                found = q;
                cross_y = 1;
            }
        }
        if (found < 0 && ax >= 0 && ay >= 0) {
            const long long q = (long long)patch_map((ax >> map_shift) * map_y + (ay >> map_shift));
            if (q >= 0) {
                found = q;
                cross_x = cross_y = 1;
            }
        }
        if (found < 0) return;
        patch = found;
        if (cross_x) {
            local_x = gp_plane_2d(local_x, cell_x, ax);
            cell_x = ax;
        }
        if (cross_y) {
            local_y = gp_plane_2d(local_y, cell_y, ay);
            cell_y = ay;
        }
    }
    const long long shift = (long long)patch_shift(patch);
    const long long node_x = cell_x >> shift, node_y = cell_y >> shift;
    const long long lower_x = node_x << shift, lower_y = node_y << shift;
    const long long sx = patch_strides(patch, 0), sy = patch_strides(patch, 1);
    const double inverse = patch_inv_span(patch);
    const double fx = (local_x - (double)lower_x) * inverse;
    const double fy = (local_y - (double)lower_y) * inverse;
    const long long base = patch_base(patch) + node_x * sx + node_y * sy;
    const double gx = 1.0 - fx, gy = 1.0 - fy;
    result(point) = (
        gx * gy * field(base)
        + fx * gy * field(base + sx)
        + gx * fy * field(base + sy)
        + fx * fy * field(base + sx + sy)
    );
}
