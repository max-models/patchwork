// The CUDA version (GPU) of the scatter_patches_2d kernel; see
// scatter_patches_2d_cpp.cpp for the arguments and the rule. One thread per
// marker, atomic additions into the flat node field; the marker type is a
// template parameter and the arithmetic is double.
#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "patchwork/kernels/patch_cell.cuh"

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
    const long long point = patch_deposit_marker();
    if (point >= values.shape[0]) return;
    const long long num_x = cells(0), num_y = cells(1);
    const long long map_y = num_y >> map_shift;
    const double spacing_x = spacing(0), spacing_y = spacing(1);
    const double origin_x = origin(0), origin_y = origin(1);
    const int periodic_x = periodic(0) == 1, periodic_y = periodic(1) == 1;
    double local_x, part_x, local_y, part_y;
    long long cell_x, cell_y;
    if (!patch_place((double)points(0, point), origin_x, origin(2), spacing_x, spacing(2), num_x, periodic_x, 1.0e300, local_x, cell_x, part_x)) return;
    if (!patch_place((double)points(1, point), origin_y, origin(3), spacing_y, spacing(3), num_y, periodic_y, 1.0e300, local_y, cell_y, part_y)) return;
    long long patch = (long long)patch_map((cell_x >> map_shift) * map_y + (cell_y >> map_shift));
    if (patch == -2) {
        cunumpy_atomic_add(&status(0), 1LL);
        return;
    }
    if (patch < 0) {
        const long long across_x = patch_across(local_x, cell_x, num_x, periodic_x, origin_x, spacing_x);
        const long long across_y = patch_across(local_y, cell_y, num_y, periodic_y, origin_y, spacing_y);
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
            local_x = patch_plane(local_x, cell_x, across_x);
            cell_x = across_x;
            part_x = local_x - (double)cell_x;
        }
        if (cross_y) {
            local_y = patch_plane(local_y, cell_y, across_y);
            cell_y = across_y;
            part_y = local_y - (double)cell_y;
        }
    }
    const int shift = patch_shift(patch);
    const long long node_x = cell_x >> shift;
    const long long node_y = cell_y >> shift;
    const long long sx = patch_strides(patch, 0);
    const long long sy = patch_strides(patch, 1);
    const double inverse = patch_inv_span(patch);
    const double fraction_x = patch_fraction(part_x, cell_x, node_x, shift, inverse);
    const double fraction_y = patch_fraction(part_y, cell_y, node_y, shift, inverse);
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
