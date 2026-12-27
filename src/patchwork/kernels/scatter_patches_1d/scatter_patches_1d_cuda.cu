// The CUDA version (GPU) of the scatter_patches_1d kernel; see
// scatter_patches_1d_cpp.cpp for the arguments and the rule. One thread per
// marker, atomic additions into the flat node field; the marker type is a
// template parameter and the arithmetic is double.
#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "patchwork/kernels/patch_cell.cuh"

template <typename Real>
__global__ void scatter_patches_1d(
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
    const long long num_x = cells(0);
    const double spacing_x = spacing(0);
    const double origin_x = origin(0);
    const int periodic_x = periodic(0) == 1;
    double local_x, part_x;
    long long cell_x;
    if (!patch_place((double)points(0, point), origin_x, origin(1), spacing_x, spacing(1), num_x, periodic_x, 1.0e300, local_x, cell_x, part_x)) return;
    long long patch = (long long)patch_map(cell_x >> map_shift);
    if (patch == -2) {
        cunumpy_atomic_add(&status(0), 1LL);
        return;
    }
    if (patch < 0) {
        const long long across_x = patch_across(local_x, cell_x, num_x, periodic_x, origin_x, spacing_x);
        if (across_x < 0) return;
        const long long found = (long long)patch_map(across_x >> map_shift);
        if (found < 0) return;
        patch = found;
        local_x = patch_plane(local_x, cell_x, across_x);
        cell_x = across_x;
        part_x = local_x - (double)cell_x;
    }
    const int shift = patch_shift(patch);
    const long long node = cell_x >> shift;
    const long long sx = patch_strides(patch, 0);
    const double fraction_x = patch_fraction(part_x, cell_x, node, shift, patch_inv_span(patch));
    const long long base = patch_base(patch) + node * sx;
    const double value = (double)values(point);
    cunumpy_atomic_add(&field(base), (1.0 - fraction_x) * value);
    cunumpy_atomic_add(&field(base + sx), fraction_x * value);
}
