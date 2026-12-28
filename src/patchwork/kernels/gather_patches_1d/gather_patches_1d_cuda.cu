// The CUDA version (GPU) of the gather_patches_1d kernel; see
// gather_patches_1d_cpp.cpp for the arguments and the rule. One thread per
// marker, reading the flat node field; the marker type is a template parameter
// and the arithmetic is double.
#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "patchwork/kernels/patch_cell.cuh"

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
    const double spacing_x = spacing(0);
    const double origin_x = origin(0);
    const int periodic_x = periodic(0) == 1;
    double local_x, part_x;
    long long cell_x;
    if (!patch_place((double)points(0, point), origin_x, origin(1), spacing_x, spacing(1), num_x, periodic_x, 1.7976931348623157e308, local_x, cell_x, part_x)) return;
    long long patch = (long long)patch_map(cell_x >> map_shift);
    if (patch < 0) {
        if (patch == -2) {
            cunumpy_atomic_add(&status(0), 1LL);
            return;
        }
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
    result(point) = (1.0 - fraction_x) * field(base) + fraction_x * field(base + sx);
}
