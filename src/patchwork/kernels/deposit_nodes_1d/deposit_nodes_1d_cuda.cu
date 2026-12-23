// The charges of point particles on the nodes of a 1D composite mesh (cloud-in-cell).
//
// The CUDA version of the deposit_nodes_1d kernel, with the arguments of
// deposit_nodes_1d_pyccel.py (see its docstring): one thread per point, the two end
// charges added with atomics (equal to the host versions to rounding).

#include <cunumpy/array_view.cuh>
#include <cunumpy/atomic.cuh>
#include <cunumpy/index.cuh>

// A template over the element types of the points and the charges (float or double, deduced
// by cunumpy): float32 markers are read as they are stored, with no float64 copy of them.
// The arithmetic is in double for both.
template <typename Real, typename Charge>
__global__ void deposit_nodes_1d(
    Array2D<Real> points,
    Array1D<Charge> charges,
    Array1D<double> origin,
    Array1D<double> spacing,
    Array1D<long long> cells,
    Array1D<long long> periodic,
    Array1D<long long> leaf_map,
    Array2D<long long> cell_corners,
    Array2D<long long> cell_lower,
    Array1D<long long> cell_span,
    Array1D<long long> cell_patch,
    Array1D<long long> found,
    Array1D<double> charge
) {
    long long num_points = charges.shape[0];
    CUNUMPY_THREAD_1D(point, num_points);
    long long num_x = cells(0);
    found(point) = -1;
    double position_x = ((double)points(0, point) - origin(0)) / spacing(0);
    // NaN (and infinite) positions deposit nothing
    if (!(position_x > -1.0e300 && position_x < 1.0e300)) {
        return;
    }
    long long cell_x = (long long)floor(position_x);
    double local_x = position_x;
    if (periodic(0) == 1) {
        // Python's modulo: not negative
        cell_x = ((cell_x % num_x) + num_x) % num_x;
        local_x = position_x - num_x * floor(position_x / num_x);
    } else {
        if (position_x < 0.0 || position_x > num_x) return;
        if (cell_x > num_x - 1) cell_x = num_x - 1;
    }
    long long leaf = leaf_map(cell_x);
    if (leaf >= 0) {
        found(point) = cell_patch(leaf);
    }
    if (leaf < 0 && local_x == floor(local_x) && cell_x > 0) {
        leaf = leaf_map(cell_x - 1);
    }
    if (leaf < 0) return;
    double fraction_x = (local_x - cell_lower(leaf, 0)) / (double)cell_span(leaf);
    double value = charges(point);
    cunumpy_atomic_add(&charge(cell_corners(leaf, 0)), (1.0 - fraction_x) * value);
    cunumpy_atomic_add(&charge(cell_corners(leaf, 1)), fraction_x * value);
}
