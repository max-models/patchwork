// The charges of point particles on the nodes of a 2D composite mesh (cloud-in-cell).
//
// The CUDA version of the deposit_nodes kernel, with the arguments of
// deposit_nodes_pyccel.py (see its docstring): one thread per point (the first
// charges.shape[0] columns of points), the four corner charges added with atomics. The
// sum is in the order the threads reach the nodes, so the result agrees with the host
// versions to rounding, not bit for bit.

#include <cunumpy/array_view.cuh>
#include <cunumpy/atomic.cuh>
#include <cunumpy/index.cuh>

// A template over the element types of the points and the charges (float or double, deduced
// by cunumpy): float32 markers are read as they are stored, with no float64 copy of them.
// The arithmetic is in double for both.
template <typename Real, typename Charge>
__global__ void deposit_nodes(
    Array2D<Real> points,
    Array1D<Charge> charges,
    Array1D<double> origin,
    Array1D<double> spacing,
    Array1D<long long> cells,
    Array1D<long long> periodic,
    Array2D<long long> leaf_map,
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
    long long num_y = cells(1);
    found(point) = -1;
    double position_x = ((double)points(0, point) - origin(0)) / spacing(0);
    double position_y = ((double)points(1, point) - origin(1)) / spacing(1);
    // NaN (and infinite) positions deposit nothing
    if (!(position_x > -1.0e300 && position_x < 1.0e300)) {
        return;
    }
    if (!(position_y > -1.0e300 && position_y < 1.0e300)) {
        return;
    }
    long long cell_x = (long long)floor(position_x);
    long long cell_y = (long long)floor(position_y);
    double local_x = position_x;
    double local_y = position_y;
    if (periodic(0) == 1) {
        if (!(position_x >= 0.0 && position_x < num_x)) {
            local_x = position_x - num_x * floor(position_x / num_x);
            cell_x = (long long)floor(local_x);
            if (cell_x > num_x - 1) cell_x = num_x - 1;
        }
    } else {
        if (position_x < 0.0 || position_x > num_x) return;
        if (cell_x > num_x - 1) cell_x = num_x - 1;
    }
    if (periodic(1) == 1) {
        if (!(position_y >= 0.0 && position_y < num_y)) {
            local_y = position_y - num_y * floor(position_y / num_y);
            cell_y = (long long)floor(local_y);
            if (cell_y > num_y - 1) cell_y = num_y - 1;
        }
    } else {
        if (position_y < 0.0 || position_y > num_y) return;
        if (cell_y > num_y - 1) cell_y = num_y - 1;
    }
    long long leaf = leaf_map(cell_x, cell_y);
    if (leaf >= 0) {
        found(point) = cell_patch(leaf);
    } else {
        bool on_line_x = local_x == floor(local_x) && cell_x > 0;
        bool on_line_y = local_y == floor(local_y) && cell_y > 0;
        if (on_line_x) leaf = leaf_map(cell_x - 1, cell_y);
        if (leaf < 0 && on_line_y) leaf = leaf_map(cell_x, cell_y - 1);
        if (leaf < 0 && on_line_x && on_line_y) leaf = leaf_map(cell_x - 1, cell_y - 1);
        if (leaf < 0) return;
    }
    double span = (double)cell_span(leaf);
    double fraction_x = (local_x - cell_lower(leaf, 0)) / span;
    double fraction_y = (local_y - cell_lower(leaf, 1)) / span;
    double value = charges(point);
    double lower_y = (1.0 - fraction_y) * value;
    double upper_y = fraction_y * value;
    cunumpy_atomic_add(&charge(cell_corners(leaf, 0)), (1.0 - fraction_x) * lower_y);
    cunumpy_atomic_add(&charge(cell_corners(leaf, 1)), fraction_x * lower_y);
    cunumpy_atomic_add(&charge(cell_corners(leaf, 2)), (1.0 - fraction_x) * upper_y);
    cunumpy_atomic_add(&charge(cell_corners(leaf, 3)), fraction_x * upper_y);
}
