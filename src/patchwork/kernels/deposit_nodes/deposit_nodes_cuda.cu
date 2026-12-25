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

// The cell across the lattice plane a position is on, -1 if it is on none: within
// 8 eps (cells + |origin| / spacing) of it, from either side; far is the last term.
__device__ inline long long across_plane(
    double local, long long cell, long long cells, bool periodic, double far
) {
    double near = floor(local + 0.5);
    double tolerance = 8.0 * 2.220446049250313e-16 * (cells + far);
    if (!(fabs(local - near) <= tolerance)) return -1;
    long long other = (long long)near;
    if (cell >= other) other -= 1;
    if (other < 0) return periodic ? cells - 1 : -1;
    if (other > cells - 1) return periodic ? 0 : -1;
    return other;
}

// That plane as an end of the cell across it.
__device__ inline double plane_of(double local, long long cell, long long across) {
    return floor(local + 0.5) <= (double)cell ? across + 1.0 : (double)across;
}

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
            if (cell_x < 0) cell_x = 0;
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
            if (cell_y < 0) cell_y = 0;
        }
    } else {
        if (position_y < 0.0 || position_y > num_y) return;
        if (cell_y > num_y - 1) cell_y = num_y - 1;
    }
    long long leaf = leaf_map(cell_x, cell_y);
    if (leaf >= 0) {
        found(point) = cell_patch(leaf);
    } else {
        // in a gap: on its wall, the cell across it, and the wall as its end
        long long across_x = across_plane(local_x, cell_x, num_x, periodic(0) == 1, fabs(origin(0)) / spacing(0));
        long long across_y = across_plane(local_y, cell_y, num_y, periodic(1) == 1, fabs(origin(1)) / spacing(1));
        bool cross_x = false, cross_y = false;
        if (across_x >= 0) {
            leaf = leaf_map(across_x, cell_y);
            cross_x = leaf >= 0;
        }
        if (leaf < 0 && across_y >= 0) {
            leaf = leaf_map(cell_x, across_y);
            cross_y = leaf >= 0;
        }
        if (leaf < 0 && across_x >= 0 && across_y >= 0) {
            leaf = leaf_map(across_x, across_y);
            cross_x = cross_y = true;
        }
        if (leaf < 0) return;
        if (cross_x) local_x = plane_of(local_x, cell_x, across_x);
        if (cross_y) local_y = plane_of(local_y, cell_y, across_y);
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
