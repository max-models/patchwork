// The charges of point particles on the nodes of a 1D composite mesh (cloud-in-cell).
//
// The CUDA version of the deposit_nodes_1d kernel, with the arguments of
// deposit_nodes_1d_pyccel.py (see its docstring): one thread per point, the two end
// charges added with atomics (equal to the host versions to rounding).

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
    long long cell_x;
    double local_x = position_x;
    if (periodic(0) == 1) {
        if (!(position_x >= 0.0 && position_x < num_x)) {
            local_x = position_x - num_x * floor(position_x / num_x);
        }
        cell_x = (long long)floor(local_x);
        if (cell_x > num_x - 1) cell_x = num_x - 1;
        if (cell_x < 0) cell_x = 0;
    } else {
        if (position_x < 0.0 || position_x > num_x) return;
        cell_x = (long long)floor(position_x);
        if (cell_x > num_x - 1) cell_x = num_x - 1;
    }
    long long leaf = leaf_map(cell_x);
    if (leaf >= 0) {
        found(point) = cell_patch(leaf);
    } else {
        // in a gap: on its wall, the cell across it, and the wall as its end
        long long across_x = across_plane(
            local_x, cell_x, num_x, periodic(0) == 1, fabs(origin(0)) / spacing(0)
        );
        if (across_x < 0) return;
        leaf = leaf_map(across_x);
        if (leaf < 0) return;
        local_x = plane_of(local_x, cell_x, across_x);
    }
    double fraction_x = (local_x - cell_lower(leaf, 0)) / (double)cell_span(leaf);
    double value = charges(point);
    cunumpy_atomic_add(&charge(cell_corners(leaf, 0)), (1.0 - fraction_x) * value);
    cunumpy_atomic_add(&charge(cell_corners(leaf, 1)), fraction_x * value);
}
