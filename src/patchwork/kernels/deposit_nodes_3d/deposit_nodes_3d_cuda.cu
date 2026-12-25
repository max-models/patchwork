// The charges of point particles on the nodes of a 3D composite mesh (cloud-in-cell).
//
// The CUDA version of the deposit_nodes_3d kernel, with the arguments of
// deposit_nodes_3d_pyccel.py (see its docstring): one thread per point, the eight
// corner charges added with atomics (equal to the host versions to rounding).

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
__global__ void deposit_nodes_3d(
    Array2D<Real> points,
    Array1D<Charge> charges,
    Array1D<double> origin,
    Array1D<double> spacing,
    Array1D<long long> cells,
    Array1D<long long> periodic,
    Array3D<long long> leaf_map,
    Array2D<long long> cell_corners,
    Array2D<long long> cell_lower,
    Array1D<long long> cell_span,
    Array1D<long long> cell_patch,
    Array1D<long long> found,
    Array1D<double> charge
) {
    long long num_points = charges.shape[0];
    CUNUMPY_THREAD_1D(point, num_points);
    long long cell[3];
    double local[3];
    found(point) = -1;
    for (int axis = 0; axis < 3; ++axis) {
        double position = ((double)points(axis, point) - origin(axis)) / spacing(axis);
        // NaN (and infinite) positions deposit nothing
        if (!(position > -1.0e300 && position < 1.0e300)) return;
        long long number = cells(axis);
        long long index = 0;
        double wrapped = position;
        if (periodic(axis) == 1) {
            if (!(position >= 0.0 && position < number)) {
                wrapped = position - number * floor(position / number);
            }
            index = (long long)floor(wrapped);
            if (index > number - 1) index = number - 1;
            if (index < 0) index = 0;
        } else {
            if (position < 0.0 || position > number) return;
            index = (long long)floor(position);
            if (index > number - 1) index = number - 1;
        }
        cell[axis] = index;
        local[axis] = wrapped;
    }
    long long leaf = leaf_map(cell[0], cell[1], cell[2]);
    if (leaf >= 0) {
        found(point) = cell_patch(leaf);
    } else {
        // in a gap: on its wall, a cell across it, and the wall as its end
        long long across[3];
        for (int axis = 0; axis < 3; ++axis) {
            across[axis] = across_plane(
                local[axis], cell[axis], cells(axis), periodic(axis) == 1,
                fabs(origin(axis)) / spacing(axis)
            );
        }
        // the axes to cross, as bits: x, y, z, xy, xz, yz, xyz
        const int crossings[7] = {1, 2, 4, 3, 5, 6, 7};
        for (int k = 0; k < 7 && leaf < 0; ++k) {
            long long crossed[3];
            bool possible = true;
            for (int axis = 0; axis < 3; ++axis) {
                crossed[axis] = (crossings[k] >> axis) & 1 ? across[axis] : cell[axis];
                if (crossed[axis] < 0) possible = false;
            }
            if (!possible) continue;
            leaf = leaf_map(crossed[0], crossed[1], crossed[2]);
            if (leaf < 0) continue;
            for (int axis = 0; axis < 3; ++axis) {
                if ((crossings[k] >> axis) & 1) {
                    local[axis] = plane_of(local[axis], cell[axis], across[axis]);
                }
            }
        }
        if (leaf < 0) return;
    }
    double span = (double)cell_span(leaf);
    double fx = (local[0] - cell_lower(leaf, 0)) / span;
    double fy = (local[1] - cell_lower(leaf, 1)) / span;
    double fz = (local[2] - cell_lower(leaf, 2)) / span;
    double gx = 1.0 - fx, gy = 1.0 - fy, gz = 1.0 - fz;
    double value = charges(point);
    cunumpy_atomic_add(&charge(cell_corners(leaf, 0)), gx * gy * gz * value);
    cunumpy_atomic_add(&charge(cell_corners(leaf, 1)), fx * gy * gz * value);
    cunumpy_atomic_add(&charge(cell_corners(leaf, 2)), gx * fy * gz * value);
    cunumpy_atomic_add(&charge(cell_corners(leaf, 3)), fx * fy * gz * value);
    cunumpy_atomic_add(&charge(cell_corners(leaf, 4)), gx * gy * fz * value);
    cunumpy_atomic_add(&charge(cell_corners(leaf, 5)), fx * gy * fz * value);
    cunumpy_atomic_add(&charge(cell_corners(leaf, 6)), gx * fy * fz * value);
    cunumpy_atomic_add(&charge(cell_corners(leaf, 7)), fx * fy * fz * value);
}
