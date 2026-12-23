// The charges of point particles on the nodes of a 3D composite mesh (cloud-in-cell).
//
// The CUDA version of the deposit_nodes_3d kernel, with the arguments of
// deposit_nodes_3d_pyccel.py (see its docstring): one thread per point, the eight
// corner charges added with atomics (equal to the host versions to rounding).

#include <cunumpy/array_view.cuh>
#include <cunumpy/atomic.cuh>
#include <cunumpy/index.cuh>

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
    bool line[3];
    found(point) = -1;
    for (int axis = 0; axis < 3; ++axis) {
        double position = ((double)points(axis, point) - origin(axis)) / spacing(axis);
        // NaN (and infinite) positions deposit nothing
        if (!(position > -1.0e300 && position < 1.0e300)) return;
        long long number = cells(axis);
        long long index = (long long)floor(position);
        double wrapped = position;
        if (periodic(axis) == 1) {
            // Python's modulo: not negative
            index = ((index % number) + number) % number;
            wrapped = position - number * floor(position / number);
        } else {
            if (position < 0.0 || position > number) return;
            if (index > number - 1) index = number - 1;
        }
        cell[axis] = index;
        local[axis] = wrapped;
        line[axis] = wrapped == floor(wrapped) && index > 0;
    }
    long long cx = cell[0], cy = cell[1], cz = cell[2];
    long long leaf = leaf_map(cx, cy, cz);
    if (leaf >= 0) found(point) = cell_patch(leaf);
    // the lower neighbours across lattice planes, in the order of point_cells
    if (leaf < 0 && line[0]) leaf = leaf_map(cx - 1, cy, cz);
    if (leaf < 0 && line[1]) leaf = leaf_map(cx, cy - 1, cz);
    if (leaf < 0 && line[2]) leaf = leaf_map(cx, cy, cz - 1);
    if (leaf < 0 && line[0] && line[1]) leaf = leaf_map(cx - 1, cy - 1, cz);
    if (leaf < 0 && line[0] && line[2]) leaf = leaf_map(cx - 1, cy, cz - 1);
    if (leaf < 0 && line[1] && line[2]) leaf = leaf_map(cx, cy - 1, cz - 1);
    if (leaf < 0 && line[0] && line[1] && line[2]) leaf = leaf_map(cx - 1, cy - 1, cz - 1);
    if (leaf < 0) return;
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
