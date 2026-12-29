// The finest patch over each point, and the point's cell on the level of that patch.
//
// The CUDA version of the locate_points kernel, one thread per point, with the
// arguments of locate_points_pyccel.py (see its docstring): three axes, the tables of
// all levels flattened into one int32 array, the finest level looked up first.

#include <cunumpy/array_view.cuh>
#include <cunumpy/index.cuh>

__device__ __forceinline__ double patchwork_wrap(double x, double low, double high, double length) {
    // as the C++ version: fmod is exact and nothing is multiplied
    double rest = fmod(x - low, length);
    if (rest < 0.0) rest += length;
    double wrapped = low + rest;
    return wrapped > high ? high : wrapped;
}

extern "C" __global__ void locate_points(
    Array2D<double> points,
    Array1D<double> lower,
    Array1D<double> upper,
    Array1D<long long> periodic,
    Array1D<double> finest_spacing,
    Array1D<long long> finest_cells,
    Array2D<long long> span,
    Array2D<long long> table_corner,
    Array2D<long long> table_shape,
    Array1D<long long> table_offset,
    Array1D<int> tables,
    Array1D<long long> found,
    Array2D<long long> cell,
    Array2D<double> wrapped
) {
    long long count = points.shape[1];
    CUNUMPY_THREAD_1D(point, count);
    long long num_levels = table_offset.shape[0] - 1;
    double low[3], high[3], x[3];
    for (int axis = 0; axis < 3; ++axis) {
        low[axis] = lower(axis);
        high[axis] = upper(axis);
        x[axis] = points(axis, point);
        if (periodic(axis) == 1 && !(x[axis] >= low[axis] && x[axis] < high[axis])) {
            x[axis] = patchwork_wrap(x[axis], low[axis], high[axis], high[axis] - low[axis]);
        }
        wrapped(axis, point) = x[axis];
        cell(axis, point) = 0;
    }
    found(point) = -1;
    // also false for NaN
    for (int axis = 0; axis < 3; ++axis) {
        if (!(x[axis] >= low[axis] && x[axis] <= high[axis])) {
            return;
        }
    }
    long long fine[3];
    for (int axis = 0; axis < 3; ++axis) {
        fine[axis] = (long long)((x[axis] - low[axis]) / finest_spacing(axis));
        if (fine[axis] > finest_cells(axis) - 1) {
            fine[axis] = finest_cells(axis) - 1;
        }
    }
    for (long long level = num_levels - 1; level >= 0; --level) {
        long long index[3], offset[3];
        bool inside = true;
        for (int axis = 0; axis < 3; ++axis) {
            // the indices are not negative: a division truncates as a floor
            index[axis] = fine[axis] / span(level, axis);
            offset[axis] = index[axis] - table_corner(level, axis);
            if (offset[axis] < 0 || offset[axis] >= table_shape(level, axis)) {
                inside = false;
            }
        }
        if (!inside) {
            continue;
        }
        int owner = tables(
            table_offset(level)
            + (offset[0] * table_shape(level, 1) + offset[1]) * table_shape(level, 2)
            + offset[2]
        );
        if (owner >= 0) {
            found(point) = owner;
            for (int axis = 0; axis < 3; ++axis) {
                cell(axis, point) = index[axis];
            }
            return;
        }
    }
}
