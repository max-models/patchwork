// The CUDA version of the cell_keys kernel: one thread per point.

#include <cunumpy/array_view.cuh>
#include <cunumpy/index.cuh>

__device__ __forceinline__ double cell_keys_wrap(double x, double low, double length) {
    double shifted = x - low;
    return low + (shifted - length * floor(shifted / length));
}

extern "C" __global__ void cell_keys(
    Array2D<double> points,
    Array1D<double> lower,
    Array1D<double> upper,
    Array1D<long long> periodic,
    Array1D<double> finest_spacing,
    Array1D<long long> finest_cells,
    long long block_shift,
    Array1D<int> key_map,
    Array1D<long long> keys
) {
    long long count = points.shape[1];
    long long ndim = points.shape[0];
    CUNUMPY_THREAD_1D(point, count);
    long long cells0 = finest_cells(0), cells1 = finest_cells(1), cells2 = finest_cells(2);
    bool inside = true;
    long long fine_x = 0, fine_y = 0, fine_z = 0;
    double x = points(0, point);
    if (periodic(0) == 1 && !(x >= lower(0) && x < upper(0)))
        x = cell_keys_wrap(x, lower(0), upper(0) - lower(0));
    inside = (x >= lower(0) && x <= upper(0));
    if (inside) {
        fine_x = (long long)((x - lower(0)) / finest_spacing(0));
        if (fine_x > cells0 - 1) fine_x = cells0 - 1;
    }
    if (inside && ndim > 1) {
        double y = points(1, point);
        if (periodic(1) == 1 && !(y >= lower(1) && y < upper(1)))
            y = cell_keys_wrap(y, lower(1), upper(1) - lower(1));
        inside = (y >= lower(1) && y <= upper(1));
        if (inside) {
            fine_y = (long long)((y - lower(1)) / finest_spacing(1));
            if (fine_y > cells1 - 1) fine_y = cells1 - 1;
        }
    }
    if (inside && ndim > 2) {
        double z = points(2, point);
        if (periodic(2) == 1 && !(z >= lower(2) && z < upper(2)))
            z = cell_keys_wrap(z, lower(2), upper(2) - lower(2));
        inside = (z >= lower(2) && z <= upper(2));
        if (inside) {
            fine_z = (long long)((z - lower(2)) / finest_spacing(2));
            if (fine_z > cells2 - 1) fine_z = cells2 - 1;
        }
    }
    long long key = -1;
    if (inside) {
        long long map_y = cells1 >> block_shift;
        if (map_y < 1) map_y = 1;
        long long map_z = cells2 >> block_shift;
        if (map_z < 1) map_z = 1;
        long long owner = key_map(
            ((fine_x >> block_shift) * map_y + (fine_y >> block_shift)) * map_z
            + (fine_z >> block_shift)
        );
        if (owner >= 0) {
            key = ((owner * cells0 + fine_x) * cells1 + fine_y) * cells2 + fine_z;
        }
    }
    keys(point) = key;
}
