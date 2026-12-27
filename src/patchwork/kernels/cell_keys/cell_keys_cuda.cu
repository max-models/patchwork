// The CUDA version of the cell_keys kernel: one thread per point.

#include <cunumpy/array_view.cuh>
#include <cunumpy/index.cuh>

__device__ __forceinline__ double cell_keys_wrap(double x, double low, double high, double length) {
    // as the C++ version: fmod is exact and nothing is multiplied
    double rest = fmod(x - low, length);
    if (rest < 0.0) rest += length;
    double wrapped = low + rest;
    return wrapped > high ? high : wrapped;
}

extern "C" __global__ void cell_keys(
    Array1D<double> x,
    Array1D<double> y,
    Array1D<double> z,
    long long ndim,
    Array1D<double> lower,
    Array1D<double> upper,
    Array1D<long long> periodic,
    Array1D<double> finest_spacing,
    Array1D<long long> finest_cells,
    long long block_shift,
    Array1D<int> key_map,
    Array1D<long long> keys
) {
    long long count = x.shape[0];
    CUNUMPY_THREAD_1D(point, count);
    long long cells0 = finest_cells(0), cells1 = finest_cells(1), cells2 = finest_cells(2);
    long long fine_x = 0, fine_y = 0, fine_z = 0;
    double value = x(point);
    double low = lower(0), high = upper(0);
    if (periodic(0) == 1 && !(value >= low && value < high))
        value = cell_keys_wrap(value, low, high, high - low);
    bool inside = (value >= low && value <= high);
    if (inside) {
        fine_x = (long long)((value - low) / finest_spacing(0));
        if (fine_x > cells0 - 1) fine_x = cells0 - 1;
    }
    if (inside && ndim > 1) {
        value = y(point);
        low = lower(1);
        high = upper(1);
        if (periodic(1) == 1 && !(value >= low && value < high))
            value = cell_keys_wrap(value, low, high, high - low);
        inside = (value >= low && value <= high);
        if (inside) {
            fine_y = (long long)((value - low) / finest_spacing(1));
            if (fine_y > cells1 - 1) fine_y = cells1 - 1;
        }
    }
    if (inside && ndim > 2) {
        value = z(point);
        low = lower(2);
        high = upper(2);
        if (periodic(2) == 1 && !(value >= low && value < high))
            value = cell_keys_wrap(value, low, high, high - low);
        inside = (value >= low && value <= high);
        if (inside) {
            fine_z = (long long)((value - low) / finest_spacing(2));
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
