/* The C version (CPU) of the cell_keys kernel: see cell_keys_pyccel.py. */
#include <math.h>
#include <stdint.h>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

static inline double floor_divide(double a, double b) {
    double mod = fmod(a, b);
    double div = (a - mod) / b;
    if (mod != 0.0 && ((b < 0.0) != (mod < 0.0))) div -= 1.0;
    if (div == 0.0) return copysign(0.0, a / b);
    double whole = floor(div);
    if (div - whole > 0.5) whole += 1.0;
    return whole;
}

static inline double wrap(double x, double low, double high, double length) {
    if (x >= low && x < high) return x;
    const double shifted = x - low;
    return low + (shifted - length * floor_divide(shifted, length));
}

void cell_keys(double *points, const int64_t *points_shape,
               double *lower, const int64_t *lower_shape,
               double *upper, const int64_t *upper_shape,
               int64_t *periodic, const int64_t *periodic_shape,
               double *finest_spacing, const int64_t *finest_spacing_shape,
               int64_t *finest_cells, const int64_t *finest_cells_shape,
               int64_t block_shift,
               int32_t *key_map, const int64_t *key_map_shape,
               int64_t *keys, const int64_t *keys_shape) {
    (void)lower_shape; (void)upper_shape; (void)periodic_shape;
    (void)finest_spacing_shape; (void)finest_cells_shape; (void)key_map_shape;
    (void)keys_shape;
    const int64_t count = points_shape[1];
    const int ndim = (int)points_shape[0];
    const int64_t cells0 = finest_cells[0], cells1 = finest_cells[1],
                  cells2 = finest_cells[2];
    const double low_x = lower[0], low_y = lower[1], low_z = lower[2];
    const double high_x = upper[0], high_y = upper[1], high_z = upper[2];
    const int per_x = periodic[0] == 1, per_y = periodic[1] == 1,
              per_z = periodic[2] == 1;
    const int64_t map_y = (cells1 >> block_shift) > 0 ? (cells1 >> block_shift) : 1;
    const int64_t map_z = (cells2 >> block_shift) > 0 ? (cells2 >> block_shift) : 1;
    const double *restrict px = points, *restrict py = points + count,
                         *restrict pz = points + 2 * count;
#pragma omp parallel for schedule(static)
    for (int64_t point = 0; point < count; ++point) {
        double x = px[point], y = 0.0, z = 0.0;
        if (per_x) x = wrap(x, low_x, high_x, high_x - low_x);
        int inside = (x >= low_x && x <= high_x);
        int64_t fine_x = 0, fine_y = 0, fine_z = 0;
        if (inside) {
            fine_x = (int64_t)((x - low_x) / finest_spacing[0]);
            if (fine_x > cells0 - 1) fine_x = cells0 - 1;
        }
        if (inside && ndim > 1) {
            y = py[point];
            if (per_y) y = wrap(y, low_y, high_y, high_y - low_y);
            inside = (y >= low_y && y <= high_y);
            if (inside) {
                fine_y = (int64_t)((y - low_y) / finest_spacing[1]);
                if (fine_y > cells1 - 1) fine_y = cells1 - 1;
            }
        }
        if (inside && ndim > 2) {
            z = pz[point];
            if (per_z) z = wrap(z, low_z, high_z, high_z - low_z);
            inside = (z >= low_z && z <= high_z);
            if (inside) {
                fine_z = (int64_t)((z - low_z) / finest_spacing[2]);
                if (fine_z > cells2 - 1) fine_z = cells2 - 1;
            }
        }
        int64_t key = -1;
        if (inside) {
            const int64_t owner =
                key_map[((fine_x >> block_shift) * map_y +
                         (fine_y >> block_shift)) * map_z +
                        (fine_z >> block_shift)];
            if (owner >= 0)
                key = ((owner * cells0 + fine_x) * cells1 + fine_y) * cells2 + fine_z;
        }
        keys[point] = key;
    }
}
