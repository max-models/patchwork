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

/* A binary power-of-two spacing divides exactly by multiplying its reciprocal. */
static inline double reciprocal(double spacing) {
    const double inv = 1.0 / spacing;
    const int64_t whole = (int64_t)inv;
    if (whole > 0 && (whole & (whole - 1)) == 0 && (double)whole == inv) return inv;
    return 0.0;
}

static inline int64_t fine_index(double value, double low, double high,
                                 double spacing, double inv, int64_t last,
                                 int periodic, int64_t* out) {
    if (periodic) value = wrap(value, low, high, high - low);
    if (!(value >= low && value <= high)) return -1;
    int64_t index = inv != 0.0 ? (int64_t)((value - low) * inv)
                               : (int64_t)((value - low) / spacing);
    if (index > last) index = last;
    *out = index;
    return index;
}

void cell_keys(double *x, const int64_t *x_shape,
               double *y, const int64_t *y_shape,
               double *z, const int64_t *z_shape,
               int64_t ndim,
               double *lower, const int64_t *lower_shape,
               double *upper, const int64_t *upper_shape,
               int64_t *periodic, const int64_t *periodic_shape,
               double *finest_spacing, const int64_t *finest_spacing_shape,
               int64_t *finest_cells, const int64_t *finest_cells_shape,
               int64_t block_shift,
               int32_t *key_map, const int64_t *key_map_shape,
               int64_t *keys, const int64_t *keys_shape) {
    (void)y_shape; (void)z_shape; (void)lower_shape; (void)upper_shape;
    (void)periodic_shape; (void)finest_spacing_shape; (void)finest_cells_shape;
    (void)key_map_shape; (void)keys_shape;
    const int64_t count = x_shape[0];
    const int64_t cells0 = finest_cells[0], cells1 = finest_cells[1],
                  cells2 = finest_cells[2];
    const double inv_x = reciprocal(finest_spacing[0]);
    const double inv_y = reciprocal(finest_spacing[1]);
    const double inv_z = reciprocal(finest_spacing[2]);
    const int64_t map_y = (cells1 >> block_shift) > 0 ? (cells1 >> block_shift) : 1;
    const int64_t map_z = (cells2 >> block_shift) > 0 ? (cells2 >> block_shift) : 1;
#pragma omp parallel for schedule(static)
    for (int64_t point = 0; point < count; ++point) {
        int64_t fine_x = 0, fine_y = 0, fine_z = 0;
        int inside = fine_index(x[point], lower[0], upper[0], finest_spacing[0],
                                inv_x, cells0 - 1, periodic[0] == 1, &fine_x) >= 0;
        if (inside && ndim > 1)
            inside = fine_index(y[point], lower[1], upper[1], finest_spacing[1],
                                inv_y, cells1 - 1, periodic[1] == 1, &fine_y) >= 0;
        if (inside && ndim > 2)
            inside = fine_index(z[point], lower[2], upper[2], finest_spacing[2],
                                inv_z, cells2 - 1, periodic[2] == 1, &fine_z) >= 0;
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
