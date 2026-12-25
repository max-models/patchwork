/* The C version (CPU) of the owner_points kernel: see owner_points_pyccel.py. */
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

void owner_points(double *x, const int64_t *x_shape,
               double *y, const int64_t *y_shape,
               double *z, const int64_t *z_shape,
               int64_t ndim,
               double *lower, const int64_t *lower_shape,
               double *upper, const int64_t *upper_shape,
               int64_t *periodic, const int64_t *periodic_shape,
               double *finest_spacing, const int64_t *finest_spacing_shape,
               int64_t *finest_cells, const int64_t *finest_cells_shape,
               int64_t block_shift,
               int32_t *owner_map, const int64_t *owner_map_shape,
               int32_t *owners, const int64_t *owners_shape) {
    (void)y_shape; (void)z_shape; (void)lower_shape; (void)upper_shape;
    (void)periodic_shape; (void)finest_spacing_shape; (void)finest_cells_shape;
    (void)owner_map_shape; (void)owners_shape;
    const int64_t count = x_shape[0];
    const int64_t cells0 = finest_cells[0], cells1 = finest_cells[1],
                  cells2 = finest_cells[2];
    const double inv_x = reciprocal(finest_spacing[0]);
    const double inv_y = reciprocal(finest_spacing[1]);
    const double inv_z = reciprocal(finest_spacing[2]);
    const int64_t map_y = (cells1 >> block_shift) > 0 ? (cells1 >> block_shift) : 1;
    const int64_t map_z = (cells2 >> block_shift) > 0 ? (cells2 >> block_shift) : 1;
    const double low_x = lower[0], high_x = upper[0], low_y = lower[1],
                 high_y = upper[1], low_z = lower[2], high_z = upper[2];
    const double *restrict px = x, *restrict py = y, *restrict pz = z;
    if (ndim == 2 && inv_x != 0.0 && inv_y != 0.0) {
        const int64_t last_x = cells0 - 1, last_y = cells1 - 1;
        const int per_x0 = periodic[0] == 1, per_y0 = periodic[1] == 1;
#pragma omp parallel for schedule(static)
        for (int64_t point = 0; point < count; point += 4) {
            const int64_t stop = point + 4 < count ? point + 4 : count;
            for (int64_t q = point; q < stop; ++q) {
                double x = px[q], y = py[q];
                if (per_x0 && !(x >= low_x && x < high_x))
                    x = wrap(x, low_x, high_x, high_x - low_x);
                if (per_y0 && !(y >= low_y && y < high_y))
                    y = wrap(y, low_y, high_y, high_y - low_y);
                if (!(x >= low_x && x <= high_x && y >= low_y && y <= high_y)) {
                    owners[q] = -1;
                    continue;
                }
                int64_t ix = (int64_t)((x - low_x) * inv_x);
                int64_t iy = (int64_t)((y - low_y) * inv_y);
                if (ix > last_x) ix = last_x;
                if (iy > last_y) iy = last_y;
                owners[q] = owner_map[
                    ((ix >> block_shift) * map_y + (iy >> block_shift)) * map_z
                ];
            }
        }
        return;
    }
    if (ndim == 3 && inv_x != 0.0 && inv_y != 0.0 && inv_z != 0.0) {
        const int64_t last_x = cells0 - 1, last_y = cells1 - 1, last_z = cells2 - 1;
        const int per_x0 = periodic[0] == 1, per_y0 = periodic[1] == 1,
                  per_z0 = periodic[2] == 1;
#pragma omp parallel for schedule(static)
        for (int64_t q = 0; q < count; ++q) {
            double x = px[q], y = py[q], z = pz[q];
            if (per_x0 && !(x >= low_x && x < high_x))
                x = wrap(x, low_x, high_x, high_x - low_x);
            if (per_y0 && !(y >= low_y && y < high_y))
                y = wrap(y, low_y, high_y, high_y - low_y);
            if (per_z0 && !(z >= low_z && z < high_z))
                z = wrap(z, low_z, high_z, high_z - low_z);
            if (!(x >= low_x && x <= high_x && y >= low_y && y <= high_y &&
                  z >= low_z && z <= high_z)) {
                owners[q] = -1;
                continue;
            }
            int64_t ix = (int64_t)((x - low_x) * inv_x);
            int64_t iy = (int64_t)((y - low_y) * inv_y);
            int64_t iz = (int64_t)((z - low_z) * inv_z);
            if (ix > last_x) ix = last_x;
            if (iy > last_y) iy = last_y;
            if (iz > last_z) iz = last_z;
            owners[q] = owner_map[
                ((ix >> block_shift) * map_y + (iy >> block_shift)) * map_z +
                (iz >> block_shift)
            ];
        }
        return;
    }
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
        int32_t owner = -1;
        if (inside)
            owner = owner_map[((fine_x >> block_shift) * map_y +
                               (fine_y >> block_shift)) * map_z +
                              (fine_z >> block_shift)];
        owners[point] = owner;
    }
}
