/* The C version (CPU) of the owner_masks kernel: see owner_masks_pyccel.py. */
#include <math.h>
#include <stdbool.h>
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

void owner_masks(double *x, const int64_t *x_shape,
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
                 int64_t rank,
                 bool *owned, const int64_t *owned_shape) {
    (void)y_shape; (void)z_shape; (void)lower_shape; (void)upper_shape;
    (void)periodic_shape; (void)finest_spacing_shape; (void)finest_cells_shape;
    (void)owner_map_shape; (void)owned_shape;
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
    /* A branch-free int32 vector loop for uniform non-periodic 2D/3D lattices. */
    if (ndim == 2 && inv_x != 0.0 && inv_y != 0.0 && periodic[0] != 1 &&
        periodic[1] != 1 && cells0 <= INT32_MAX && cells1 <= INT32_MAX &&
        cells2 <= INT32_MAX && map_y <= INT32_MAX && map_z <= INT32_MAX &&
        block_shift >= 0 && block_shift < 32) {
        const int32_t last_x = (int32_t)(cells0 - 1);
        const int32_t last_y = (int32_t)(cells1 - 1);
        const double last_xd = (double)last_x, last_yd = (double)last_y;
        const int32_t my = (int32_t)map_y, mz = (int32_t)map_z;
        const int shift = (int)block_shift;
        const int32_t wanted = (int32_t)rank;
#pragma omp simd
        for (int64_t q = 0; q < count; ++q) {
            const double vx = px[q], vy = py[q];
            const int32_t inside =
                (vx >= low_x) & (vx <= high_x) & (vy >= low_y) & (vy <= high_y);
            double fx = (vx - low_x) * inv_x;
            double fy = (vy - low_y) * inv_y;
            fx = fx > 0.0 ? fx : 0.0;
            fx = fx < last_xd ? fx : last_xd;
            fy = fy > 0.0 ? fy : 0.0;
            fy = fy < last_yd ? fy : last_yd;
            const int32_t ix = (int32_t)fx, iy = (int32_t)fy;
            const int32_t owner =
                owner_map[((ix >> shift) * my + (iy >> shift)) * mz];
            owned[q] = inside && owner >= 0 && owner == wanted;
        }
        return;
    }
    if (ndim == 3 && inv_x != 0.0 && inv_y != 0.0 && inv_z != 0.0 &&
        periodic[0] != 1 && periodic[1] != 1 && periodic[2] != 1 &&
        cells0 <= INT32_MAX && cells1 <= INT32_MAX && cells2 <= INT32_MAX &&
        map_y <= INT32_MAX && map_z <= INT32_MAX && block_shift >= 0 &&
        block_shift < 32) {
        const int32_t last_x = (int32_t)(cells0 - 1);
        const int32_t last_y = (int32_t)(cells1 - 1);
        const int32_t last_z = (int32_t)(cells2 - 1);
        const double last_xd = (double)last_x, last_yd = (double)last_y,
                     last_zd = (double)last_z;
        const int32_t my = (int32_t)map_y, mz = (int32_t)map_z;
        const int shift = (int)block_shift;
        const int32_t wanted = (int32_t)rank;
#pragma omp simd
        for (int64_t q = 0; q < count; ++q) {
            const double vx = px[q], vy = py[q], vz = pz[q];
            const int32_t inside = (vx >= low_x) & (vx <= high_x) &
                                   (vy >= low_y) & (vy <= high_y) &
                                   (vz >= low_z) & (vz <= high_z);
            double fx = (vx - low_x) * inv_x;
            double fy = (vy - low_y) * inv_y;
            double fz = (vz - low_z) * inv_z;
            fx = fx > 0.0 ? fx : 0.0;
            fx = fx < last_xd ? fx : last_xd;
            fy = fy > 0.0 ? fy : 0.0;
            fy = fy < last_yd ? fy : last_yd;
            fz = fz > 0.0 ? fz : 0.0;
            fz = fz < last_zd ? fz : last_zd;
            const int32_t ix = (int32_t)fx, iy = (int32_t)fy, iz = (int32_t)fz;
            const int32_t owner =
                owner_map[((ix >> shift) * my + (iy >> shift)) * mz +
                          (iz >> shift)];
            owned[q] = inside && owner >= 0 && owner == wanted;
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
        bool mine = false;
        if (inside) {
            const int32_t owner =
                owner_map[((fine_x >> block_shift) * map_y +
                           (fine_y >> block_shift)) * map_z +
                          (fine_z >> block_shift)];
            mine = owner >= 0 && owner == rank;
        }
        owned[point] = mine;
    }
}
