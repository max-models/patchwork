/* The C version (CPU) of the locate_points kernel: see locate_points_pyccel.py.
 *
 * The same lookups as the Pyccel version, with the arrays read through plain
 * pointers, and the level index of a span that is a power of two by a shift (the
 * fine index is not negative, so the shift is the integer division). Taken for C-contiguous arrays; cunumpy
 * runs the Pyccel version for strided ones.
 */
#include <math.h>
#include <stdint.h>

/* no fused multiply-adds: the wrapped coordinates of the Pyccel version, bit for bit */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

/* Python's float floor division a // b (CPython's float_divmod), as the Pyccel version:
 * not floor(a / b), which can round the other way. */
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

void locate_points(double *points, const int64_t *points_shape, double *lower,
                   const int64_t *lower_shape, double *upper, const int64_t *upper_shape,
                   int64_t *periodic, const int64_t *periodic_shape,
                   double *finest_spacing, const int64_t *finest_spacing_shape,
                   int64_t *finest_cells, const int64_t *finest_cells_shape,
                   int64_t *span, const int64_t *span_shape, int64_t *table_corner,
                   const int64_t *table_corner_shape, int64_t *table_shape,
                   const int64_t *table_shape_shape, int64_t *table_offset,
                   const int64_t *table_offset_shape, int32_t *tables,
                   const int64_t *tables_shape, int64_t *found,
                   const int64_t *found_shape, int64_t *cell, const int64_t *cell_shape,
                   double *wrapped, const int64_t *wrapped_shape) {
    (void)lower_shape; (void)upper_shape; (void)periodic_shape;
    (void)finest_spacing_shape; (void)finest_cells_shape; (void)span_shape;
    (void)table_corner_shape; (void)table_shape_shape; (void)tables_shape;
    (void)found_shape; (void)cell_shape; (void)wrapped_shape;
    const int64_t count = points_shape[1];
    const int num_levels = (int)(table_offset_shape[0] - 1);
    const double low_x = lower[0], low_y = lower[1], low_z = lower[2];
    const double high_x = upper[0], high_y = upper[1], high_z = upper[2];
    const double length_x = high_x - low_x, length_y = high_y - low_y,
                 length_z = high_z - low_z;
    const int periodic_x = periodic[0] == 1, periodic_y = periodic[1] == 1,
              periodic_z = periodic[2] == 1;
    const double spacing_x = finest_spacing[0], spacing_y = finest_spacing[1],
                 spacing_z = finest_spacing[2];
    const int64_t last_x = finest_cells[0] - 1, last_y = finest_cells[1] - 1,
                  last_z = finest_cells[2] - 1;
    const double *restrict px = points, *restrict py = points + count,
                           *restrict pz = points + 2 * count;
    double *restrict wx = wrapped, *restrict wy = wrapped + count,
                     *restrict wz = wrapped + 2 * count;
    int64_t *restrict cx = cell, *restrict cy = cell + count, *restrict cz = cell + 2 * count;
    /* a span that is a power of two (a refinement ratio of 2 or 4) divides by a shift */
    int shift[64];
    for (int level = 0; level < num_levels && level < 64; ++level) {
        const int64_t value = span[level];
        shift[level] = -1;
        if (value > 0 && (value & (value - 1)) == 0) {
            int bits = 0;
            while ((INT64_C(1) << bits) < value) ++bits;
            shift[level] = bits;
        }
    }
#pragma omp parallel for schedule(static)
    for (int64_t point = 0; point < count; ++point) {
        double x = px[point], y = py[point], z = pz[point];
        if (periodic_x) x = wrap(x, low_x, high_x, length_x);
        if (periodic_y) y = wrap(y, low_y, high_y, length_y);
        if (periodic_z) z = wrap(z, low_z, high_z, length_z);
        wx[point] = x;
        wy[point] = y;
        wz[point] = z;
        int64_t owner_found = -1, index_x = 0, index_y = 0, index_z = 0;
        /* also false for NaN */
        if (x >= low_x && x <= high_x && y >= low_y && y <= high_y && z >= low_z &&
            z <= high_z) {
            int64_t fine_x = (int64_t)((x - low_x) / spacing_x);
            int64_t fine_y = (int64_t)((y - low_y) / spacing_y);
            int64_t fine_z = (int64_t)((z - low_z) / spacing_z);
            if (fine_x > last_x) fine_x = last_x;
            if (fine_y > last_y) fine_y = last_y;
            if (fine_z > last_z) fine_z = last_z;
            for (int level = num_levels - 1; level >= 0; --level) {
                int64_t ix, iy, iz;
                if (level < 64 && shift[level] >= 0) {
                    ix = fine_x >> shift[level];
                    iy = fine_y >> shift[level];
                    iz = fine_z >> shift[level];
                } else {
                    ix = fine_x / span[level];
                    iy = fine_y / span[level];
                    iz = fine_z / span[level];
                }
                const int64_t *corner = table_corner + 3 * level;
                const int64_t *shape = table_shape + 3 * level;
                const int64_t ox = ix - corner[0], oy = iy - corner[1], oz = iz - corner[2];
                if (ox < 0 || ox >= shape[0] || oy < 0 || oy >= shape[1] || oz < 0 ||
                    oz >= shape[2])
                    continue;
                const int64_t owner =
                    tables[table_offset[level] + (ox * shape[1] + oy) * shape[2] + oz];
                if (owner >= 0) {
                    owner_found = owner;
                    index_x = ix;
                    index_y = iy;
                    index_z = iz;
                    break;
                }
            }
        }
        found[point] = owner_found;
        cx[point] = index_x;
        cy[point] = index_y;
        cz[point] = index_z;
    }
}
