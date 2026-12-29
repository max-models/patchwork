// The C++ version (CPU) of the locate_points kernel: see locate_points_pyccel.py.
//
// The same lookups as the Pyccel version, with the arrays read through plain
// pointers, and the level index of a span that is a power of two by a shift (the
// fine index is not negative, so the shift is the integer division). Taken for
// C-contiguous arrays; cunumpy runs the Pyccel version for strided ones.
// no fused multiply-adds: the wrapped coordinates of the Pyccel version, bit for bit
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

#include <cstdint>

#include "patchwork/kernels/fine_lattice.hpp"

using patchwork_lattice::wrap;

extern "C" void locate_points(double *points, const int64_t *points_shape, double *lower,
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
    const double *__restrict px = points, *__restrict py = points + count,
                           *__restrict pz = points + 2 * count;
    double *__restrict wx = wrapped, *__restrict wy = wrapped + count,
                     *__restrict wz = wrapped + 2 * count;
    int64_t *__restrict cx = cell, *__restrict cy = cell + count, *__restrict cz = cell + 2 * count;
    // a span that is a power of two (a refinement ratio of 2 or 4) divides by a shift
    int shift[64][3];
    bool shifts[64];
    for (int level = 0; level < num_levels && level < 64; ++level) {
        shifts[level] = true;
        for (int axis = 0; axis < 3; ++axis) {
            const int64_t value = span[3 * level + axis];
            int bits = 0;
            while (bits < 62 && (int64_t(1) << bits) < value) ++bits;
            shift[level][axis] = bits;
            shifts[level] = shifts[level] && (int64_t(1) << bits) == value;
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
        // also false for NaN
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
                if (level < 64 && shifts[level]) {
                    ix = fine_x >> shift[level][0];
                    iy = fine_y >> shift[level][1];
                    iz = fine_z >> shift[level][2];
                } else {
                    ix = fine_x / span[3 * level];
                    iy = fine_y / span[3 * level + 1];
                    iz = fine_z / span[3 * level + 2];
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
