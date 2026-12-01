/* The C version (CPU) of the deposit_nodes kernel: see deposit_nodes_pyccel.py.
 *
 * The same cells, weights and operations as the Pyccel version, without fused
 * multiply-adds (the same charge on one thread). On one thread the points are deposited
 * straight into the charge; on several, each thread deposits a contiguous share into its
 * own zeroed copy and the copies are added to the charge in thread order.
 * Taken for C-contiguous arrays; cunumpy runs the Pyccel version for strided ones.
 */
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

/* MIN_PARALLEL_POINTS of the Pyccel version */
#define MIN_PARALLEL 20000

static void deposit(int64_t first, int64_t last, const double *restrict px,
                    const double *restrict py, const double *restrict charges,
                    const double *origin, const double *spacing, const int64_t *cells,
                    const int64_t *periodic, const int64_t *restrict leaf_map,
                    const int64_t *restrict cell_corners,
                    const int64_t *restrict cell_lower, const int64_t *restrict cell_span,
                    const int64_t *restrict cell_patch, int64_t *restrict found,
                    double *restrict grid) {
    const int64_t num_x = cells[0], num_y = cells[1];
    const double nx = (double)num_x, ny = (double)num_y;
    const double inverse_x = 1.0 / spacing[0], inverse_y = 1.0 / spacing[1];
    const double origin_x = origin[0], origin_y = origin[1];
    const int periodic_x = periodic[0] == 1, periodic_y = periodic[1] == 1;
    for (int64_t p = first; p < last; ++p) {
        found[p] = -1;
        const double position_x = (px[p] - origin_x) * inverse_x;
        const double position_y = (py[p] - origin_y) * inverse_y;
        /* NaN and infinite positions deposit nothing */
        if (!(position_x > -1.0e300 && position_x < 1.0e300)) continue;
        if (!(position_y > -1.0e300 && position_y < 1.0e300)) continue;
        double local_x = position_x, local_y = position_y;
        int64_t cell_x, cell_y;
        if (periodic_x) {
            if (!(position_x >= 0.0 && position_x < nx))
                local_x = position_x - nx * floor(position_x / nx);
            cell_x = (int64_t)floor(local_x);
        } else {
            if (position_x < 0.0 || position_x > nx) continue;
            cell_x = (int64_t)position_x;
        }
        if (cell_x > num_x - 1) cell_x = num_x - 1;
        if (periodic_y) {
            if (!(position_y >= 0.0 && position_y < ny))
                local_y = position_y - ny * floor(position_y / ny);
            cell_y = (int64_t)floor(local_y);
        } else {
            if (position_y < 0.0 || position_y > ny) continue;
            cell_y = (int64_t)position_y;
        }
        if (cell_y > num_y - 1) cell_y = num_y - 1;
        int64_t leaf = leaf_map[cell_x * num_y + cell_y];
        if (leaf >= 0) {
            found[p] = cell_patch[leaf];
        } else {
            const int on_line_x = local_x == floor(local_x) && cell_x > 0;
            const int on_line_y = local_y == floor(local_y) && cell_y > 0;
            if (on_line_x) leaf = leaf_map[(cell_x - 1) * num_y + cell_y];
            if (leaf < 0 && on_line_y) leaf = leaf_map[cell_x * num_y + cell_y - 1];
            if (leaf < 0 && on_line_x && on_line_y)
                leaf = leaf_map[(cell_x - 1) * num_y + cell_y - 1];
            if (leaf < 0) continue;
        }
        const double span = (double)cell_span[leaf];
        const double fraction_x = (local_x - (double)cell_lower[2 * leaf]) / span;
        const double fraction_y = (local_y - (double)cell_lower[2 * leaf + 1]) / span;
        const double value = charges[p];
        const double lower_y = (1.0 - fraction_y) * value;
        const double upper_y = fraction_y * value;
        const int64_t *corners = cell_corners + 4 * leaf;
        grid[corners[0]] += (1.0 - fraction_x) * lower_y;
        grid[corners[1]] += fraction_x * lower_y;
        grid[corners[2]] += (1.0 - fraction_x) * upper_y;
        grid[corners[3]] += fraction_x * upper_y;
    }
}

void deposit_nodes(
    double *points, const int64_t *points_shape, double *charges,
    const int64_t *charges_shape, double *origin, const int64_t *origin_shape,
    double *spacing, const int64_t *spacing_shape, int64_t *cells,
    const int64_t *cells_shape, int64_t *periodic, const int64_t *periodic_shape,
    int64_t *leaf_map, const int64_t *leaf_map_shape, int64_t *cell_corners,
    const int64_t *cell_corners_shape, int64_t *cell_lower,
    const int64_t *cell_lower_shape, int64_t *cell_span, const int64_t *cell_span_shape,
    int64_t *cell_patch, const int64_t *cell_patch_shape, int64_t *found,
    const int64_t *found_shape, double *charge, const int64_t *charge_shape) {
    (void)origin_shape; (void)spacing_shape; (void)cells_shape; (void)periodic_shape;
    (void)leaf_map_shape; (void)cell_corners_shape; (void)cell_lower_shape;
    (void)cell_span_shape; (void)cell_patch_shape; (void)found_shape;
    /* the first charges_shape[0] columns: the points may have room to spare */
    const int64_t n = charges_shape[0], stride = points_shape[1];
    const int64_t nodes = charge_shape[0];
    const double *px = points, *py = points + stride;
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    double *grids = NULL;
    if (threads > 1 && n >= MIN_PARALLEL && n >= nodes)
        grids = calloc((size_t)threads * (size_t)nodes, sizeof(double));
    if (grids == NULL) {
        deposit(0, n, px, py, charges, origin, spacing, cells, periodic, leaf_map,
                cell_corners, cell_lower, cell_span, cell_patch, found, charge);
        return;
    }
    const int64_t share = (n + threads - 1) / threads;
    #pragma omp parallel num_threads(threads)
    {
        int t = 0;
#ifdef _OPENMP
        t = omp_get_thread_num();
#endif
        const int64_t first = t * share < n ? t * share : n;
        const int64_t last = first + share < n ? first + share : n;
        deposit(first, last, px, py, charges, origin, spacing, cells, periodic, leaf_map,
                cell_corners, cell_lower, cell_span, cell_patch, found,
                grids + (size_t)t * nodes);
        #pragma omp barrier
        #pragma omp for schedule(static)
        for (int64_t node = 0; node < nodes; ++node) {
            double total = 0.0;
            for (int k = 0; k < threads; ++k) total += grids[(size_t)k * nodes + node];
            charge[node] += total;
        }
    }
    free(grids);
}
