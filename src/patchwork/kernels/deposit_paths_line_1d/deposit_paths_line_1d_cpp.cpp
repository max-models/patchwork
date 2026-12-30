// The C++ version (CPU) of the deposit_paths_line_1d kernel.
//
// Deposits charges moving along a line of sorted nodes onto its cells: each cell gets the
// charge times the signed share of the cell passed.

#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void deposit_paths_line_1d(
    S* start, const int64_t* /*start_shape*/,
    S* end, const int64_t* /*end_shape*/,
    S* charges, const int64_t* charges_shape,
    double* edges, const int64_t* edges_shape,
    double* points, const int64_t* points_shape,
    int32_t* buckets, const int64_t* buckets_shape,
    double inverse_bucket, int64_t periodic) {
    using namespace patchwork_grid;
    const LineAxis line(points, points_shape, buckets, buckets_shape, inverse_bucket, periodic);
    const i64 components = edges_shape[1];
    const auto chunk = [&](i64 first, i64 last, double* buffer) {
        for (i64 path = first; path < last; ++path) {
            const double q = charges[path], from = start[path], to = end[path];
            if (q == 0.0 || from == to) continue;
            const double scaled_from = (from - line.lower()) * inverse_bucket;
            const double scaled_to = (to - line.lower()) * inverse_bucket;
            if (!(scaled_from > -1.0e300 && scaled_from < 1.0e300 && scaled_to > -1.0e300
                  && scaled_to < 1.0e300))
                continue;
            double turns = line.turns(to) - line.turns(from);
            const double a = line.position(from), b = line.position(to);
            i64 cell = line.cell(a);
            const i64 cell_b = line.cell(b);
            const double fraction_a = line.fraction(a, cell), fraction_b = line.fraction(b, cell_b);
            i64 crossed = cell_b - cell;
            if (turns > 0.0 && crossed < 0) {
                turns -= 1.0;
                crossed += line.cells;
            } else if (turns < 0.0 && crossed > 0) {
                turns += 1.0;
                crossed -= line.cells;
            }
            const auto add = [&](i64 at, double value) { buffer[at * components] += value; };
            if (turns != 0.0)
                for (i64 i = 0; i < line.cells; ++i) add(i, q * turns);
            if (crossed == 0) {
                add(cell, q * (fraction_b - fraction_a));
            } else if (crossed > 0) {
                add(cell, q * (1.0 - fraction_a));
                for (i64 k = 1; k < crossed; ++k) {
                    if (++cell == line.cells) cell = 0;
                    add(cell, q);
                }
                add(cell_b, q * fraction_b);
            } else {
                add(cell, -q * fraction_a);
                for (i64 k = 1; k < -crossed; ++k) {
                    if (--cell < 0) cell = line.cells - 1;
                    add(cell, -q);
                }
                add(cell_b, -q * (1.0 - fraction_b));
            }
        }
    };
    const double entry = 64.0 + 32.0 * (double)components;
    const double work = (double)charges_shape[0] * (2.0 * (double)components + entry);
    scatter_private(charges_shape[0], edges_shape[0], edges, edges_shape[0] * components,
                    chunk, work);
}
