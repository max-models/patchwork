// The C++ version (CPU) of the scatter_line_1d kernel.
//
// Adds the markers' values to the nodes of a line of sorted, unevenly spaced nodes.

#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void scatter_line_1d(
    S* positions, const int64_t* positions_shape,
    S* values, const int64_t* /*values_shape*/,
    double* field, const int64_t* field_shape,
    double* points, const int64_t* points_shape,
    int32_t* buckets, const int64_t* buckets_shape,
    double inverse_bucket, int64_t periodic) {
    using namespace patchwork_grid;
    const LineAxis line(points, points_shape, buckets, buckets_shape, inverse_bucket, periodic);
    const auto chunk = [&](i64 first, i64 last, double* buffer) {
        for (i64 marker = first; marker < last; ++marker) {
            const double value = values[marker];
            if (value == 0.0) continue;
            const double x = line.position(positions[marker]);
            const i64 left = line.cell(x);
            const double fraction = line.fraction(x, left);
            buffer[left] += (1.0 - fraction) * value;
            buffer[line.right_node(left)] += fraction * value;
        }
    };
    const double work = (double)positions_shape[0] * (2.0 + 32.0);
    scatter_private(positions_shape[0], field_shape[0], field, field_shape[0], chunk, work);
}
