// The C++ version (CPU) of the gather_line_1d kernel.
//
// Interpolates the values on a line of sorted, unevenly spaced nodes at the markers.

#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void gather_line_1d(
    S* positions, const int64_t* positions_shape,
    double* field, const int64_t* field_shape,
    S* result, const int64_t* /*result_shape*/,
    double* points, const int64_t* points_shape,
    int32_t* buckets, const int64_t* buckets_shape,
    double inverse_bucket, int64_t periodic) {
    using namespace patchwork_grid;
    const LineAxis line(points, points_shape, buckets, buckets_shape, inverse_bucket, periodic);
    const i64 markers = positions_shape[1], components = field_shape[1];
    #pragma omp parallel for schedule(dynamic, 4096) if (markers >= MIN_PARALLEL_GATHER)
    for (i64 marker = 0; marker < markers; ++marker) {
        const double x = line.position(positions[marker]);
        const i64 left = line.cell(x);
        const double fraction = line.fraction(x, left);
        const double* lower = field + left * components;
        const double* upper = field + line.right_node(left) * components;
        for (i64 c = 0; c < components; ++c)
            result[c * markers + marker] = (S)((1.0 - fraction) * lower[c] + fraction * upper[c]);
    }
}
