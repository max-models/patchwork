// The C++ version (CPU) of the gather_edges_line_1d kernel.
//
// Evaluates the field of the line integrals on the cells of a line of sorted nodes at the
// markers; a NaN position gives a NaN.

#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void gather_edges_line_1d(
    S* positions, const int64_t* positions_shape,
    double* edges, const int64_t* edges_shape,
    S* result, const int64_t* /*result_shape*/,
    double* points, const int64_t* points_shape,
    int32_t* buckets, const int64_t* buckets_shape,
    double inverse_bucket, int64_t periodic) {
    using namespace patchwork_grid;
    const LineAxis line(points, points_shape, buckets, buckets_shape, inverse_bucket, periodic);
    const i64 markers = positions_shape[1], components = edges_shape[1];
    #pragma omp parallel for schedule(dynamic, 4096) if (markers >= MIN_PARALLEL_GATHER)
    for (i64 marker = 0; marker < markers; ++marker) {
        const double x = line.position(positions[marker]);
        if (std::isnan(x)) {
            result[marker] = (S)x;
            continue;
        }
        const i64 cell = line.cell(x);
        result[marker] = (S)(edges[cell * components] / (points[cell + 1] - points[cell]));
    }
}
