// The C++ version (CPU) of the gather_blocks kernel.
//
// Interpolates the padded blocks of many patches in one flat buffer at the markers: marker
// i has its own node counts, strides and first node.

#include "patchwork/kernels/grid_markers.hpp"

extern "C" void gather_blocks(
    double* rel, const int64_t* rel_shape,
    int64_t* count, const int64_t* /*count_shape*/,
    int64_t* stride, const int64_t* /*stride_shape*/,
    int64_t* base, const int64_t* /*base_shape*/,
    int64_t degree,
    double* buffer, const int64_t* /*buffer_shape*/,
    double* result, const int64_t* /*result_shape*/) {
    using namespace patchwork_grid;
    with_degree(degree, [&](auto p) {
        constexpr int P = decltype(p)::value;
        const i64 ndim = rel_shape[0], markers = rel_shape[1];
#pragma omp parallel for schedule(dynamic, 4096) if (markers >= MIN_PARALLEL_GATHER)
        for (i64 i = 0; i < markers; ++i) {
            // the unused axes keep one node of weight 1 and no stride
            i64 size[3] = {1, 1, 1}, node[3][4] = {};
            double weight[3][4] = {{1.0}, {1.0}, {1.0}};
            for (i64 a = 0; a < ndim; ++a) size[a] = P + 1;
            for (i64 a = 0; a < ndim; ++a) {
                Spline<P>::fill(rel[a * markers + i], count[a * markers + i], 0, node[a],
                                weight[a]);
                for (i64 k = 0; k <= P; ++k) node[a][k] *= stride[a * markers + i];
            }
            double total = 0.0;
            for (i64 a = 0; a < size[0]; ++a)
                for (i64 b = 0; b < size[1]; ++b) {
                    const i64 row = base[i] + node[0][a] + node[1][b];
                    const double w = weight[0][a] * weight[1][b];
                    for (i64 e = 0; e < size[2]; ++e)
                        total += w * weight[2][e] * buffer[row + node[2][e]];
                }
            result[i] = total;
        }
    });
}
