// The C++ version (CPU) of the scatter_blocks kernel.
//
// Adds the markers' values to the padded blocks of many patches in one flat buffer: marker
// i has its own node counts, strides and first node.

#include "patchwork/kernels/grid_markers.hpp"

extern "C" void scatter_blocks(
    double* rel, const int64_t* rel_shape,
    int64_t* count, const int64_t* /*count_shape*/,
    int64_t* stride, const int64_t* /*stride_shape*/,
    int64_t* base, const int64_t* /*base_shape*/,
    double* values, const int64_t* /*values_shape*/,
    int64_t degree,
    double* buffer, const int64_t* buffer_shape) {
    using namespace patchwork_grid;
    with_degree(degree, [&](auto p) {
        constexpr int P = decltype(p)::value;
        const i64 ndim = rel_shape[0], markers = rel_shape[1];
        const i64 nodes = buffer_shape[0];
        const auto chunk = [&](i64 first, i64 last, double* own) {
            // the unused axes keep one node of weight 1 and no stride
            i64 size[3] = {1, 1, 1}, node[3][4] = {};
            double weight[3][4] = {{1.0}, {1.0}, {1.0}};
            for (i64 a = 0; a < ndim; ++a) size[a] = P + 1;
            for (i64 i = first; i < last; ++i) {
                const double value = values[i];
                if (value == 0.0) continue;
                for (i64 a = 0; a < ndim; ++a) {
                    Spline<P>::fill(rel[a * markers + i], count[a * markers + i], 0, node[a],
                                    weight[a]);
                    for (i64 k = 0; k <= P; ++k) node[a][k] *= stride[a * markers + i];
                }
                for (i64 a = 0; a < size[0]; ++a)
                    for (i64 b = 0; b < size[1]; ++b) {
                        const i64 row = base[i] + node[0][a] + node[1][b];
                        const double w = weight[0][a] * value * weight[1][b];
                        for (i64 e = 0; e < size[2]; ++e)
                            own[row + node[2][e]] += w * weight[2][e];
                    }
            }
        };
        // Each thread writes its own copy of the whole flat buffer where the stencil work of
        // the markers pays for it and the copies fit in MAX_BUFFER_VALUES; else serial.
        i64 stencil = 1;
        for (i64 a = 0; a < ndim; ++a) stencil *= P + 1;
        const double work = (double)markers * (double)(stencil + 32 * ndim);
        if ((i64)max_threads() * nodes > MAX_BUFFER_VALUES) chunk(0, markers, buffer);
        else scatter_private(markers, nodes, buffer, nodes, chunk, work);
    });
}
