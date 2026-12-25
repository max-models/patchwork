// The C++ version (CPU) of the block_restrict kernel.
//
// The transpose of block_prolong: the coarse planes gather their fine planes, so every
// thread writes its own part of the coarse box.

#include "patchwork/kernels/block_rows.hpp"

extern "C" void block_restrict(
    int64_t* shape, const int64_t* /*shape_shape*/,
    int64_t* cbox, const int64_t* /*cbox_shape*/,
    int64_t* start, const int64_t* /*start_shape*/,
    int64_t* fine, const int64_t* /*fine_shape*/,
    double* share, const int64_t* /*share_shape*/,
    int64_t* left, const int64_t* left_shape,
    int64_t* right, const int64_t* /*right_shape*/,
    double* weight, const int64_t* /*weight_shape*/,
    double* active, const int64_t* /*active_shape*/,
    double* r, const int64_t* /*r_shape*/,
    int64_t num_threads,
    double* coarse, const int64_t* /*coarse_shape*/) {
    using namespace patchwork_blocks;
    const Block block(shape);
    // start, fine and share list the fine planes of every coarse plane; left, right and weight
    // have one row per axis
    const i64 n = block.n2, across = left_shape[1], plane = cbox[1] * cbox[2];
    const i64* left_z = left + 2 * across;
    const i64* right_z = right + 2 * across;
    const double* weight_z = weight + 2 * across;
    #pragma omp parallel for num_threads(num_threads) if (num_threads > 1) schedule(static)
    for (i64 a = 0; a < cbox[0]; ++a) {
        double* to = coarse + a * plane;
        for (i64 cell = 0; cell < plane; ++cell) to[cell] = 0.0;
        for (i64 p = start[a]; p < start[a + 1]; ++p) {
            for (i64 j = 0; j < block.n1; ++j) {
                const i64 row = block.row(fine[p], j);
                const double w1 = weight[across + j];
                double* lower = to + left[across + j] * cbox[2];
                double* upper = to + right[across + j] * cbox[2];
                for (i64 k = 0; k < n; ++k) {
                    const double value = share[p] * active[row + k] * r[row + k];
                    const double near = value * weight_z[k], far = value * (1.0 - weight_z[k]);
                    lower[left_z[k]] += w1 * near;
                    lower[right_z[k]] += w1 * far;
                    upper[left_z[k]] += (1.0 - w1) * near;
                    upper[right_z[k]] += (1.0 - w1) * far;
                }
            }
        }
    }
}
