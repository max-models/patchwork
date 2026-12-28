// The C++ version (CPU) of the multigrid_vcycle kernel.
//
// One V-cycle over CSR levels stored back to back: coloured Gauss-Seidel sweeps, the
// residual restricted, a dense inverse on the coarsest level, the correction prolonged and
// the sweeps in reverse. A template over the types of the columns, of the matrices' values
// and of the work vectors, which is also that of the sums over a row.

#include "patchwork/kernels/csr_rows.hpp"

template <typename Index, typename Value, typename Real>
void multigrid_vcycle(
    int64_t levels,
    int64_t* offsets, const int64_t* /*offsets_shape*/,
    int64_t* a_ptr, const int64_t* /*a_ptr_shape*/,
    int64_t* a_start, const int64_t* /*a_start_shape*/,
    Index* a_idx, const int64_t* /*a_idx_shape*/,
    Value* a_val, const int64_t* /*a_val_shape*/,
    int64_t* p_ptr, const int64_t* /*p_ptr_shape*/,
    int64_t* p_start, const int64_t* /*p_start_shape*/,
    Index* p_idx, const int64_t* /*p_idx_shape*/,
    Value* p_val, const int64_t* /*p_val_shape*/,
    int64_t* r_ptr, const int64_t* /*r_ptr_shape*/,
    int64_t* r_start, const int64_t* /*r_start_shape*/,
    Index* r_idx, const int64_t* /*r_idx_shape*/,
    Value* r_val, const int64_t* /*r_val_shape*/,
    double* coarse, const int64_t* coarse_shape,
    int64_t* color_start, const int64_t* /*color_start_shape*/,
    int64_t* color_level, const int64_t* /*color_level_shape*/,
    int64_t sweeps, int64_t num_threads, double scale,
    Index* order, const int64_t* /*order_shape*/,
    double* b, const int64_t* /*b_shape*/,
    double* x, const int64_t* /*x_shape*/,
    Real* bs, const int64_t* /*bs_shape*/,
    Real* xs, const int64_t* /*xs_shape*/,
    Real* rs, const int64_t* /*rs_shape*/) {
    using namespace patchwork_csr;
    const i64 fine = offsets[1] - offsets[0];
    const auto smooth = [&](i64 level, bool reverse) {
        const Matrix<Index, Value> a{a_ptr + a_start[level], a_idx, a_val};
        const i64 first = color_level[level], colors = color_level[level + 1] - first - 1;
        for (i64 sweep = 0; sweep < sweeps; ++sweep)
            for (i64 k = 0; k < colors; ++k) {
                const i64 color = first + (reverse ? colors - 1 - k : k);
                relax(a, color_start[color], color_start[color + 1], num_threads,
                      bs + offsets[level], xs + offsets[level]);
            }
    };
    each_row(0, fine, num_threads, [&](i64 i) { bs[i] = Real(b[order[i]] * scale); });
    for (i64 level = 0; level < levels - 1; ++level) {
        const i64 size = offsets[level + 1] - offsets[level];
        const i64 below = offsets[level + 1], coarse_rows = offsets[level + 2] - below;
        Real* solution = xs + offsets[level];
        Real* residual = rs + offsets[level];
        each_row(0, size, num_threads, [&](i64 i) { solution[i] = 0; });
        smooth(level, false);
        const Matrix<Index, Value> a{a_ptr + a_start[level], a_idx, a_val};
        each_row(0, size, num_threads, [&](i64 i) {
            residual[i] = bs[offsets[level] + i] - a.row_times(i, solution);
        });
        const Matrix<Index, Value> restriction{r_ptr + r_start[level], r_idx, r_val};
        each_row(0, coarse_rows, num_threads,
                 [&](i64 i) { bs[below + i] = restriction.row_times(i, residual); });
    }
    const i64 last = offsets[levels - 1], size = offsets[levels] - last;
    each_row(0, size, num_threads, [&](i64 i) {
        const double* row = coarse + i * coarse_shape[1];
        double total = 0.0;
        for (i64 j = 0; j < size; ++j) total += row[j] * bs[last + j];
        xs[last + i] = Real(total);
    });
    for (i64 level = levels - 2; level >= 0; --level) {
        const Matrix<Index, Value> prolongation{p_ptr + p_start[level], p_idx, p_val};
        each_row(0, offsets[level + 1] - offsets[level], num_threads, [&](i64 i) {
            xs[offsets[level] + i] += prolongation.row_times(i, xs + offsets[level + 1]);
        });
        smooth(level, true);
    }
    const double unscale = 1.0 / scale;
    each_row(0, fine, num_threads, [&](i64 i) { x[order[i]] = xs[i] * unscale; });
}
