/* The C++ version (CPU) of the scatter_patches_1d kernel.
 *
 * The same cells, weights, owner check and operations as the Pyccel version (see
 * scatter_patches_1d_pyccel.py). On one thread the markers are deposited straight
 * into the field; on several, each contiguous share of them goes into its own
 * zeroed copy and the copies are added to the field in their order.
 */
#include <cstdint>
#include <cstdlib>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "patchwork/kernels/patch_markers.hpp"

namespace {

using namespace patchwork_patches;

/* Fewest markers worth the per-thread buffers. */
constexpr i64 MIN_PARALLEL = 20000;

/* One marker after the other, with the functions that other packages use. */
template <bool BOUNDED, typename Real>
void deposit_cells(i64 first, i64 last, const Real* __restrict__ positions, const Real* __restrict__ values,
                   const MeshView<1>& mesh,
                   double* __restrict__ field, i64* __restrict__ status) {
    for (i64 p = first; p < last; ++p) {
        PatchPoint<1> point;
        const i64 patch = locate<BOUNDED>(mesh, {(double)positions[p]}, point);
        if (patch >= 0)
            scatter(point, (double)values[p], field);
        else if (patch == OTHER_RANK)
            status[0] = 1;
    }
}

template <typename Real>
void deposit(i64 first, i64 last, const Real* __restrict__ positions,
             const Real* __restrict__ values, const double* __restrict__ origin,
             const double* __restrict__ spacing, const i64* __restrict__ cells,
             const i64* __restrict__ periodic, i64 map_shift,
             const int32_t* __restrict__ patch_map,
             const i64* __restrict__ patch_base,
             const i64* __restrict__ patch_strides,
             const int32_t* __restrict__ patch_shift,
             const double* __restrict__ patch_inv_span,
             double* __restrict__ field, i64* __restrict__ status) {
    const MeshView<1> mesh(origin, spacing, cells, periodic, map_shift, patch_map, patch_base,
                           patch_strides, patch_shift, patch_inv_span);
    if (periodic[0] == 0)
        deposit_cells<true>(first, last, positions, values, mesh, field, status);
    else
        deposit_cells<false>(first, last, positions, values, mesh, field, status);
}

}  // namespace

template <typename Real>
void scatter_patches_1d(
    Real* positions, const int64_t* positions_shape,
    Real* values, const int64_t* values_shape,
    double* origin, const int64_t* origin_shape,
    double* spacing, const int64_t* spacing_shape,
    int64_t* cells, const int64_t* cells_shape,
    int64_t* periodic, const int64_t* periodic_shape,
    int64_t map_shift,
    int32_t* patch_map, const int64_t* patch_map_shape,
    int64_t* patch_base, const int64_t* patch_base_shape,
    int64_t* patch_strides, const int64_t* patch_strides_shape,
    int32_t* patch_shift, const int64_t* patch_shift_shape,
    double* patch_inv_span, const int64_t* patch_inv_span_shape,
    double* field, const int64_t* field_shape,
    int64_t* status, const int64_t* status_shape) {
    (void)positions_shape; (void)origin_shape; (void)spacing_shape; (void)cells_shape;
    (void)periodic_shape; (void)patch_map_shape; (void)patch_base_shape;
    (void)patch_strides_shape; (void)patch_shift_shape;
    (void)patch_inv_span_shape; (void)field_shape; (void)status_shape;
    const i64 n = values_shape[0], nodes = field_shape[0];
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    double* grids = nullptr;
    i64* bad = nullptr;
    if (threads > 1 && n >= MIN_PARALLEL && n >= nodes) {
        grids = (double*)calloc((size_t)threads * (size_t)nodes, sizeof(double));
        bad = (i64*)calloc((size_t)threads, sizeof(i64));
    }
    if (grids == nullptr || bad == nullptr) {
        free(grids);
        free(bad);
        deposit<Real>(0, n, positions, values, origin, spacing, cells, periodic,
                      map_shift, patch_map, patch_base, patch_strides,
                      patch_shift, patch_inv_span, field, status);
        return;
    }
    const i64 share = (n + threads - 1) / threads;
#ifdef _OPENMP
    #pragma omp parallel num_threads(threads)
#endif
    {
        /* a loop over the parts: the team may be smaller than asked for */
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int t = 0; t < threads; ++t) {
            const i64 first = t * share < n ? t * share : n;
            const i64 last = first + share < n ? first + share : n;
            deposit<Real>(first, last, positions, values, origin, spacing,
                          cells, periodic, map_shift, patch_map, patch_base,
                          patch_strides, patch_shift, patch_inv_span,
                          grids + (size_t)t * (size_t)nodes, &bad[t]);
        }
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (i64 node = 0; node < nodes; ++node) {
            double total = 0.0;
            for (int k = 0; k < threads; ++k)
                total += grids[(size_t)k * (size_t)nodes + (size_t)node];
            field[node] += total;
        }
    }
    for (int t = 0; t < threads; ++t)
        if (bad[t]) status[0] = 1;
    free(grids);
    free(bad);
}
