// Helpers shared by the C++ versions of the gather_patches kernels.
//
// The same cells, weights and owner check as scatter_patches_*, reading the
// field instead of adding to it. A marker outside the domain, in a gap or with
// a non-finite position gathers zero; the map gives the local patch of every
// cell (-1 gap, -2 another rank, which sets status[0] = 1).

#ifndef PATCHWORK_GATHER_PATCHES_HPP
#define PATCHWORK_GATHER_PATCHES_HPP

#include <cmath>
#include <cstdint>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "patchwork/kernels/patch_markers.hpp"

namespace patchwork_patches {

template <int NDIM, typename Real, bool BOUNDED>
void gather_cells(i64 first, i64 last, const Real* __restrict__ positions, i64 stride,
                  const MeshView<NDIM>& shared, const double* __restrict__ field,
                  double* __restrict__ result, i64* __restrict__ status) {
    const MeshView<NDIM> mesh = shared;
    for (i64 p = first; p < last; ++p) {
        double x[NDIM];
        for (int axis = 0; axis < NDIM; ++axis) x[axis] = (double)positions[axis * stride + p];
        PatchPoint<NDIM> point;
        const i64 patch = locate<BOUNDED>(mesh, x, point, GATHER_REACH);
        if (patch < 0) {
            result[p] = 0.0;
            if (patch == OTHER_RANK) status[0] = 1;
            continue;
        }
        result[p] = gather(point, field);
    }
}

template <int NDIM, typename Real>
void gather_patches_impl(
    i64 n, i64 stride, const Real* positions, const double* origin,
    const double* spacing, const i64* cells, const i64* periodic,
    i64 map_shift, const int32_t* patch_map, const i64* patch_base,
    const i64* patch_strides, const int32_t* patch_shift,
    const double* patch_inv_span, const double* field, double* result,
    i64* status) {
    constexpr i64 MIN_PARALLEL = 20000;
    const MeshView<NDIM> mesh(origin, spacing, cells, periodic, map_shift, patch_map, patch_base,
                              patch_strides, patch_shift, patch_inv_span);
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    bool bounded = true;
    for (int axis = 0; axis < NDIM; ++axis)
        if (periodic[axis] == 1) bounded = false;
    if (threads <= 1 || n < MIN_PARALLEL) {
        i64 bad = 0;
        if (bounded)
            gather_cells<NDIM, Real, true>(0, n, positions, stride, mesh, field, result, &bad);
        else
            gather_cells<NDIM, Real, false>(0, n, positions, stride, mesh, field, result, &bad);
        if (bad) status[0] = 1;
        return;
    }
    const i64 share = (n + threads - 1) / threads;
    /* a loop over the parts: the team may be smaller than asked for */
#ifdef _OPENMP
    #pragma omp parallel for num_threads(threads) schedule(static)
#endif
    for (int t = 0; t < threads; ++t) {
        const i64 first = t * share < n ? t * share : n;
        const i64 last = first + share < n ? first + share : n;
        i64 bad = 0;
        if (bounded)
            gather_cells<NDIM, Real, true>(first, last, positions, stride, mesh, field, result, &bad);
        else
            gather_cells<NDIM, Real, false>(first, last, positions, stride, mesh, field, result, &bad);
        if (bad) {
#ifdef _OPENMP
            #pragma omp critical
#endif
            { status[0] = 1; }
        }
    }
}

}  // namespace patchwork_patches

#endif  // PATCHWORK_GATHER_PATCHES_HPP
