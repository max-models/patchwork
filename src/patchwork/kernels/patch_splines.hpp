// Helpers shared by the C++ versions of the spline patches kernels.
//
// The transpose pair scatter_patches_spline_* and gather_patches_spline_*: a marker is
// located on the finest lattice patch map (no crossing of gap walls, like locate_points),
// then its B-spline stencil of degree 2 or 3 is folded at the edges of its patch's block.

#ifndef PATCHWORK_KERNELS_PATCH_SPLINES_HPP
#define PATCHWORK_KERNELS_PATCH_SPLINES_HPP

#include <cmath>
#include <cstdint>

#include "patchwork/kernels/grid_markers.hpp"
#include "patchwork/kernels/patch_markers.hpp"

namespace patchwork_patches {

inline void spline_mark_bad(i64* status) {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(status, (i64)1, __ATOMIC_RELAXED);
#else
    *status = 1;
#endif
}

// The local patch of the marker and its position in finest cells, without crossing a gap
// wall. Other rank: OTHER_RANK (the status flag is set by the caller); outside the domain
// or in a gap: NO_PATCH.
template <int NDIM, bool BOUNDED>
inline i64 locate_spline(const MeshView<NDIM>& mesh, const double (&x)[NDIM],
                         double (&local)[NDIM], double reach) {
    i64 cell[NDIM];
    for (int axis = 0; axis < NDIM; ++axis)
        if (!place(x[axis], mesh.low[axis], mesh.high[axis], mesh.spacing[axis],
                   mesh.cells[axis], BOUNDED ? 0 : mesh.periodic[axis], reach, local[axis],
                   cell[axis]))
            return NO_PATCH;
    return mesh.at(cell);
}

// The degree + 1 node indices and weights of the marker on each axis of its patch's block.
// `first` is the level-L node index of the block's first node, `count` its number of nodes;
// a stencil reaching past the block folds onto its edge nodes.
template <int NDIM, int DEGREE>
inline void spline_stencil(const MeshView<NDIM>& mesh, i64 patch, const double (&local)[NDIM],
                           const i64* patch_first, const i64* patch_count,
                           i64 (&node)[NDIM][DEGREE + 1],
                           double (&weight)[NDIM][DEGREE + 1], i64 (&stride_out)[NDIM]) {
    const i64 shift = (i64)mesh.patch_shift[patch];
    const double inverse = inverse_power_of_two(shift);
    for (int axis = 0; axis < NDIM; ++axis) {
        const double rel = local[axis] * inverse - (double)patch_first[patch * NDIM + axis];
        const i64 count = patch_count[patch * NDIM + axis];
        patchwork_grid::Spline<DEGREE>::fill(rel, count, 0, node[axis], weight[axis]);
        stride_out[axis] = mesh.patch_strides[patch * NDIM + axis];
    }
}

template <typename Real, int NDIM, int DEGREE, bool BOUNDED>
void scatter_spline_cells(i64 first, i64 last, const Real* __restrict__ positions, i64 stride,
                          const Real* __restrict__ values, const MeshView<NDIM>& mesh,
                          const i64* __restrict__ patch_base,
                          const i64* __restrict__ patch_first,
                          const i64* __restrict__ patch_count, double* __restrict__ field,
                          i64* __restrict__ status) {
    for (i64 p = first; p < last; ++p) {
        const double value = (double)values[p];
        if (value == 0.0) continue;
        double x[NDIM], local[NDIM];
        for (int axis = 0; axis < NDIM; ++axis)
            x[axis] = (double)positions[axis * stride + p];
        const i64 patch = locate_spline<NDIM, BOUNDED>(mesh, x, local, DEPOSIT_REACH);
        if (patch < 0) {
            if (patch == OTHER_RANK) spline_mark_bad(status);
            continue;
        }
        i64 node[NDIM][DEGREE + 1], strides[NDIM];
        double weight[NDIM][DEGREE + 1];
        spline_stencil<NDIM, DEGREE>(mesh, patch, local, patch_first, patch_count, node,
                                     weight, strides);
        const i64 base = patch_base[patch];
        if constexpr (NDIM == 1) {
            for (int a = 0; a <= DEGREE; ++a)
                field[base + node[0][a] * strides[0]] += value * weight[0][a];
        } else if constexpr (NDIM == 2) {
            for (int a = 0; a <= DEGREE; ++a) {
                const i64 row = base + node[0][a] * strides[0];
                const double w = value * weight[0][a];
                for (int b = 0; b <= DEGREE; ++b)
                    field[row + node[1][b] * strides[1]] += w * weight[1][b];
            }
        } else {
            for (int a = 0; a <= DEGREE; ++a) {
                const i64 plane = base + node[0][a] * strides[0];
                const double w = value * weight[0][a];
                for (int b = 0; b <= DEGREE; ++b) {
                    const i64 row = plane + node[1][b] * strides[1];
                    const double wb = w * weight[1][b];
                    for (int e = 0; e <= DEGREE; ++e)
                        field[row + node[2][e] * strides[2]] += wb * weight[2][e];
                }
            }
        }
    }
}

template <typename Real, int NDIM, int DEGREE, bool BOUNDED>
void gather_spline_cells(i64 first, i64 last, const Real* __restrict__ positions, i64 stride,
                         const MeshView<NDIM>& mesh, const i64* __restrict__ patch_base,
                         const i64* __restrict__ patch_first,
                         const i64* __restrict__ patch_count,
                         const double* __restrict__ field, double* __restrict__ result,
                         i64* __restrict__ status) {
    for (i64 p = first; p < last; ++p) {
        double x[NDIM], local[NDIM];
        for (int axis = 0; axis < NDIM; ++axis)
            x[axis] = (double)positions[axis * stride + p];
        const i64 patch = locate_spline<NDIM, BOUNDED>(mesh, x, local, GATHER_REACH);
        if (patch < 0) {
            result[p] = 0.0;
            if (patch == OTHER_RANK) spline_mark_bad(status);
            continue;
        }
        i64 node[NDIM][DEGREE + 1], strides[NDIM];
        double weight[NDIM][DEGREE + 1];
        spline_stencil<NDIM, DEGREE>(mesh, patch, local, patch_first, patch_count, node,
                                     weight, strides);
        const double* f = field + patch_base[patch];
        double total = 0.0;
        if constexpr (NDIM == 1) {
            for (int a = 0; a <= DEGREE; ++a)
                total += weight[0][a] * f[node[0][a] * strides[0]];
        } else if constexpr (NDIM == 2) {
            for (int a = 0; a <= DEGREE; ++a) {
                const i64 row = node[0][a] * strides[0];
                const double w = weight[0][a];
                for (int b = 0; b <= DEGREE; ++b)
                    total += w * weight[1][b] * f[row + node[1][b] * strides[1]];
            }
        } else {
            for (int a = 0; a <= DEGREE; ++a) {
                const i64 plane = node[0][a] * strides[0];
                const double w = weight[0][a];
                for (int b = 0; b <= DEGREE; ++b) {
                    const i64 row = plane + node[1][b] * strides[1];
                    const double wb = w * weight[1][b];
                    for (int e = 0; e <= DEGREE; ++e)
                        total += wb * weight[2][e] * f[row + node[2][e] * strides[2]];
                }
            }
        }
        result[p] = total;
    }
}

template <typename Real, int NDIM, int DEGREE>
void scatter_patches_spline_impl(
    i64 n, i64 stride, const Real* positions, const Real* values, const double* origin,
    const double* spacing, const i64* cells, const i64* periodic, i64 map_shift,
    const std::int32_t* patch_map, const i64* patch_base, const i64* patch_strides,
    const std::int32_t* patch_shift, const double* patch_inv_span, const i64* patch_first,
    const i64* patch_count, i64 field_nodes, double* field, i64* status) {
    constexpr i64 MIN_PARALLEL_SCATTER = 20000;
    const MeshView<NDIM> mesh(origin, spacing, cells, periodic, map_shift, patch_map,
                              patch_base, patch_strides, patch_shift, patch_inv_span);
    bool bounded = true;
    for (int axis = 0; axis < NDIM; ++axis)
        if (periodic[axis] == 1) bounded = false;
    const auto chunk = [&](i64 first, i64 last, double* own) {
        if (bounded)
            scatter_spline_cells<Real, NDIM, DEGREE, true>(
                first, last, positions, stride, values, mesh, patch_base, patch_first,
                patch_count, own, status);
        else
            scatter_spline_cells<Real, NDIM, DEGREE, false>(
                first, last, positions, stride, values, mesh, patch_base, patch_first,
                patch_count, own, status);
    };
    i64 stencil = 1;
    for (int axis = 0; axis < NDIM; ++axis) stencil *= DEGREE + 1;
    const double work = (double)n * (double)(stencil + 32 * NDIM);
    patchwork_grid::scatter_private(n, MIN_PARALLEL_SCATTER, field, field_nodes, chunk,
                                    work);
}

template <typename Real, int NDIM, int DEGREE>
void gather_patches_spline_impl(
    i64 n, i64 stride, const Real* positions, const double* origin, const double* spacing,
    const i64* cells, const i64* periodic, i64 map_shift, const std::int32_t* patch_map,
    const i64* patch_base, const i64* patch_strides, const std::int32_t* patch_shift,
    const double* patch_inv_span, const i64* patch_first, const i64* patch_count,
    const double* field, double* result, i64* status) {
    const MeshView<NDIM> mesh(origin, spacing, cells, periodic, map_shift, patch_map,
                              patch_base, patch_strides, patch_shift, patch_inv_span);
    bool bounded = true;
    for (int axis = 0; axis < NDIM; ++axis)
        if (periodic[axis] == 1) bounded = false;
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    constexpr i64 MIN_PARALLEL_GATHER = 20000;
    if (threads <= 1 || n < MIN_PARALLEL_GATHER) {
        if (bounded)
            gather_spline_cells<Real, NDIM, DEGREE, true>(
                0, n, positions, stride, mesh, patch_base, patch_first, patch_count, field,
                result, status);
        else
            gather_spline_cells<Real, NDIM, DEGREE, false>(
                0, n, positions, stride, mesh, patch_base, patch_first, patch_count, field,
                result, status);
        return;
    }
    const i64 share = (n + threads - 1) / threads;
    std::vector<i64> bad((std::size_t)threads, 0);
#ifdef _OPENMP
    #pragma omp parallel for num_threads(threads) schedule(static)
#endif
    for (int t = 0; t < threads; ++t) {
        const i64 first = t * share < n ? t * share : n;
        const i64 last = first + share < n ? first + share : n;
        if (bounded)
            gather_spline_cells<Real, NDIM, DEGREE, true>(
                first, last, positions, stride, mesh, patch_base, patch_first, patch_count,
                field, result, &bad[(std::size_t)t]);
        else
            gather_spline_cells<Real, NDIM, DEGREE, false>(
                first, last, positions, stride, mesh, patch_base, patch_first, patch_count,
                field, result, &bad[(std::size_t)t]);
    }
    for (int t = 0; t < threads; ++t)
        if (bad[(std::size_t)t]) {
            spline_mark_bad(status);
            break;
        }
}

}  // namespace patchwork_patches

#endif  // PATCHWORK_KERNELS_PATCH_SPLINES_HPP
