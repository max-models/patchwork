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

#include "patchwork/kernels/scatter_patches.hpp"

namespace patchwork_patches {

using i64 = std::int64_t;

template <int NDIM, typename Real, bool BOUNDED>
inline void gather_marker_generic(
    i64 p, const Real* __restrict__ positions, i64 stride,
    const double* __restrict__ high, const double* __restrict__ spacing,
    const double* __restrict__ origin_a, const double* __restrict__ far,
    const i64* __restrict__ cells, const int* __restrict__ periodic_a,
    const i64* __restrict__ map_dim, i64 map_shift,
    const int32_t* __restrict__ patch_map,
    const i64* __restrict__ patch_base,
    const i64* __restrict__ patch_strides,
    const int32_t* __restrict__ patch_shift,
    const double* __restrict__ field, double* __restrict__ result,
    i64* __restrict__ status) {
    const int bits_list[7] = {1, 2, 4, 3, 5, 6, 7};
    result[p] = 0.0;
    double local[3];
    i64 cell[3];
    for (int axis = 0; axis < NDIM; ++axis)
        if (!place((double)positions[axis * stride + p], origin_a[axis], high[axis],
                   spacing[axis], cells[axis], BOUNDED ? 0 : periodic_a[axis], GATHER_REACH,
                   local[axis], cell[axis]))
            return;
    i64 flat = cell[0] >> map_shift;
    for (int axis = 1; axis < NDIM; ++axis)
        flat = flat * map_dim[axis] + (cell[axis] >> map_shift);
    i64 patch = (i64)patch_map[flat];
    if (patch < 0) {
        if (patch == -2) {
            status[0] = 1;
            return;
        }
        i64 across_cells[3];
        for (int axis = 0; axis < NDIM; ++axis)
            across_cells[axis] = across(local[axis], cell[axis], cells[axis],
                                        periodic_a[axis], far[axis]);
        for (int bi = 0; bi < 7; ++bi) {
            const int bits = bits_list[bi];
            bool valid = true;
            i64 crossed[3];
            for (int axis = 0; axis < NDIM; ++axis) {
                if ((bits >> axis) & 1) {
                    if (across_cells[axis] < 0) {
                        valid = false;
                        break;
                    }
                    crossed[axis] = across_cells[axis];
                } else {
                    crossed[axis] = cell[axis];
                }
            }
            if (!valid) continue;
            i64 at = crossed[0] >> map_shift;
            for (int axis = 1; axis < NDIM; ++axis)
                at = at * map_dim[axis] + (crossed[axis] >> map_shift);
            const i64 q = (i64)patch_map[at];
            if (q < 0) continue;
            patch = q;
            for (int axis = 0; axis < NDIM; ++axis) {
                if ((bits >> axis) & 1) {
                    local[axis] = plane_of(local[axis], cell[axis], across_cells[axis]);
                    cell[axis] = across_cells[axis];
                }
            }
            break;
        }
        if (patch < 0) return;
    }
    const i64 shift = (i64)patch_shift[patch];
    const double inv_span = inverse_power_of_two(shift);
    i64 base = patch_base[patch];
    i64 strides[3];
    double fraction[3];
    for (int axis = 0; axis < NDIM; ++axis) {
        const i64 node = cell[axis] >> shift;
        const i64 lower = node << shift;
        strides[axis] = patch_strides[NDIM * patch + axis];
        base += node * strides[axis];
        fraction[axis] = (local[axis] - (double)lower) * inv_span;
    }
    double total = 0.0;
    if constexpr (NDIM == 1) {
        const i64 s0 = strides[0];
        const double f000 = field[base];
        total = f000 + fraction[0] * (field[base + s0] - f000);
    } else if constexpr (NDIM == 2) {
        const i64 s0 = strides[0], s1 = strides[1];
        const double f00 = field[base], f10 = field[base + s0];
        const double f01 = field[base + s1], f11 = field[base + s0 + s1];
        const double l0 = f00 + fraction[0] * (f10 - f00);
        const double l1 = f01 + fraction[0] * (f11 - f01);
        total = l0 + fraction[1] * (l1 - l0);
    } else if constexpr (NDIM == 3) {
        const i64 s0 = strides[0], s1 = strides[1], s2 = strides[2];
        const double f000 = field[base];
        const double f100 = field[base + s0];
        const double f010 = field[base + s1];
        const double f110 = field[base + s0 + s1];
        const double f001 = field[base + s2];
        const double f101 = field[base + s0 + s2];
        const double f011 = field[base + s1 + s2];
        const double f111 = field[base + s0 + s1 + s2];
        const double f0 = fraction[0], f1 = fraction[1], f2 = fraction[2];
        const double l00 = f000 + f0 * (f100 - f000);
        const double l10 = f010 + f0 * (f110 - f010);
        const double l01 = f001 + f0 * (f101 - f001);
        const double l11 = f011 + f0 * (f111 - f011);
        const double l0 = l00 + f1 * (l10 - l00);
        const double l1 = l01 + f1 * (l11 - l01);
        total = l0 + f2 * (l1 - l0);
    } else {
        for (int corner = 0; corner < (1 << NDIM); ++corner) {
            i64 where = base;
            double weight = 1.0;
            for (int axis = 0; axis < NDIM; ++axis) {
                if ((corner >> axis) & 1) {
                    where += strides[axis];
                    weight *= fraction[axis];
                } else {
                    weight *= 1.0 - fraction[axis];
                }
            }
            total += weight * field[where];
        }
    }
    result[p] = total;
}

template <int NDIM, typename Real, bool BOUNDED>
void gather_cells(
    i64 first, i64 last, const Real* __restrict__ positions, i64 stride,
    const double* __restrict__ origin, const double* __restrict__ spacing,
    const i64* __restrict__ cells, const i64* __restrict__ periodic,
    i64 map_shift, const int32_t* __restrict__ patch_map,
    const i64* __restrict__ patch_base,
    const i64* __restrict__ patch_strides,
    const int32_t* __restrict__ patch_shift,
    const double* __restrict__ patch_inv_span,
    const double* __restrict__ field, double* __restrict__ result,
    i64* __restrict__ status) {
    (void)patch_inv_span;
    double high[3], origin_a[3], far[3];
    i64 map_dim[3];
    int periodic_a[3];
    for (int axis = 0; axis < NDIM; ++axis) {
        high[axis] = origin[NDIM + axis];
        origin_a[axis] = origin[axis];
        far[axis] = std::fabs(origin_a[axis]) / spacing[axis];
        periodic_a[axis] = periodic[axis] == 1;
        map_dim[axis] = cells[axis] >> map_shift;
    }
    if constexpr (NDIM == 2 && BOUNDED) {
        const double o0 = origin_a[0], o1 = origin_a[1];
        const i64 cell0 = cells[0], cell1 = cells[1];
        const i64 dim0 = map_dim[0], dim1 = map_dim[1];
        for (i64 p = first; p < last; ++p) {
            double x, y;
            i64 cx, cy;
            if (!(place((double)positions[p], o0, high[0], spacing[0], cells[0], 0, GATHER_REACH, x, cx)
                  && place((double)positions[stride + p], o1, high[1], spacing[1], cells[1], 0, GATHER_REACH, y, cy))) {
                result[p] = 0.0;
                continue;
            }
            const i64 patch = (i64)patch_map[(cx >> map_shift) * dim1 + (cy >> map_shift)];
            if (patch < 0) {
                gather_marker_generic<NDIM, Real, BOUNDED>(
                    p, positions, stride, high, spacing, origin_a, far, cells,
                    periodic_a, map_dim, map_shift, patch_map, patch_base,
                    patch_strides, patch_shift, field, result, status);
                continue;
            }
            const i64 shift = (i64)patch_shift[patch];
            const double inv_span = inverse_power_of_two(shift);
            const i64 nx = cx >> shift, ny = cy >> shift;
            const i64 sx = patch_strides[2 * patch], sy = patch_strides[2 * patch + 1];
            const i64 base = patch_base[patch] + nx * sx + ny * sy;
            const double fx = (x - (double)(nx << shift)) * inv_span;
            const double fy = (y - (double)(ny << shift)) * inv_span;
            const double f00 = field[base], f10 = field[base + sx];
            const double f01 = field[base + sy], f11 = field[base + sx + sy];
            const double l0 = f00 + fx * (f10 - f00);
            const double l1 = f01 + fx * (f11 - f01);
            result[p] = l0 + fy * (l1 - l0);
        }
        return;
    }
    if constexpr (NDIM == 3 && BOUNDED) {
        const double o0 = origin_a[0], o1 = origin_a[1], o2 = origin_a[2];
        const i64 dim1 = map_dim[1], dim2 = map_dim[2];
        for (i64 p = first; p < last; ++p) {
            double x, y, z;
            i64 cx, cy, cz;
            if (!(place((double)positions[p], o0, high[0], spacing[0], cells[0], 0, GATHER_REACH, x, cx)
                  && place((double)positions[stride + p], o1, high[1], spacing[1], cells[1], 0, GATHER_REACH, y, cy)
                  && place((double)positions[2 * stride + p], o2, high[2], spacing[2], cells[2], 0, GATHER_REACH, z, cz))) {
                result[p] = 0.0;
                continue;
            }
            const i64 patch = (i64)patch_map[
                ((cx >> map_shift) * dim1 + (cy >> map_shift)) * dim2 +
                (cz >> map_shift)];
            if (patch < 0) {
                gather_marker_generic<NDIM, Real, BOUNDED>(
                    p, positions, stride, high, spacing, origin_a, far, cells,
                    periodic_a, map_dim, map_shift, patch_map, patch_base,
                    patch_strides, patch_shift, field, result, status);
                continue;
            }
            const i64 shift = (i64)patch_shift[patch];
            const double inv_span = inverse_power_of_two(shift);
            const i64 nx = cx >> shift, ny = cy >> shift, nz = cz >> shift;
            const i64* strides = patch_strides + 3 * patch;
            const i64 sx = strides[0], sy = strides[1], sz = strides[2];
            const i64 base = patch_base[patch] + nx * sx + ny * sy + nz * sz;
            const double fx = (x - (double)(nx << shift)) * inv_span;
            const double fy = (y - (double)(ny << shift)) * inv_span;
            const double fz = (z - (double)(nz << shift)) * inv_span;
            const double f000 = field[base];
            const double f100 = field[base + sx];
            const double f010 = field[base + sy];
            const double f110 = field[base + sx + sy];
            const double f001 = field[base + sz];
            const double f101 = field[base + sx + sz];
            const double f011 = field[base + sy + sz];
            const double f111 = field[base + sx + sy + sz];
            const double l00 = f000 + fx * (f100 - f000);
            const double l10 = f010 + fx * (f110 - f010);
            const double l01 = f001 + fx * (f101 - f001);
            const double l11 = f011 + fx * (f111 - f011);
            const double l0 = l00 + fy * (l10 - l00);
            const double l1 = l01 + fy * (l11 - l01);
            result[p] = l0 + fz * (l1 - l0);
        }
        return;
    }
    for (i64 p = first; p < last; ++p) {
        gather_marker_generic<NDIM, Real, BOUNDED>(
            p, positions, stride, high, spacing, origin_a, far, cells,
            periodic_a, map_dim, map_shift, patch_map, patch_base,
            patch_strides, patch_shift, field, result, status);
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
            gather_cells<NDIM, Real, true>(0, n, positions, stride, origin, spacing,
                                           cells, periodic, map_shift, patch_map,
                                           patch_base, patch_strides, patch_shift,
                                           patch_inv_span, field, result, &bad);
        else
            gather_cells<NDIM, Real, false>(0, n, positions, stride, origin, spacing,
                                            cells, periodic, map_shift, patch_map,
                                            patch_base, patch_strides, patch_shift,
                                            patch_inv_span, field, result, &bad);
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
            gather_cells<NDIM, Real, true>(first, last, positions, stride, origin,
                                           spacing, cells, periodic, map_shift,
                                           patch_map, patch_base, patch_strides,
                                           patch_shift, patch_inv_span, field,
                                           result, &bad);
        else
            gather_cells<NDIM, Real, false>(first, last, positions, stride, origin,
                                            spacing, cells, periodic, map_shift,
                                            patch_map, patch_base, patch_strides,
                                            patch_shift, patch_inv_span, field,
                                            result, &bad);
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
