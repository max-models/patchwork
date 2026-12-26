/* The C++ version (CPU) of the scatter_patches_2d kernel.
 *
 * The same cells, weights, owner check and operations as the Pyccel version (see
 * scatter_patches_2d_pyccel.py). On one thread the markers are deposited straight
 * into the field; on several, each contiguous share of them goes into its own
 * zeroed copy and the copies are added to the field in their order.
 */
#include <cstdint>
#include <cstdlib>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "patchwork/kernels/scatter_patches.hpp"

namespace {

using i64 = int64_t;
using patchwork_patches::across;
using patchwork_patches::plane_of;

/* Fewest markers worth the per-thread buffers. */
constexpr i64 MIN_PARALLEL = 20000;

template <typename Real, bool BOUNDED>
void deposit_cells(i64 first, i64 last, const Real* __restrict__ positions, i64 stride,
             const Real* __restrict__ values, const double* __restrict__ origin,
             const double* __restrict__ spacing, const i64* __restrict__ cells,
             const i64* __restrict__ periodic, i64 map_shift,
             const int32_t* __restrict__ patch_map,
             const i64* __restrict__ patch_base,
             const i64* __restrict__ patch_strides,
             const int32_t* __restrict__ patch_shift,
             const double* __restrict__ patch_inv_span,
             double* __restrict__ field, i64* __restrict__ status) {
    const i64 num_x = cells[0], num_y = cells[1];
    const i64 map_y = num_y >> map_shift;
    const double nx = (double)num_x, ny = (double)num_y;
    const double inverse_x = 1.0 / spacing[0], inverse_y = 1.0 / spacing[1];
    const double origin_x = origin[0], origin_y = origin[1];
    const double far_x = std::fabs(origin_x) / spacing[0];
    const double far_y = std::fabs(origin_y) / spacing[1];
    const int periodic_x = periodic[0] == 1, periodic_y = periodic[1] == 1;
    const Real* __restrict__ px = positions;
    const Real* __restrict__ py = positions + stride;
    for (i64 p = first; p < last; ++p) {
        const double position_x = ((double)px[p] - origin_x) * inverse_x;
        const double position_y = ((double)py[p] - origin_y) * inverse_y;
        if (!(position_x > -1.0e300 && position_x < 1.0e300)) continue;
        if (!(position_y > -1.0e300 && position_y < 1.0e300)) continue;
        double local_x = position_x, local_y = position_y;
        i64 cell_x, cell_y;
        if constexpr (BOUNDED) {
            if (!(position_x >= 0.0 && position_x <= nx && position_y >= 0.0
                  && position_y <= ny))
                continue;
            cell_x = (i64)position_x;
            cell_y = (i64)position_y;
            if (cell_x > num_x - 1) cell_x = num_x - 1;
            if (cell_y > num_y - 1) cell_y = num_y - 1;
        } else {
            if (periodic_x) {
                if (!(position_x >= 0.0 && position_x < nx))
                    local_x = position_x - nx * std::floor(position_x / nx);
                cell_x = (i64)std::floor(local_x);
                if (cell_x > num_x - 1) cell_x = num_x - 1;
                if (cell_x < 0) cell_x = 0;
            } else {
                if (position_x < 0.0 || position_x > nx) continue;
                cell_x = (i64)position_x;
            }
            if (cell_x > num_x - 1) cell_x = num_x - 1;
            if (periodic_y) {
                if (!(position_y >= 0.0 && position_y < ny))
                    local_y = position_y - ny * std::floor(position_y / ny);
                cell_y = (i64)std::floor(local_y);
                if (cell_y > num_y - 1) cell_y = num_y - 1;
                if (cell_y < 0) cell_y = 0;
            } else {
                if (position_y < 0.0 || position_y > ny) continue;
                cell_y = (i64)position_y;
            }
            if (cell_y > num_y - 1) cell_y = num_y - 1;
        }
        i64 patch = (i64)patch_map[(cell_x >> map_shift) * map_y + (cell_y >> map_shift)];
        if (patch < 0) {
            if (patch == -2) {
                status[0] = 1;
                continue;
            }
            const i64 ax = across(local_x, cell_x, num_x, periodic_x, far_x);
            const i64 ay = across(local_y, cell_y, num_y, periodic_y, far_y);
            int cross_x = 0, cross_y = 0;
            i64 found = -1;
            if (ax >= 0) {
                const i64 q = (i64)patch_map[(ax >> map_shift) * map_y + (cell_y >> map_shift)];
                if (q >= 0) {
                    found = q;
                    cross_x = 1;
                }
            }
            if (found < 0 && ay >= 0) {
                const i64 q = (i64)patch_map[(cell_x >> map_shift) * map_y + (ay >> map_shift)];
                if (q >= 0) {
                    found = q;
                    cross_y = 1;
                }
            }
            if (found < 0 && ax >= 0 && ay >= 0) {
                const i64 q = (i64)patch_map[(ax >> map_shift) * map_y + (ay >> map_shift)];
                if (q >= 0) {
                    found = q;
                    cross_x = cross_y = 1;
                }
            }
            if (found < 0) continue;
            patch = found;
            if (cross_x) {
                local_x = plane_of(local_x, cell_x, ax);
                cell_x = ax;
            }
            if (cross_y) {
                local_y = plane_of(local_y, cell_y, ay);
                cell_y = ay;
            }
        }
        const i64 shift = (i64)patch_shift[patch];
        const i64 node_x = cell_x >> shift;
        const i64 node_y = cell_y >> shift;
        const i64 lower_x = node_x << shift;
        const i64 lower_y = node_y << shift;
        const i64 sx = patch_strides[2 * patch];
        const i64 sy = 1;
        const double inverse = patchwork_patches::inverse_power_of_two(shift);
        const double fraction_x = (local_x - (double)lower_x) * inverse;
        const double fraction_y = (local_y - (double)lower_y) * inverse;
        const i64 base =
            patch_base[patch] + node_x * sx + node_y * sy;
        const double value = (double)values[p];
        const double lower = (1.0 - fraction_y) * value;
        const double upper = fraction_y * value;
        field[base] += (1.0 - fraction_x) * lower;
        field[base + sx] += fraction_x * lower;
        field[base + sy] += (1.0 - fraction_x) * upper;
        field[base + sx + sy] += fraction_x * upper;
    }
}

template <typename Real>
void deposit_bounded(
    i64 first, i64 last, const Real* __restrict__ positions, i64 stride,
    const Real* __restrict__ values, const double* __restrict__ origin,
    const double* __restrict__ spacing, const i64* __restrict__ cells,
    i64 map_shift, const int32_t* __restrict__ patch_map,
    const i64* __restrict__ patch_base,
    const i64* __restrict__ patch_strides,
    const int32_t* __restrict__ patch_shift,
    const double* __restrict__ patch_inv_span,
    double* __restrict__ field, i64* __restrict__ status) {
    const i64 num_x = cells[0], num_y = cells[1];
    const double nx = (double)num_x, ny = (double)num_y;
    const double inverse_x = 1.0 / spacing[0], inverse_y = 1.0 / spacing[1];
    const double origin_x = origin[0], origin_y = origin[1];
    const double far_x = std::fabs(origin_x) / spacing[0];
    const double far_y = std::fabs(origin_y) / spacing[1];
    const i64 map_y = num_y >> map_shift;
    const Real* __restrict__ px = positions;
    const Real* __restrict__ py = positions + stride;
    auto one = [&](i64 p) {
        double position_x = ((double)px[p] - origin_x) * inverse_x;
        double position_y = ((double)py[p] - origin_y) * inverse_y;
        if (!(position_x >= 0.0 && position_x <= nx && position_y >= 0.0
              && position_y <= ny))
            return;
        i64 cell_x = (i64)position_x;
        i64 cell_y = (i64)position_y;
        if (cell_x > num_x - 1) cell_x = num_x - 1;
        if (cell_y > num_y - 1) cell_y = num_y - 1;
        i64 patch = (i64)patch_map[(cell_x >> map_shift) * map_y + (cell_y >> map_shift)];
        if (patch == -2) {
            status[0] = 1;
            return;
        }
        if (patch < 0) {
            const i64 ax = across(position_x, cell_x, num_x, 0, far_x);
            const i64 ay = across(position_y, cell_y, num_y, 0, far_y);
            i64 found = -1;
            int cross_x = 0, cross_y = 0;
            if (ax >= 0) {
                const i64 q = (i64)patch_map[(ax >> map_shift) * map_y + (cell_y >> map_shift)];
                if (q >= 0) { found = q; cross_x = 1; }
            }
            if (found < 0 && ay >= 0) {
                const i64 q = (i64)patch_map[(cell_x >> map_shift) * map_y + (ay >> map_shift)];
                if (q >= 0) { found = q; cross_y = 1; }
            }
            if (found < 0 && ax >= 0 && ay >= 0) {
                const i64 q = (i64)patch_map[(ax >> map_shift) * map_y + (ay >> map_shift)];
                if (q >= 0) { found = q; cross_x = cross_y = 1; }
            }
            if (found < 0) return;
            patch = found;
            if (cross_x) { position_x = plane_of(position_x, cell_x, ax); cell_x = ax; }
            if (cross_y) { position_y = plane_of(position_y, cell_y, ay); cell_y = ay; }
        }
        const i64 shift = (i64)patch_shift[patch];
        const i64 node_x = cell_x >> shift;
        const i64 node_y = cell_y >> shift;
        const i64 sx = patch_strides[2 * patch];
        const i64 sy = 1;
        const double inverse = patchwork_patches::inverse_power_of_two(shift);
        const double fraction_x = (position_x - (double)(node_x << shift)) * inverse;
        const double fraction_y = (position_y - (double)(node_y << shift)) * inverse;
        const i64 base = patch_base[patch] + node_x * sx + node_y * sy;
        const double value = (double)values[p];
        const double lower = (1.0 - fraction_y) * value;
        const double upper = fraction_y * value;
        field[base] += (1.0 - fraction_x) * lower;
        field[base + sx] += fraction_x * lower;
        field[base + sy] += (1.0 - fraction_x) * upper;
        field[base + sx + sy] += fraction_x * upper;
    };
    i64 p = first;
    for (; p + 3 < last; p += 4) {
        i64 base[4], sx[4], sy[4];
        double fx[4], lower[4], upper[4];
        bool all_clean = true;
        for (int a = 0; a < 4; ++a) {
            const i64 idx = p + a;
            const double position_x = ((double)px[idx] - origin_x) * inverse_x;
            const double position_y = ((double)py[idx] - origin_y) * inverse_y;
            if (!(position_x >= 0.0 && position_x <= nx && position_y >= 0.0
                  && position_y <= ny)) {
                all_clean = false;
                break;
            }
            i64 cell_x = (i64)position_x;
            i64 cell_y = (i64)position_y;
            if (cell_x > num_x - 1) cell_x = num_x - 1;
            if (cell_y > num_y - 1) cell_y = num_y - 1;
            const i64 patch = (i64)patch_map[
                (cell_x >> map_shift) * map_y + (cell_y >> map_shift)];
            if (patch < 0) {
                all_clean = false;
                break;
            }
            const i64 shift = (i64)patch_shift[patch];
            const i64 node_x = cell_x >> shift;
            const i64 node_y = cell_y >> shift;
            sx[a] = patch_strides[2 * patch];
            sy[a] = 1;
            const double inverse = patchwork_patches::inverse_power_of_two(shift);
            fx[a] = (position_x - (double)(node_x << shift)) * inverse;
            const double fraction_y = (position_y - (double)(node_y << shift)) * inverse;
            const double value = (double)values[idx];
            base[a] = patch_base[patch] + node_x * sx[a] + node_y * sy[a];
            lower[a] = (1.0 - fraction_y) * value;
            upper[a] = fraction_y * value;
        }
        if (!all_clean) {
            for (int a = 0; a < 4; ++a) one(p + a);
            continue;
        }
        for (int a = 0; a < 4; ++a) {
            field[base[a]] += (1.0 - fx[a]) * lower[a];
            field[base[a] + sx[a]] += fx[a] * lower[a];
            field[base[a] + sy[a]] += (1.0 - fx[a]) * upper[a];
            field[base[a] + sx[a] + sy[a]] += fx[a] * upper[a];
        }
    }
    for (; p < last; ++p) one(p);
}

template <typename Real>
void deposit(i64 first, i64 last, const Real* __restrict__ positions, i64 stride,
             const Real* __restrict__ values, const double* __restrict__ origin,
             const double* __restrict__ spacing, const i64* __restrict__ cells,
             const i64* __restrict__ periodic, i64 map_shift,
             const int32_t* __restrict__ patch_map,
             const i64* __restrict__ patch_base,
             const i64* __restrict__ patch_strides,
             const int32_t* __restrict__ patch_shift,
             const double* __restrict__ patch_inv_span,
             double* __restrict__ field, i64* __restrict__ status) {
    if (periodic[0] == 0 && periodic[1] == 0)
        deposit_bounded<Real>(first, last, positions, stride, values, origin, spacing, cells, map_shift, patch_map, patch_base, patch_strides, patch_shift, patch_inv_span, field, status);
    else
        deposit_cells<Real, false>(first, last, positions, stride, values, origin, spacing, cells, periodic, map_shift, patch_map, patch_base, patch_strides, patch_shift, patch_inv_span, field, status);
}

}  // namespace

template <typename Real>
void scatter_patches_2d(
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
    (void)origin_shape; (void)spacing_shape; (void)cells_shape; (void)periodic_shape;
    (void)patch_map_shape; (void)patch_base_shape;
    (void)patch_strides_shape; (void)patch_shift_shape; (void)patch_inv_span_shape;
    (void)status_shape;
    const i64 n = values_shape[0], stride = positions_shape[1];
    const i64 nodes = field_shape[0];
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
        deposit<Real>(0, n, positions, stride, values, origin, spacing, cells,
                      periodic, map_shift, patch_map, patch_base,
                      patch_strides, patch_shift, patch_inv_span, field, status);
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
            deposit<Real>(first, last, positions, stride, values, origin, spacing,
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
