/* The C++ version (CPU) of the scatter_patches_3d kernel.
 *
 * The same cells, weights, owner check and operations as the Pyccel version (see
 * scatter_patches_3d_pyccel.py). On one thread the markers are deposited straight
 * into the field; on several, each contiguous share of them goes into its own
 * zeroed copy and the copies are added to the field in their order. With no
 * periodic axis the interior markers are processed four at a time, so the cell
 * lookups and weights of a group overlap before their eight corner additions.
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
    const i64 num_x = cells[0], num_y = cells[1], num_z = cells[2];
    const double nx = (double)num_x, ny = (double)num_y, nz = (double)num_z;
    const double inverse_x = 1.0 / spacing[0];
    const double inverse_y = 1.0 / spacing[1];
    const double inverse_z = 1.0 / spacing[2];
    const double origin_x = origin[0], origin_y = origin[1], origin_z = origin[2];
    const double far_x = std::fabs(origin_x) / spacing[0];
    const double far_y = std::fabs(origin_y) / spacing[1];
    const double far_z = std::fabs(origin_z) / spacing[2];
    const i64 map_y = num_y >> map_shift, map_z = num_z >> map_shift;
    const Real* __restrict__ pxa = positions;
    const Real* __restrict__ pya = positions + stride;
    const Real* __restrict__ pza = positions + 2 * stride;

    auto one = [&](i64 p) {
        const double position_x = ((double)pxa[p] - origin_x) * inverse_x;
        const double position_y = ((double)pya[p] - origin_y) * inverse_y;
        const double position_z = ((double)pza[p] - origin_z) * inverse_z;
        if (!(position_x >= 0.0 && position_x <= nx && position_y >= 0.0
              && position_y <= ny && position_z >= 0.0 && position_z <= nz))
            return;
        double local_x = position_x, local_y = position_y, local_z = position_z;
        i64 cell_x = (i64)position_x;
        i64 cell_y = (i64)position_y;
        i64 cell_z = (i64)position_z;
        if (cell_x > num_x - 1) cell_x = num_x - 1;
        if (cell_y > num_y - 1) cell_y = num_y - 1;
        if (cell_z > num_z - 1) cell_z = num_z - 1;
        i64 patch = (i64)patch_map[
            ((cell_x >> map_shift) * map_y + (cell_y >> map_shift)) * map_z
            + (cell_z >> map_shift)];
        if (patch == -2) {
            status[0] = 1;
            return;
        }
        if (patch < 0) {
            const i64 ax = across(local_x, cell_x, num_x, 0, far_x);
            const i64 ay = across(local_y, cell_y, num_y, 0, far_y);
            const i64 az = across(local_z, cell_z, num_z, 0, far_z);
            const int bits_list[7] = {1, 2, 4, 3, 5, 6, 7};
            for (int bi = 0; bi < 7; ++bi) {
                const int bits = bits_list[bi];
                if ((bits & 1) && ax < 0) continue;
                if ((bits & 2) && ay < 0) continue;
                if ((bits & 4) && az < 0) continue;
                const i64 cx = (bits & 1) ? ax : cell_x;
                const i64 cy = (bits & 2) ? ay : cell_y;
                const i64 cz = (bits & 4) ? az : cell_z;
                const i64 q = (i64)patch_map[
                    ((cx >> map_shift) * map_y + (cy >> map_shift)) * map_z
                    + (cz >> map_shift)];
                if (q >= 0) {
                    patch = q;
                    if (bits & 1) {
                        local_x = plane_of(local_x, cell_x, ax);
                        cell_x = ax;
                    }
                    if (bits & 2) {
                        local_y = plane_of(local_y, cell_y, ay);
                        cell_y = ay;
                    }
                    if (bits & 4) {
                        local_z = plane_of(local_z, cell_z, az);
                        cell_z = az;
                    }
                    break;
                }
            }
            if (patch < 0) return;
        }
        const i64 shift = (i64)patch_shift[patch];
        const i64 node_x = cell_x >> shift;
        const i64 node_y = cell_y >> shift;
        const i64 node_z = cell_z >> shift;
        const i64 lower_x = node_x << shift;
        const i64 lower_y = node_y << shift;
        const i64 lower_z = node_z << shift;
        const i64 sx = patch_strides[3 * patch];
        const i64 sy = patch_strides[3 * patch + 1];
        constexpr i64 sz = 1;
        const double inverse = patchwork_patches::inverse_power_of_two(shift);
        const double fx = (local_x - (double)lower_x) * inverse;
        const double fy = (local_y - (double)lower_y) * inverse;
        const double fz = (local_z - (double)lower_z) * inverse;
        const i64 base =
            patch_base[patch] + node_x * sx + node_y * sy + node_z * sz;
        const double gx = 1.0 - fx, gy = 1.0 - fy, gz = 1.0 - fz;
        const double value = (double)values[p];
        const double w00 = gx * gy * value;
        const double w10 = fx * gy * value;
        const double w01 = gx * fy * value;
        const double w11 = fx * fy * value;
        field[base] += w00 * gz;
        field[base + sx] += w10 * gz;
        field[base + sy] += w01 * gz;
        field[base + sx + sy] += w11 * gz;
        const i64 top = base + sz;
        field[top] += w00 * fz;
        field[top + sx] += w10 * fz;
        field[top + sy] += w01 * fz;
        field[top + sx + sy] += w11 * fz;
    };

    i64 p = first;
    for (; p + 3 < last; p += 4) {
        double posx[4], posy[4], posz[4];
        i64 cellx[4], celly[4], cellz[4], patch_of[4];
        bool all_clean = true;
        for (int a = 0; a < 4; ++a) {
            const i64 idx = p + a;
            posx[a] = ((double)pxa[idx] - origin_x) * inverse_x;
            posy[a] = ((double)pya[idx] - origin_y) * inverse_y;
            posz[a] = ((double)pza[idx] - origin_z) * inverse_z;
            if (!(posx[a] >= 0.0 && posx[a] <= nx && posy[a] >= 0.0
                  && posy[a] <= ny && posz[a] >= 0.0 && posz[a] <= nz)) {
                all_clean = false;
                break;
            }
            cellx[a] = (i64)posx[a];
            celly[a] = (i64)posy[a];
            cellz[a] = (i64)posz[a];
            if (cellx[a] > num_x - 1) cellx[a] = num_x - 1;
            if (celly[a] > num_y - 1) celly[a] = num_y - 1;
            if (cellz[a] > num_z - 1) cellz[a] = num_z - 1;
            patch_of[a] = (i64)patch_map[
                ((cellx[a] >> map_shift) * map_y + (celly[a] >> map_shift)) * map_z
                + (cellz[a] >> map_shift)];
            if (patch_of[a] < 0) {
                all_clean = false;
                break;
            }
        }
        if (!all_clean) {
            for (int a = 0; a < 4; ++a) one(p + a);
            continue;
        }
        i64 base[4], sx[4], sy[4], sz[4];
        double w00[4], w10[4], w01[4], w11[4], fz[4];
        for (int a = 0; a < 4; ++a) {
            const i64 patch = patch_of[a];
            const i64 shift = (i64)patch_shift[patch];
            const i64 node_x = cellx[a] >> shift;
            const i64 node_y = celly[a] >> shift;
            const i64 node_z = cellz[a] >> shift;
            sx[a] = patch_strides[3 * patch];
            sy[a] = patch_strides[3 * patch + 1];
            sz[a] = 1;
            const double inverse = patchwork_patches::inverse_power_of_two(shift);
            const double fx = (posx[a] - (double)(node_x << shift)) * inverse;
            const double fy = (posy[a] - (double)(node_y << shift)) * inverse;
            const double fz_a = (posz[a] - (double)(node_z << shift)) * inverse;
            const double gx = 1.0 - fx, gy = 1.0 - fy;
            const double value = (double)values[p + a];
            base[a] = patch_base[patch] + node_x * sx[a] + node_y * sy[a]
                + node_z * sz[a];
            w00[a] = gx * gy * value;
            w10[a] = fx * gy * value;
            w01[a] = gx * fy * value;
            w11[a] = fx * fy * value;
            fz[a] = fz_a;
        }
        for (int a = 0; a < 4; ++a) {
            const double gz = 1.0 - fz[a];
            field[base[a]] += w00[a] * gz;
            field[base[a] + sx[a]] += w10[a] * gz;
            field[base[a] + sy[a]] += w01[a] * gz;
            field[base[a] + sx[a] + sy[a]] += w11[a] * gz;
            const i64 top = base[a] + sz[a];
            field[top] += w00[a] * fz[a];
            field[top + sx[a]] += w10[a] * fz[a];
            field[top + sy[a]] += w01[a] * fz[a];
            field[top + sx[a] + sy[a]] += w11[a] * fz[a];
        }
    }
    for (; p < last; ++p) one(p);
}

template <typename Real>
void deposit_generic(
    i64 first, i64 last, const Real* __restrict__ positions, i64 stride,
    const Real* __restrict__ values, const double* __restrict__ origin,
    const double* __restrict__ spacing, const i64* __restrict__ cells,
    const i64* __restrict__ periodic, i64 map_shift,
    const int32_t* __restrict__ patch_map,
    const i64* __restrict__ patch_base,
    const i64* __restrict__ patch_strides,
    const int32_t* __restrict__ patch_shift,
    const double* __restrict__ patch_inv_span,
    double* __restrict__ field, i64* __restrict__ status) {
    const i64 num_x = cells[0], num_y = cells[1], num_z = cells[2];
    const double nx = (double)num_x, ny = (double)num_y, nz = (double)num_z;
    const double inverse_x = 1.0 / spacing[0];
    const double inverse_y = 1.0 / spacing[1];
    const double inverse_z = 1.0 / spacing[2];
    const double origin_x = origin[0], origin_y = origin[1], origin_z = origin[2];
    const double far_x = std::fabs(origin_x) / spacing[0];
    const double far_y = std::fabs(origin_y) / spacing[1];
    const double far_z = std::fabs(origin_z) / spacing[2];
    const int periodic_x = periodic[0] == 1;
    const int periodic_y = periodic[1] == 1;
    const int periodic_z = periodic[2] == 1;
    const i64 map_y = num_y >> map_shift, map_z = num_z >> map_shift;
    const Real* __restrict__ px = positions;
    const Real* __restrict__ py = positions + stride;
    const Real* __restrict__ pz = positions + 2 * stride;
    for (i64 p = first; p < last; ++p) {
        const double position_x = ((double)px[p] - origin_x) * inverse_x;
        const double position_y = ((double)py[p] - origin_y) * inverse_y;
        const double position_z = ((double)pz[p] - origin_z) * inverse_z;
        if (!(position_x > -1.0e300 && position_x < 1.0e300)) continue;
        if (!(position_y > -1.0e300 && position_y < 1.0e300)) continue;
        if (!(position_z > -1.0e300 && position_z < 1.0e300)) continue;
        double local_x = position_x, local_y = position_y, local_z = position_z;
        i64 cell_x, cell_y, cell_z;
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
        if (periodic_z) {
            if (!(position_z >= 0.0 && position_z < nz))
                local_z = position_z - nz * std::floor(position_z / nz);
            cell_z = (i64)std::floor(local_z);
            if (cell_z > num_z - 1) cell_z = num_z - 1;
            if (cell_z < 0) cell_z = 0;
        } else {
            if (position_z < 0.0 || position_z > nz) continue;
            cell_z = (i64)position_z;
        }
        if (cell_z > num_z - 1) cell_z = num_z - 1;
        i64 patch = (i64)patch_map[
            ((cell_x >> map_shift) * map_y + (cell_y >> map_shift)) * map_z
            + (cell_z >> map_shift)];
        if (patch < 0) {
            if (patch == -2) {
                status[0] = 1;
                continue;
            }
            const i64 ax = across(local_x, cell_x, num_x, periodic_x, far_x);
            const i64 ay = across(local_y, cell_y, num_y, periodic_y, far_y);
            const i64 az = across(local_z, cell_z, num_z, periodic_z, far_z);
            const int bits_list[7] = {1, 2, 4, 3, 5, 6, 7};
            for (int bi = 0; bi < 7; ++bi) {
                const int bits = bits_list[bi];
                if ((bits & 1) && ax < 0) continue;
                if ((bits & 2) && ay < 0) continue;
                if ((bits & 4) && az < 0) continue;
                const i64 cx = (bits & 1) ? ax : cell_x;
                const i64 cy = (bits & 2) ? ay : cell_y;
                const i64 cz = (bits & 4) ? az : cell_z;
                const i64 q = (i64)patch_map[
                    ((cx >> map_shift) * map_y + (cy >> map_shift)) * map_z
                    + (cz >> map_shift)];
                if (q >= 0) {
                    patch = q;
                    if (bits & 1) {
                        local_x = plane_of(local_x, cell_x, ax);
                        cell_x = ax;
                    }
                    if (bits & 2) {
                        local_y = plane_of(local_y, cell_y, ay);
                        cell_y = ay;
                    }
                    if (bits & 4) {
                        local_z = plane_of(local_z, cell_z, az);
                        cell_z = az;
                    }
                    break;
                }
            }
            if (patch < 0) continue;
        }
        const i64 shift = (i64)patch_shift[patch];
        const i64 node_x = cell_x >> shift;
        const i64 node_y = cell_y >> shift;
        const i64 node_z = cell_z >> shift;
        const i64 lower_x = node_x << shift;
        const i64 lower_y = node_y << shift;
        const i64 lower_z = node_z << shift;
        const i64 sx = patch_strides[3 * patch];
        const i64 sy = patch_strides[3 * patch + 1];
        constexpr i64 sz = 1;
        const double inverse = patchwork_patches::inverse_power_of_two(shift);
        const double fx = (local_x - (double)lower_x) * inverse;
        const double fy = (local_y - (double)lower_y) * inverse;
        const double fz = (local_z - (double)lower_z) * inverse;
        const i64 base =
            patch_base[patch] + node_x * sx + node_y * sy + node_z * sz;
        const double gx = 1.0 - fx, gy = 1.0 - fy, gz = 1.0 - fz;
        const double value = (double)values[p];
        const double w00 = gx * gy * value;
        const double w10 = fx * gy * value;
        const double w01 = gx * fy * value;
        const double w11 = fx * fy * value;
        field[base] += w00 * gz;
        field[base + sx] += w10 * gz;
        field[base + sy] += w01 * gz;
        field[base + sx + sy] += w11 * gz;
        const i64 top = base + sz;
        field[top] += w00 * fz;
        field[top + sx] += w10 * fz;
        field[top + sy] += w01 * fz;
        field[top + sx + sy] += w11 * fz;
    }
}

template <typename Real>
void deposit(
    i64 first, i64 last, const Real* __restrict__ positions, i64 stride,
    const Real* __restrict__ values, const double* __restrict__ origin,
    const double* __restrict__ spacing, const i64* __restrict__ cells,
    const i64* __restrict__ periodic, i64 map_shift,
    const int32_t* __restrict__ patch_map,
    const i64* __restrict__ patch_base,
    const i64* __restrict__ patch_strides,
    const int32_t* __restrict__ patch_shift,
    const double* __restrict__ patch_inv_span,
    double* __restrict__ field, i64* __restrict__ status) {
    if (periodic[0] == 0 && periodic[1] == 0 && periodic[2] == 0)
        deposit_bounded<Real>(first, last, positions, stride, values, origin,
                              spacing, cells, map_shift, patch_map, patch_base,
                              patch_strides, patch_shift, patch_inv_span, field,
                              status);
    else
        deposit_generic<Real>(first, last, positions, stride, values, origin,
                              spacing, cells, periodic, map_shift, patch_map,
                              patch_base, patch_strides, patch_shift,
                              patch_inv_span, field, status);
}

}  // namespace

template <typename Real>
void scatter_patches_3d(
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
                      periodic, map_shift, patch_map, patch_base, patch_strides,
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
