// One marker on the patches: its patch and cell, the linear gather there and its deposit.
//
// For kernels that do several things with a marker in one pass, also in other packages. The
// gather_patches_* and scatter_patches_* kernels run the same functions. In Python,
// `AMRHierarchy.kernel_arguments` gives the arguments of `MeshView`, in its order;
// patch_markers.cuh is the CUDA version.
//
//     const MeshView<2> mesh(origin, spacing, cells, periodic, map_shift, patch_map, patch_base,
//                            patch_strides, patch_shift, patch_inv_span);
//     PatchPoint<2> point;
//     if (locate(mesh, {x, y}, point) >= 0) scatter(point, charge, density);
//
// Do the steps in turn on blocks of about a hundred markers (gather, push, deposit): all steps
// of one marker after the other wait for each other's results, and take longer than one loop
// over all markers per step.

#ifndef PATCHWORK_KERNELS_PATCH_MARKERS_HPP
#define PATCHWORK_KERNELS_PATCH_MARKERS_HPP

#include <cmath>
#include <cstdint>

#include "patchwork/kernels/scatter_patches.hpp"

namespace patchwork_patches {

// What `locate` returns instead of a patch: no patch holds the marker, or one of another rank.
constexpr i64 NO_PATCH = -1, OTHER_RANK = -2;

// The patches of this rank as the kernels see them. The scalars are copied, the tables are not.
template <int NDIM>
struct MeshView {
    static_assert(NDIM >= 1 && NDIM <= 3, "patchwork has 1, 2 or 3 dimensions");

    double low[NDIM], high[NDIM], spacing[NDIM], far[NDIM];
    i64 cells[NDIM], map_cells[NDIM];
    int periodic[NDIM];
    i64 map_shift;
    const std::int32_t* patch_map;
    const i64* patch_base;
    const i64* patch_strides;
    const std::int32_t* patch_shift;

    // origin: the lower and then the upper bounds; spacing, cells: of the finest level;
    // patch_map: the local patch of every block of 2^map_shift finest cells, -1 in a gap and -2
    // on another rank; node n of a patch is at patch_base + sum(n * strides) of the flat field,
    // and its cells are 2^patch_shift finest ones wide.
    MeshView(const double* origin, const double* spacing_of, const i64* cells_of,
             const i64* periodic_of, i64 shift, const std::int32_t* map, const i64* base,
             const i64* strides, const std::int32_t* shifts, const double* /*inv_span*/)
        : map_shift(shift), patch_map(map), patch_base(base), patch_strides(strides),
          patch_shift(shifts) {
        for (int axis = 0; axis < NDIM; ++axis) {
            low[axis] = origin[axis];
            high[axis] = origin[NDIM + axis];
            spacing[axis] = spacing_of[axis];
            far[axis] = std::fabs(low[axis]) / spacing[axis];
            cells[axis] = cells_of[axis];
            map_cells[axis] = cells[axis] >> shift;
            periodic[axis] = periodic_of[axis] == 1;
        }
    }

    // The entry of the patch map of a finest cell.
    inline i64 at(const i64* cell) const {
        i64 block = cell[0] >> map_shift;
        for (int axis = 1; axis < NDIM; ++axis)
            block = block * map_cells[axis] + (cell[axis] >> map_shift);
        return (i64)patch_map[block];
    }
};

// Where a marker is: the flat index of the lower node of its cell, the distance to the next
// node along each axis (1 along the last), and the place in the cell, 0 to 1.
template <int NDIM>
struct PatchPoint {
    i64 base, strides[NDIM];
    double fraction[NDIM];
};

// The patch across the wall of a gap for a marker on that wall, -1 if there is none; moves the
// marker there. First across one axis, then two, then three.
template <int NDIM>
i64 cross_wall(const MeshView<NDIM>& mesh, double* local, i64* cell) {
    i64 other[NDIM];
    for (int axis = 0; axis < NDIM; ++axis)
        other[axis] = across(local[axis], cell[axis], mesh.cells[axis], mesh.periodic[axis],
                             mesh.far[axis]);
    const int order[7] = {1, 2, 4, 3, 5, 6, 7};
    for (const int bits : order) {
        if (bits >> NDIM) continue;
        bool valid = true;
        i64 crossed[NDIM];
        for (int axis = 0; axis < NDIM; ++axis) {
            const bool over = (bits >> axis) & 1;
            crossed[axis] = over ? other[axis] : cell[axis];
            valid = valid && crossed[axis] >= 0;
        }
        if (!valid) continue;
        const i64 patch = mesh.at(crossed);
        if (patch < 0) continue;
        for (int axis = 0; axis < NDIM; ++axis)
            if ((bits >> axis) & 1) {
                local[axis] = plane_of(local[axis], cell[axis], other[axis]);
                cell[axis] = other[axis];
            }
        return patch;
    }
    return NO_PATCH;
}

// The local patch of the marker at `x`, and `point` in it. NO_PATCH outside the domain, in a
// gap, for NaN and `reach` or more cells away on a periodic axis; OTHER_RANK where another rank
// holds the cell. `point` is set only for a patch. BOUNDED: no axis is periodic.
template <bool BOUNDED = false, int NDIM>
inline i64 locate(const MeshView<NDIM>& mesh, const double (&x)[NDIM], PatchPoint<NDIM>& point,
                  double reach = DEPOSIT_REACH) {
    double local[NDIM];
    i64 cell[NDIM];
    for (int axis = 0; axis < NDIM; ++axis)
        if (!place(x[axis], mesh.low[axis], mesh.high[axis], mesh.spacing[axis],
                   mesh.cells[axis], BOUNDED ? 0 : mesh.periodic[axis], reach, local[axis],
                   cell[axis]))
            return NO_PATCH;
    i64 patch = mesh.at(cell);
    if (patch < 0) {
        if (patch == OTHER_RANK) return OTHER_RANK;
        patch = cross_wall(mesh, local, cell);
        if (patch < 0) return NO_PATCH;
    }
    const i64 shift = (i64)mesh.patch_shift[patch];
    const double inverse = inverse_power_of_two(shift);
    i64 base = mesh.patch_base[patch];
    for (int axis = 0; axis < NDIM; ++axis) {
        const i64 node = cell[axis] >> shift;
        const i64 step = axis == NDIM - 1 ? 1 : mesh.patch_strides[NDIM * patch + axis];
        point.strides[axis] = step;
        base += node * step;
        point.fraction[axis] = (local[axis] - (double)(node << shift)) * inverse;
    }
    point.base = base;
    return patch;
}

// The linear interpolation of the flat node field at a point.
template <int NDIM>
inline double gather(const PatchPoint<NDIM>& point, const double* __restrict__ field) {
    const double* f = field + point.base;
    const double fx = point.fraction[0];
    if constexpr (NDIM == 1) {
        return f[0] + fx * (f[1] - f[0]);
    } else {
        const i64 sx = point.strides[0], sy = point.strides[1];
        const double fy = point.fraction[1];
        const auto plane = [&](const double* g) {
            const double l0 = g[0] + fx * (g[sx] - g[0]);
            const double l1 = g[sy] + fx * (g[sx + sy] - g[sy]);
            return l0 + fy * (l1 - l0);
        };
        if constexpr (NDIM == 2) {
            return plane(f);
        } else {
            const double l0 = plane(f);
            return l0 + point.fraction[2] * (plane(f + point.strides[2]) - l0);
        }
    }
}

// Adds `value` at a point to the nodes of the flat field, with the weights of `gather`. Not
// atomic: with threads each needs a field of its own.
template <int NDIM>
inline void scatter(const PatchPoint<NDIM>& point, double value, double* __restrict__ field) {
    double* f = field + point.base;
    const double fx = point.fraction[0], gx = 1.0 - fx;
    if constexpr (NDIM == 1) {
        f[0] += gx * value;
        f[1] += fx * value;
    } else if constexpr (NDIM == 2) {
        const i64 sx = point.strides[0];
        const double fy = point.fraction[1];
        const double lower = (1.0 - fy) * value, upper = fy * value;
        f[0] += gx * lower;
        f[sx] += fx * lower;
        f[1] += gx * upper;
        f[sx + 1] += fx * upper;
    } else {
        const i64 sx = point.strides[0], sy = point.strides[1];
        const double fy = point.fraction[1], fz = point.fraction[2];
        const double gy = 1.0 - fy, gz = 1.0 - fz;
        const double w00 = gx * gy * value, w10 = fx * gy * value;
        const double w01 = gx * fy * value, w11 = fx * fy * value;
        f[0] += w00 * gz;
        f[sx] += w10 * gz;
        f[sy] += w01 * gz;
        f[sx + sy] += w11 * gz;
        f[1] += w00 * fz;
        f[sx + 1] += w10 * fz;
        f[sy + 1] += w01 * fz;
        f[sx + sy + 1] += w11 * fz;
    }
}

}  // namespace patchwork_patches

#endif  // PATCHWORK_KERNELS_PATCH_MARKERS_HPP
