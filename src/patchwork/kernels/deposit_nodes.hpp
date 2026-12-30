// Cloud-in-cell deposit onto the nodes of a composite mesh, for the C++ versions of
// deposit_nodes_1d and deposit_nodes_3d.
//
// `leaf_map` gives the leaf cell of every finest lattice cell (-1 in a gap or outside the
// domain); a point on the wall of a gap deposits into the leaf cell across the wall, the
// rule `across` of scatter_patches.hpp. The points are the first `count` columns of rows
// `stride` apart: a marker store may have room to spare.

#ifndef PATCHWORK_KERNELS_DEPOSIT_NODES_HPP
#define PATCHWORK_KERNELS_DEPOSIT_NODES_HPP

#include "patchwork/kernels/grid_markers.hpp"
#include "patchwork/kernels/scatter_patches.hpp"

namespace patchwork_grid {

template <int NDIM>
void deposit_nodes(const double* points, i64 stride, const double* charges, i64 count,
                   const double* origin, const double* spacing, const i64* cells,
                   const i64* periodic, const i64* leaf_map, const i64* cell_corners,
                   const i64* cell_lower, const i64* cell_span, const i64* cell_patch,
                   i64* found, double* charge, i64 num_nodes) {
    constexpr int corners = 1 << NDIM;
    const auto lattice = [&](const i64* cell) {
        i64 flat = cell[0];
        for (int d = 1; d < NDIM; ++d) flat = flat * cells[d] + cell[d];
        return leaf_map[flat];
    };
    const auto chunk = [&](i64 first, i64 last, double* buffer) {
        for (i64 point = first; point < last; ++point) {
            found[point] = -1;
            double local[NDIM];
            i64 cell[NDIM];
            bool inside = true;
            for (int d = 0; d < NDIM && inside; ++d) {
                double position = (points[d * stride + point] - origin[d]) / spacing[d];
                inside = position > -1.0e300 && position < 1.0e300;
                if (periodic[d] == 1) position = wrapped(position, cells[d]);
                else inside = inside && position >= 0.0 && position <= cells[d];
                if (!inside) break;
                local[d] = position;
                cell[d] = std::min((i64)position, cells[d] - 1);
            }
            if (!inside) continue;
            i64 leaf = lattice(cell);
            if (leaf >= 0) {
                found[point] = cell_patch[leaf];
            } else {
                i64 other[NDIM];
                for (int d = 0; d < NDIM; ++d)
                    other[d] = patchwork_patches::across(local[d], cell[d], cells[d],
                                                         periodic[d] == 1,
                                                         std::fabs(origin[d]) / spacing[d]);
                // across one wall first, then two, then three
                for (const int bits : {1, 2, 4, 3, 5, 6, 7}) {
                    if (bits >= corners) continue;
                    i64 crossed[NDIM];
                    bool possible = true;
                    for (int d = 0; d < NDIM; ++d) {
                        crossed[d] = (bits >> d) & 1 ? other[d] : cell[d];
                        possible = possible && crossed[d] >= 0;
                    }
                    if (possible) leaf = lattice(crossed);
                    if (leaf < 0) continue;
                    for (int d = 0; d < NDIM; ++d)
                        if ((bits >> d) & 1)
                            local[d] = patchwork_patches::plane_of(local[d], cell[d], other[d]);
                    break;
                }
                if (leaf < 0) continue;
            }
            double fraction[NDIM];
            for (int d = 0; d < NDIM; ++d)
                fraction[d] = (local[d] - cell_lower[leaf * NDIM + d]) / cell_span[leaf];
            for (int corner = 0; corner < corners; ++corner) {  // x runs fastest
                double weight = 1.0;
                for (int d = 0; d < NDIM; ++d)
                    weight *= (corner >> d) & 1 ? fraction[d] : 1.0 - fraction[d];
                buffer[cell_corners[leaf * corners + corner]] += weight * charges[point];
            }
        }
    };
    const double work = (double)count * (double)(corners + 32 * NDIM);
    scatter_private(count, num_nodes, charge, num_nodes, chunk, work);
}

}  // namespace patchwork_grid

#endif  // PATCHWORK_KERNELS_DEPOSIT_NODES_HPP
