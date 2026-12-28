// The C++ version (CPU) of the deposit_nodes_1d kernel.
//
// Deposits point charges on the nodes of a 1D composite mesh (cloud-in-cell); `found` gets
// the patch of each point, -1 outside or on the wall of a gap.

#include "patchwork/kernels/deposit_nodes.hpp"

extern "C" void deposit_nodes_1d(
    double* points, const int64_t* points_shape,
    double* charges, const int64_t* charges_shape,
    double* origin, const int64_t* /*origin_shape*/,
    double* spacing, const int64_t* /*spacing_shape*/,
    int64_t* cells, const int64_t* /*cells_shape*/,
    int64_t* periodic, const int64_t* /*periodic_shape*/,
    int64_t* leaf_map, const int64_t* /*leaf_map_shape*/,
    int64_t* cell_corners, const int64_t* /*cell_corners_shape*/,
    int64_t* cell_lower, const int64_t* /*cell_lower_shape*/,
    int64_t* cell_span, const int64_t* /*cell_span_shape*/,
    int64_t* cell_patch, const int64_t* /*cell_patch_shape*/,
    int64_t* found, const int64_t* /*found_shape*/,
    double* charge, const int64_t* charge_shape) {
    patchwork_grid::deposit_nodes<1>(points, points_shape[1], charges, charges_shape[0], origin,
                                     spacing, cells, periodic, leaf_map, cell_corners, cell_lower,
                                     cell_span, cell_patch, found, charge, charge_shape[0]);
}
