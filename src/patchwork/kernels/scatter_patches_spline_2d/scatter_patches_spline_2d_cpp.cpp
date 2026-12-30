// The C++ version (CPU) of the scatter_patches_spline_2d kernel.
//
// Adds the markers' values to the flat blocks of many patches with the B-spline
// stencil of degree 2 or 3, folded at the block's edge nodes. The gradient of the
// linear version (scatter_patches_2d) is the same placement and owner check.

#include <cstdint>

#include "patchwork/kernels/patch_splines.hpp"

template <typename Real>
void scatter_patches_spline_2d(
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
    int64_t* patch_first, const int64_t* patch_first_shape,
    int64_t* patch_count, const int64_t* patch_count_shape,
    int64_t degree,
    double* field, const int64_t* field_shape,
    int64_t* status, const int64_t* status_shape) {
    (void)origin_shape; (void)spacing_shape; (void)cells_shape; (void)periodic_shape;
    (void)patch_map_shape; (void)patch_base_shape; (void)patch_strides_shape;
    (void)patch_shift_shape; (void)patch_inv_span_shape; (void)patch_first_shape;
    (void)patch_count_shape; (void)status_shape;
    const int64_t n = values_shape[0], stride = positions_shape[1];
    const int64_t nodes = field_shape[0];
    switch (degree) {
        case 2:
            patchwork_patches::scatter_patches_spline_impl<Real, 2, 2>(
                n, stride, positions, values, origin, spacing, cells, periodic,
                map_shift, patch_map, patch_base, patch_strides, patch_shift,
                patch_inv_span, patch_first, patch_count, nodes, field, status);
            break;
        case 3:
            patchwork_patches::scatter_patches_spline_impl<Real, 2, 3>(
                n, stride, positions, values, origin, spacing, cells, periodic,
                map_shift, patch_map, patch_base, patch_strides, patch_shift,
                patch_inv_span, patch_first, patch_count, nodes, field, status);
            break;
    }
}
