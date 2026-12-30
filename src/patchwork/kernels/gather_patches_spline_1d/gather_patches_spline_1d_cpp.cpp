// The C++ version (CPU) of the gather_patches_spline_1d kernel.
//
// The transpose of scatter_patches_spline_1d: gathers the flat blocks
// of many patches at the markers with the B-spline stencil of degree 2 or 3,
// folded at the block's edge nodes.

#include <cstdint>

#include "patchwork/kernels/patch_splines.hpp"

template <typename Real>
void gather_patches_spline_1d(
    Real* positions, const int64_t* positions_shape,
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
    double* result, const int64_t* result_shape,
    int64_t* status, const int64_t* status_shape) {
    (void)origin_shape; (void)spacing_shape; (void)cells_shape; (void)periodic_shape;
    (void)patch_map_shape; (void)patch_base_shape; (void)patch_strides_shape;
    (void)patch_shift_shape; (void)patch_inv_span_shape; (void)patch_first_shape;
    (void)patch_count_shape; (void)field_shape; (void)status_shape;
    const int64_t n = result_shape[0], stride = positions_shape[1];
    switch (degree) {
        case 2:
            patchwork_patches::gather_patches_spline_impl<Real, 1, 2>(
                n, stride, positions, origin, spacing, cells, periodic, map_shift,
                patch_map, patch_base, patch_strides, patch_shift, patch_inv_span,
                patch_first, patch_count, field, result, status);
            break;
        case 3:
            patchwork_patches::gather_patches_spline_impl<Real, 1, 3>(
                n, stride, positions, origin, spacing, cells, periodic, map_shift,
                patch_map, patch_base, patch_strides, patch_shift, patch_inv_span,
                patch_first, patch_count, field, result, status);
            break;
    }
}
