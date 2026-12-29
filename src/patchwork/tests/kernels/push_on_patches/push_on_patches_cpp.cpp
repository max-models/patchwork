// Gathers a field at each marker, moves the marker by it along x and deposits its charge.
#include "patchwork/kernels/patch_markers.hpp"

namespace {

using namespace patchwork_patches;

template <int NDIM, typename Real>
void push(i64 count, Real* points, const Real* charges, const MeshView<NDIM>& mesh,
          const double* field, double step, double* gathered, double* density, i64* status) {
    for (i64 p = 0; p < count; ++p) {
        double x[NDIM];
        for (int axis = 0; axis < NDIM; ++axis) x[axis] = (double)points[axis * count + p];
        PatchPoint<NDIM> point;
        i64 patch = locate(mesh, x, point);
        status[0] += patch == OTHER_RANK;
        gathered[p] = patch >= 0 ? gather(point, field) : 0.0;
        points[p] = (Real)(x[0] + step * gathered[p]);
        x[0] = (double)points[p];
        patch = locate(mesh, x, point);
        status[1] += patch == OTHER_RANK;
        if (patch >= 0) scatter(point, (double)charges[p], density);
    }
}

}  // namespace

template <typename S>
void push_on_patches(S* points, const int64_t* points_shape, S* charges, const int64_t*,
                     double* origin, const int64_t*, double* spacing, const int64_t*,
                     int64_t* cells, const int64_t*, int64_t* periodic, const int64_t*,
                     int64_t map_shift, int32_t* patch_map, const int64_t*,
                     int64_t* patch_base, const int64_t*, int64_t* patch_strides,
                     const int64_t*, int32_t* patch_shift, const int64_t*,
                     double* patch_inv_span, const int64_t*, double* field, const int64_t*,
                     double step, double* gathered, const int64_t*, double* density,
                     const int64_t*, int64_t* status, const int64_t*) {
    const auto run = [&](auto mesh) {
        push(points_shape[1], points, charges, mesh, field, step, gathered, density, status);
    };
    if (points_shape[0] == 1)
        run(MeshView<1>(origin, spacing, cells, periodic, map_shift, patch_map, patch_base,
                        patch_strides, patch_shift, patch_inv_span));
    else if (points_shape[0] == 2)
        run(MeshView<2>(origin, spacing, cells, periodic, map_shift, patch_map, patch_base,
                        patch_strides, patch_shift, patch_inv_span));
    else
        run(MeshView<3>(origin, spacing, cells, periodic, map_shift, patch_map, patch_base,
                        patch_strides, patch_shift, patch_inv_span));
}
