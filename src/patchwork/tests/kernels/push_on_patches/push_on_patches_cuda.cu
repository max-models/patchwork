// The CUDA version of push_on_patches, one thread per marker.
#include "patchwork/kernels/patch_markers.cuh"

template <int NDIM, typename Real>
__device__ void push_marker(long long p, const Array2D<Real>& points, double charge,
                            const PatchworkMeshView<NDIM>& mesh, const Array1D<double>& field,
                            double step, const Array1D<double>& gathered,
                            const Array1D<double>& density, const Array1D<long long>& status) {
    double x[NDIM];
    for (int axis = 0; axis < NDIM; ++axis) x[axis] = (double)points(axis, p);
    PatchworkPoint<NDIM> point;
    int patch = patchwork_locate(mesh, x, point);
    if (patch == PATCHWORK_OTHER_RANK) cunumpy_atomic_add(&status(0), 1LL);
    gathered(p) = patch >= 0 ? patchwork_gather(point, field) : 0.0;
    points(0, p) = (Real)(x[0] + step * gathered(p));
    x[0] = (double)points(0, p);
    patch = patchwork_locate(mesh, x, point);
    if (patch == PATCHWORK_OTHER_RANK) cunumpy_atomic_add(&status(1), 1LL);
    if (patch >= 0) patchwork_scatter(point, charge, density);
}

template <typename Real>
__global__ void push_on_patches(
    Array2D<Real> points, Array1D<Real> charges, Array1D<double> origin,
    Array1D<double> spacing, Array1D<long long> cells, Array1D<long long> periodic,
    int map_shift, Array1D<int> patch_map, Array1D<long long> patch_base,
    Array2D<long long> patch_strides, Array1D<int> patch_shift, Array1D<double> patch_inv_span,
    Array1D<double> field, double step, Array1D<double> gathered, Array1D<double> density,
    Array1D<long long> status
) {
    const long long p = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (p >= points.shape[1]) return;
    const double charge = (double)charges(p);
    if (points.shape[0] == 1) {
        const PatchworkMeshView<1> mesh = {origin, spacing, cells, periodic, map_shift, patch_map,
                                           patch_base, patch_strides, patch_shift, patch_inv_span};
        push_marker(p, points, charge, mesh, field, step, gathered, density, status);
    } else if (points.shape[0] == 2) {
        const PatchworkMeshView<2> mesh = {origin, spacing, cells, periodic, map_shift, patch_map,
                                           patch_base, patch_strides, patch_shift, patch_inv_span};
        push_marker(p, points, charge, mesh, field, step, gathered, density, status);
    } else {
        const PatchworkMeshView<3> mesh = {origin, spacing, cells, periodic, map_shift, patch_map,
                                           patch_base, patch_strides, patch_shift, patch_inv_span};
        push_marker(p, points, charge, mesh, field, step, gathered, density, status);
    }
}
