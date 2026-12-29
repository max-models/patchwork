// patchwork/kernels/patch_markers.cuh: one marker on the patches, its patch and cell, the linear
// gather there and its deposit, for the CUDA kernels.
//
// The CUDA version of patch_markers.hpp. `PatchworkMeshView<NDIM>` is filled in braces with the
// arguments that `AMRHierarchy.kernel_arguments` gives, in their order. The arithmetic is double.

#ifndef PATCHWORK_KERNELS_PATCH_MARKERS_CUH
#define PATCHWORK_KERNELS_PATCH_MARKERS_CUH

#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "patchwork/kernels/patch_cell.cuh"

// What patchwork_locate returns instead of a patch: no patch holds the marker, or another rank.
#define PATCHWORK_NO_PATCH (-1)
#define PATCHWORK_OTHER_RANK (-2)

// The patches of this rank; see MeshView in patch_markers.hpp for the arrays.
template <int NDIM>
struct PatchworkMeshView {
    Array1D<double> origin, spacing;
    Array1D<long long> cells, periodic;
    int map_shift;
    Array1D<int> patch_map;
    Array1D<long long> patch_base;
    Array2D<long long> patch_strides;
    Array1D<int> patch_shift;
    Array1D<double> patch_inv_span;

    __device__ __forceinline__ int at(const long long* cell) const {
        long long block = cell[0] >> map_shift;
        for (int axis = 1; axis < NDIM; ++axis)
            block = block * (cells(axis) >> map_shift) + (cell[axis] >> map_shift);
        return patch_map(block);
    }
};

// Where a marker is: the flat index of the lower node of its cell, the distance to the next node
// along each axis, and the place in the cell, 0 to 1.
template <int NDIM>
struct PatchworkPoint {
    long long base, strides[NDIM];
    double fraction[NDIM];
};

// The patch across the wall of a gap for a marker on that wall, or none; moves the marker there.
template <int NDIM>
__device__ int patchwork_cross_wall(
    const PatchworkMeshView<NDIM>& mesh, double* local, long long* cell, double* part
) {
    long long other[NDIM];
    for (int axis = 0; axis < NDIM; ++axis)
        other[axis] = patch_across(local[axis], cell[axis], mesh.cells(axis),
                                   mesh.periodic(axis) == 1, mesh.origin(axis),
                                   mesh.spacing(axis));
    const int order[7] = {1, 2, 4, 3, 5, 6, 7};
    for (int step = 0; step < 7; ++step) {
        const int bits = order[step];
        if (bits >> NDIM) continue;
        bool valid = true;
        long long crossed[NDIM];
        for (int axis = 0; axis < NDIM; ++axis) {
            crossed[axis] = (bits >> axis) & 1 ? other[axis] : cell[axis];
            valid = valid && crossed[axis] >= 0;
        }
        if (!valid) continue;
        const int patch = mesh.at(crossed);
        if (patch < 0) continue;
        for (int axis = 0; axis < NDIM; ++axis)
            if ((bits >> axis) & 1) {
                local[axis] = patch_plane(local[axis], cell[axis], other[axis]);
                cell[axis] = other[axis];
                part[axis] = local[axis] - (double)cell[axis];
            }
        return patch;
    }
    return PATCHWORK_NO_PATCH;
}

// The local patch of the marker at `x`, and `point` in it; PATCHWORK_NO_PATCH or
// PATCHWORK_OTHER_RANK where `locate` of patch_markers.hpp gives them.
template <int NDIM>
__device__ __forceinline__ int patchwork_locate(
    const PatchworkMeshView<NDIM>& mesh, const double* x, PatchworkPoint<NDIM>& point,
    double reach = 1.0e300
) {
    double local[NDIM], part[NDIM];
    long long cell[NDIM];
    for (int axis = 0; axis < NDIM; ++axis)
        if (!patch_place(x[axis], mesh.origin(axis), mesh.origin(NDIM + axis),
                         mesh.spacing(axis), mesh.spacing(NDIM + axis), mesh.cells(axis),
                         mesh.periodic(axis) == 1, reach, local[axis], cell[axis], part[axis]))
            return PATCHWORK_NO_PATCH;
    int patch = mesh.at(cell);
    if (patch < 0) {
        if (patch == PATCHWORK_OTHER_RANK) return patch;
        patch = patchwork_cross_wall(mesh, local, cell, part);
        if (patch < 0) return PATCHWORK_NO_PATCH;
    }
    const int shift = mesh.patch_shift(patch);
    const double inverse = mesh.patch_inv_span(patch);
    point.base = mesh.patch_base(patch);
    for (int axis = 0; axis < NDIM; ++axis) {
        const long long node = cell[axis] >> shift;
        point.strides[axis] = axis == NDIM - 1 ? 1 : mesh.patch_strides(patch, axis);
        point.base += node * point.strides[axis];
        point.fraction[axis] = patch_fraction(part[axis], cell[axis], node, shift, inverse);
    }
    return patch;
}

// The weight of a corner of the cell, and its flat index; bit `axis` is set on the upper side.
template <int NDIM>
__device__ __forceinline__ double patchwork_corner(
    const PatchworkPoint<NDIM>& point, int corner, long long& node
) {
    double weight = 1.0;
    node = point.base;
    for (int axis = 0; axis < NDIM; ++axis) {
        const bool upper = (corner >> axis) & 1;
        weight *= upper ? point.fraction[axis] : 1.0 - point.fraction[axis];
        if (upper) node += point.strides[axis];
    }
    return weight;
}

// The linear interpolation of the flat node field at a point.
template <int NDIM>
__device__ __forceinline__ double patchwork_gather(
    const PatchworkPoint<NDIM>& point, const Array1D<double>& field
) {
    double total = 0.0;
    for (int corner = 0; corner < 1 << NDIM; ++corner) {
        long long node;
        const double weight = patchwork_corner(point, corner, node);
        total += weight * field(node);
    }
    return total;
}

// Adds `value` at a point to the nodes of the flat field, atomically.
template <int NDIM>
__device__ __forceinline__ void patchwork_scatter(
    const PatchworkPoint<NDIM>& point, double value, const Array1D<double>& field
) {
    for (int corner = 0; corner < 1 << NDIM; ++corner) {
        long long node;
        const double weight = patchwork_corner(point, corner, node);
        cunumpy_atomic_add(&field(node), weight * value);
    }
}

#endif  // PATCHWORK_KERNELS_PATCH_MARKERS_CUH
