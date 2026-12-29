// patchwork/kernels/whitney_cell.cuh: the weights of the lowest-order edge (Whitney)
// functions of a cell, and the steps of a path through the grid.
//
// The CUDA version of whitney_cell_pyccel.py (Pyccel) and whitney_cell.py (NumPy), with
// the same arithmetic. Shared by the CUDA versions of the edge gather and path deposit
// kernels, by other packages' kernels (picnic's implicit movers) and, through
// whitney_cell.hpp, by the C++ ones.
//
// Templated on Real (double or float): the float instances of the kernels compute the
// weights and path steps in float.

#ifndef PATCHWORK_KERNELS_WHITNEY_CELL_CUH
#define PATCHWORK_KERNELS_WHITNEY_CELL_CUH

#ifndef __CUDACC_RTC__  // NVRTC has no math.h: the functions are built in
#include <math.h>
#endif

__device__ __forceinline__ double patchwork_whitney_floor(double x) { return floor(x); }
__device__ __forceinline__ float patchwork_whitney_floor(float x) { return floorf(x); }
__device__ __forceinline__ double patchwork_whitney_ceil(double x) { return ceil(x); }
__device__ __forceinline__ float patchwork_whitney_ceil(float x) { return ceilf(x); }

// The linear weight of the lower (upper 0) or upper (1) edge at fraction.
template <typename Real>
__device__ __forceinline__ Real patchwork_edge_weight(Real fraction, int upper) {
    return upper ? fraction : Real(1) - fraction;
}

// The average of a 3D edge's bilinear weight over a straight piece whose midpoint is at
// fraction_u, fraction_w across the cell and whose lengths along the two other axes are
// delta_u, delta_w (in cells): the midpoint's weight plus or minus delta_u delta_w / 12.
template <typename Real>
__device__ __forceinline__ Real patchwork_edge_path_weight(
    Real fraction_u, Real fraction_w, Real delta_u, Real delta_w,
    int upper_u, int upper_w
) {
    const Real cross = delta_u * delta_w / Real(12);
    return patchwork_edge_weight(fraction_u, upper_u) * patchwork_edge_weight(fraction_w, upper_w)
           + (upper_u == upper_w ? cross : -cross);
}

// rel on a bounded axis clamped to [0, num - 1]; unchanged if periodic.
template <typename Real>
__device__ __forceinline__ Real patchwork_clamp_to_axis(Real rel, int num, int periodic) {
    if (periodic) return rel;
    if (rel < Real(0)) return Real(0);
    if (rel > Real(num - 1)) return Real(num - 1);
    return rel;
}

// The time at which rel + t delta reaches plane; 2 (never within the path) for delta 0.
template <typename Real>
__device__ __forceinline__ Real patchwork_plane_time(Real plane, Real rel, Real delta) {
    return delta != Real(0) ? (plane - rel) / delta : Real(2);
}

// The first grid line a coordinate at rel moving by delta reaches, and the step to the
// one after it.
template <typename Real>
__device__ __forceinline__ void patchwork_first_plane(
    Real rel, Real delta, Real* plane, Real* step
) {
    if (delta < Real(0)) {
        *plane = patchwork_whitney_ceil(rel) - Real(1);
        *step = Real(-1);
    } else {
        *plane = patchwork_whitney_floor(rel) + Real(1);
        *step = Real(1);
    }
}

#endif  // PATCHWORK_KERNELS_WHITNEY_CELL_CUH
