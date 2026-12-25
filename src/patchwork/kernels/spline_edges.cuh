// patchwork/kernels/spline_edges.cuh: the edge stencil, the path cuts and the Gauss
// rules of the spline edge kernels (gather_edges_spline_*, deposit_paths_spline_*).
//
// The same arithmetic as spline_edges_pyccel.py: the `degree` edges along an axis
// around a clamped position, with weights B_{p-1}(rel - k - 1/2) (bounded: edges
// 0 .. num - 2, one past them does not exist; periodic: wrapped), the sorted cut
// parameters of a path at knot planes and walls, and Gauss-Legendre rules on [0, 1].
//
// Templated on Real (double or float): the float instances of the kernels compute
// the cuts, stencils and weights in float.

#ifndef PATCHWORK_KERNELS_SPLINE_EDGES_CUH
#define PATCHWORK_KERNELS_SPLINE_EDGES_CUH

#ifndef __CUDACC_RTC__  // NVRTC has no math.h: the functions are built in
#include <math.h>
#endif
#include "patchwork/kernels/spline_cell.cuh"

#define PATCHWORK_SPLINE_MAX_CUTS 32

__device__ __forceinline__ double patchwork_edge_floor(double x) { return floor(x); }
__device__ __forceinline__ float patchwork_edge_floor(float x) { return floorf(x); }

template <typename Real>
__device__ __forceinline__ int patchwork_floor_int(Real x) {
    int whole = (int)x;
    if (x < Real(whole)) whole -= 1;
    return whole;
}

template <typename Real>
__device__ __forceinline__ void patchwork_along_stencil(
    Real rel, int num, int periodic, int degree, int* edge, Real* weight, int* exists
) {
    if (periodic == 2) {  // a clamped axis: the rescaled clamped B-splines
        patchwork_clamped_cell(rel, num, degree, 1, edge, weight);
        for (int a = 0; a < degree; ++a) exists[a] = 1;
        return;
    }
    const int lower = degree - 1;
    if (periodic == 1 && !(rel >= Real(0) && rel < Real(num)))
        rel = rel - Real(num) * patchwork_edge_floor(rel / Real(num));
    const Real shifted = rel - Real(0.5);
    int middle;
    if (lower % 2 == 0) {
        middle = patchwork_floor_int(shifted + Real(0.5));
        if (periodic == 0 && middle > num - 2) middle = num - 2;
    } else {
        middle = patchwork_floor_int(shifted);
    }
    const Real d = shifted - Real(middle);
    if (lower == 0) {
        weight[0] = Real(1);
    } else if (lower == 1) {
        weight[0] = Real(1) - d;
        weight[1] = d;
    } else {
        weight[0] = Real(0.5) * (Real(0.5) - d) * (Real(0.5) - d);
        weight[1] = Real(0.75) - d * d;
        weight[2] = Real(0.5) * (Real(0.5) + d) * (Real(0.5) + d);
    }
    const int first = middle - lower / 2;
    for (int a = 0; a < degree; ++a) {
        const int k = first + a;
        if (periodic == 1) {
            edge[a] = (k + 2 * num) % num;
            exists[a] = 1;
        } else if (k < 0 || k > num - 2) {
            edge[a] = 0;
            exists[a] = 0;
        } else {
            edge[a] = k;
            exists[a] = 1;
        }
    }
}

template <typename Real>
__device__ __forceinline__ void patchwork_gauss_rule(int count, Real* point, Real* weight) {
    if (count == 1) {
        point[0] = Real(0.5); weight[0] = Real(1);
    } else if (count == 2) {
        point[0] = Real(0.21132486540518713); point[1] = Real(0.7886751345948129);
        weight[0] = Real(0.5); weight[1] = Real(0.5);
    } else if (count == 3) {
        point[0] = Real(0.1127016653792583); point[1] = Real(0.5);
        point[2] = Real(0.8872983346207417);
        weight[0] = Real(0.2777777777777778); weight[1] = Real(0.4444444444444444);
        weight[2] = Real(0.2777777777777778);
    } else if (count == 4) {
        point[0] = Real(0.06943184420297371); point[1] = Real(0.33000947820757187);
        point[2] = Real(0.6699905217924281); point[3] = Real(0.9305681557970262);
        weight[0] = Real(0.17392742256872692); weight[1] = Real(0.3260725774312731);
        weight[2] = Real(0.3260725774312731); weight[3] = Real(0.17392742256872692);
    } else {
        point[0] = Real(0.04691007703066802); point[1] = Real(0.23076534494715845);
        point[2] = Real(0.5); point[3] = Real(0.7692346550528415);
        point[4] = Real(0.9530899229693319);
        weight[0] = Real(0.11846344252809454); weight[1] = Real(0.2393143352496832);
        weight[2] = Real(0.28444444444444444); weight[3] = Real(0.2393143352496832);
        weight[4] = Real(0.11846344252809454);
    }
}

template <typename Real>
__device__ __forceinline__ int patchwork_path_cuts(
    const Real* r0, const Real* r1, int ndim, Real shift, const int* num,
    const int* periodic, Real* cuts
) {
    int count = 1;
    cuts[0] = Real(0);
    for (int d = 0; d < ndim; ++d) {
        const Real delta = r1[d] - r0[d];
        if (delta == Real(0)) continue;
        const Real low = delta > Real(0) ? r0[d] : r1[d];
        const Real high = delta > Real(0) ? r1[d] : r0[d];
        const Real offset = periodic[d] == 2 ? Real(0) : shift;  // clamped knots: the nodes
        Real plane = Real(patchwork_floor_int(low - offset)) + Real(1) + offset;
        while (plane < high) {
            const Real t = (plane - r0[d]) / delta;
            if (t > Real(0) && t < Real(1)) cuts[count++] = t;
            plane += Real(1);
        }
        if (periodic[d] != 1) {
            Real t = (Real(0) - r0[d]) / delta;
            if (t > Real(0) && t < Real(1)) cuts[count++] = t;
            t = (Real(num[d] - 1) - r0[d]) / delta;
            if (t > Real(0) && t < Real(1)) cuts[count++] = t;
        }
    }
    cuts[count++] = Real(1);
    for (int i = 2; i < count - 1; ++i) {
        const Real value = cuts[i];
        int j = i - 1;
        while (j > 0 && cuts[j] > value) {
            cuts[j + 1] = cuts[j];
            --j;
        }
        cuts[j + 1] = value;
    }
    return count;
}

// 1 where component `component` of a `form`-form is staggered along `axis`.
__device__ __forceinline__ int patchwork_staggered(int form, int ndim, int component, int axis) {
    if (form == ndim) return 1;
    if (form == 1) return axis == component ? 1 : 0;
    if (form == 2 && ndim == 3) return axis == component ? 0 : 1;
    return 0;
}

#endif  // PATCHWORK_KERNELS_SPLINE_EDGES_CUH
