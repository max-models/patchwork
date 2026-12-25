// patchwork/kernels/quadratic_cell.cuh: the stencil of a position along one grid
// axis for quadratic B-spline weights.
//
// Shared by the CUDA versions of the quadratic deposit and gather kernels, and
// the same arithmetic as their Pyccel versions: the nearest node c and its two
// neighbours, with the offset d = rel - c in [-1/2, 1/2] and the weights
// (1/2 - d)^2 / 2, 3/4 - d^2, (1/2 + d)^2 / 2.  On a periodic axis the `num`
// nodes cover `num` cells and a position wraps into the period; on a bounded
// axis it is clamped to [0, num - 1] and a stencil node past the edge is the
// edge node.
//
// Templated on the real type Real (double or float) of the position and weights,
// so the float instances of the kernels compute in float.

#ifndef PATCHWORK_KERNELS_QUADRATIC_CELL_CUH
#define PATCHWORK_KERNELS_QUADRATIC_CELL_CUH

#ifndef __CUDACC_RTC__  // NVRTC has no math.h: the functions are built in
#include <math.h>
#endif

__device__ __forceinline__ double patchwork_quadratic_floor(double x) { return floor(x); }
__device__ __forceinline__ float patchwork_quadratic_floor(float x) { return floorf(x); }

template <typename Real>
__device__ __forceinline__ void patchwork_quadratic_cell(
    Real rel, int num, int periodic, int* node, Real* weight
) {
    int c;
    if (periodic) {
        rel = rel - Real(num) * patchwork_quadratic_floor(rel / Real(num));
        c = (int)(rel + Real(0.5));
        node[0] = (c + num - 1) % num;
        node[1] = c % num;
        node[2] = (c + 1) % num;
    } else {
        if (rel < Real(0)) rel = Real(0);
        if (rel > Real(num - 1)) rel = Real(num - 1);
        c = (int)(rel + Real(0.5));
        node[0] = c > 0 ? c - 1 : 0;
        node[1] = c;
        node[2] = c < num - 1 ? c + 1 : num - 1;
    }
    const Real d = rel - Real(c);
    weight[0] = Real(0.5) * (Real(0.5) - d) * (Real(0.5) - d);
    weight[1] = Real(0.75) - d * d;
    weight[2] = Real(0.5) * (Real(0.5) + d) * (Real(0.5) + d);
}

#endif  // PATCHWORK_KERNELS_QUADRATIC_CELL_CUH
