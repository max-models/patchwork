// patchwork/kernels/spline_cell.cuh: the stencil of a position along one grid
// axis for B-spline weights of degree 0 to 3.
//
// Shared by the CUDA versions of the spline deposit and gather kernels, and the
// same arithmetic as their Pyccel versions (spline_cell_pyccel.py): the stencil of
// an even degree is centred on the nearest node, the one of an odd degree on the
// cell holding the position.  On a periodic axis the `num` nodes cover `num`
// cells and a position wraps into the period; on a bounded axis it is clamped
// to [0, num - 1] and a stencil node past the edge is the edge node.
//
// Templated on Real (double or float): the float instances of the kernels compute
// the stencil and weights in float.

#ifndef PATCHWORK_KERNELS_SPLINE_CELL_CUH
#define PATCHWORK_KERNELS_SPLINE_CELL_CUH

#ifndef __CUDACC_RTC__  // NVRTC has no math.h: the functions are built in
#include <math.h>
#endif

// The most nodes of a stencil along one axis (degree 3).
#define PATCHWORK_SPLINE_MAX_NODES 4

__device__ __forceinline__ double patchwork_spline_floor(double x) { return floor(x); }
__device__ __forceinline__ float patchwork_spline_floor(float x) { return floorf(x); }

// The clamped B-spline stencil of `rel` (in cells) on an axis of `num` nodes: knots
// on the nodes, the end ones repeated `degree + 1` times. With `staggered` 0 the
// `degree + 1` B-splines of degree `degree` of the cell; with 1 the `degree`
// rescaled ones D_i = p / (t_(i+p) - t_i) B_(i,p-1), indexed i - 1. Cox-de Boor.
template <typename Real>
__device__ __forceinline__ void patchwork_clamped_cell(
    Real rel, int num, int degree, int staggered, int* node, Real* weight
) {
    Real left[4], right[4];
    Real r = rel;
    if (r < Real(0)) r = Real(0);
    if (r > Real(num - 1)) r = Real(num - 1);
    int cell = (int)r;
    if (cell > num - 2) cell = num - 2;
    const int span = cell + degree;
    const int order = degree - staggered;
    weight[0] = Real(1);
    for (int k = 1; k <= order; ++k) {
        int low = span + 1 - k - degree;
        int high = span + k - degree;
        if (low < 0) low = 0;
        if (high > num - 1) high = num - 1;
        left[k] = r - Real(low);
        right[k] = Real(high) - r;
        Real saved = Real(0);
        for (int m = 0; m < k; ++m) {
            const Real temp = weight[m] / (right[m + 1] + left[k - m]);
            weight[m] = saved + right[m + 1] * temp;
            saved = left[k - m] * temp;
        }
        weight[k] = saved;
    }
    for (int m = 0; m <= order; ++m) {
        node[m] = cell + m;
        if (staggered) {
            const int i = cell + 1 + m;
            int low = i - degree;
            int high = i;
            if (low < 0) low = 0;
            if (high > num - 1) high = num - 1;
            weight[m] = weight[m] * Real(degree) / Real(high - low);
        }
    }
}

template <typename Real>
__device__ __forceinline__ void patchwork_spline_cell(
    Real rel, int num, int periodic, int degree, int* node, Real* weight
) {
    if (periodic == 2) {  // a clamped axis
        patchwork_clamped_cell(rel, num, degree, 0, node, weight);
        return;
    }
    if (periodic == 1) {
        if (!(rel >= Real(0) && rel < Real(num)))
            rel = rel - Real(num) * patchwork_spline_floor(rel / Real(num));
    } else {
        if (rel < Real(0)) rel = Real(0);
        if (rel > Real(num - 1)) rel = Real(num - 1);
    }
    const int middle = degree % 2 == 0 ? (int)(rel + Real(0.5)) : (int)rel;
    const Real d = rel - Real(middle);
    if (degree == 0) {
        weight[0] = Real(1);
    } else if (degree == 1) {
        weight[0] = Real(1) - d;
        weight[1] = d;
    } else if (degree == 2) {
        weight[0] = Real(0.5) * (Real(0.5) - d) * (Real(0.5) - d);
        weight[1] = Real(0.75) - d * d;
        weight[2] = Real(0.5) * (Real(0.5) + d) * (Real(0.5) + d);
    } else {
        const Real complement = Real(1) - d;
        const Real square = d * d;
        const Real cube = square * d;
        weight[0] = complement * complement * complement / Real(6);
        weight[1] = (Real(3) * cube - Real(6) * square + Real(4)) / Real(6);
        weight[2] = (-Real(3) * cube + Real(3) * square + Real(3) * d + Real(1)) / Real(6);
        weight[3] = cube / Real(6);
    }
    const int first = middle - degree / 2;
    for (int a = 0; a <= degree; ++a) {
        int k = first + a;
        if (periodic == 1) {
            k = (k + num) % num;
        } else {
            if (k < 0) k = 0;
            if (k > num - 1) k = num - 1;
        }
        node[a] = k;
    }
}

#endif  // PATCHWORK_KERNELS_SPLINE_CELL_CUH
