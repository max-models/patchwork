// patchwork/kernels/linear_cell.cuh: the cell of a position along one grid axis.
//
// Shared by the CUDA versions of the deposit and gather kernels, and the same
// arithmetic as their Pyccel versions: on a periodic axis the `num` nodes
// cover `num` cells and the last node neighbours the first; on a bounded axis
// positions are clamped to the first and last cell.  The fraction (the weight
// of the right node) is clamped to [0, 1].

#ifndef PATCHWORK_KERNELS_LINEAR_CELL_CUH
#define PATCHWORK_KERNELS_LINEAR_CELL_CUH

__device__ __forceinline__ void patchwork_linear_cell(
    double rel, int num, int periodic, int* left, int* right, double* fraction
) {
    int l;
    if (periodic) {
        rel = rel - num * floor(rel / num);
        l = (int)rel;
        if (l > num - 1) l = num - 1;  // round-off can wrap rel to num
        if (l < 0) l = 0;  // the cell of a NaN is 0 on a GPU, INT_MIN on a CPU (emulation)
        *right = (l + 1) % num;
    } else {
        l = rel >= 0.0 ? (int)rel : -1;
        if (l < 0) l = 0;
        if (l > num - 2) l = num - 2;
        *right = l + 1;
    }
    *left = l;
    double f = rel - l;
    if (f < 0.0) f = 0.0;
    if (f > 1.0) f = 1.0;
    *fraction = f;
}

// The same in float, for float32 markers.
__device__ __forceinline__ void patchwork_linear_cell(
    float rel, int num, int periodic, int* left, int* right, float* fraction
) {
    int l;
    if (periodic) {
        rel = rel - num * floorf(rel / num);
        l = (int)rel;
        if (l > num - 1) l = num - 1;  // round-off can wrap rel to num
        if (l < 0) l = 0;  // the cell of a NaN is 0 on a GPU, INT_MIN on a CPU (emulation)
        *right = (l + 1) % num;
    } else {
        l = rel >= 0.0f ? (int)rel : -1;
        if (l < 0) l = 0;
        if (l > num - 2) l = num - 2;
        *right = l + 1;
    }
    *left = l;
    float f = rel - l;
    if (f < 0.0f) f = 0.0f;
    if (f > 1.0f) f = 1.0f;
    *fraction = f;
}

// The cell of a bounded axis without a clamp of the fraction, for kernels of other packages
// (beamtracer's tracers): a position beyond an end is in the end cell with a fraction below 0
// or above 1, so a linear interpolation continues the field of that cell. Real is double or float.
template <typename Real>
__device__ __forceinline__ void patchwork_open_cell(Real rel, int num, int* left, Real* fraction) {
    int l = rel >= Real(0) ? (int)rel : 0;
    if (l < 0) l = 0;  // a position too far for an int is INT_MIN on a CPU (emulation)
    if (l > num - 2) l = num - 2;
    *left = l;
    *fraction = rel - l;
}

#endif  // PATCHWORK_KERNELS_LINEAR_CELL_CUH
