// patchwork/kernels/line_cell.cuh: the cell of a position on a line of sorted nodes.
//
// The CUDA version of line_cell_pyccel.py (Pyccel) and line_cell.py (NumPy), with the
// same arithmetic. points are the cell boundaries, buckets and inverse_bucket the table
// of patchwork.LineGrid. In double also for float32 markers: a cell may be smaller than
// the spacing of float numbers at its position, and the table is exact only for the
// arithmetic it was built with.

#ifndef PATCHWORK_KERNELS_LINE_CELL_CUH
#define PATCHWORK_KERNELS_LINE_CELL_CUH

#include "cunumpy/array_view.cuh"

#ifndef __CUDACC_RTC__  // NVRTC has no math.h: the functions are built in
#include <math.h>
#endif

// The cell of x and the weight of its right node (clamped to [0, 1], NaN for a NaN x),
// and the number of whole periods x was away from a periodic line (0 if bounded).
__device__ __forceinline__ void patchwork_line_cell(
    double x, const Array1D<double>& points, const Array1D<int>& buckets,
    double inverse_bucket, int periodic, int* cell, double* fraction, double* turns
) {
    const double lower = points(0), upper = points(points.shape[0] - 1);
    *turns = 0.0;
    if (periodic && !(x >= lower && x < upper)) {
        *turns = floor((x - lower) / (upper - lower));
        x = x - (upper - lower) * *turns;
    }
    const int last = (int)buckets.shape[0] - 2;
    const double scaled = (x - lower) * inverse_bucket;
    // compared before the conversion: an int of a huge number or a NaN is undefined
    int bucket = 0;
    if (scaled >= last) bucket = last;
    else if (scaled > 0.0) bucket = (int)scaled;
    int low = buckets(bucket), high = buckets(bucket + 1);
    while (low < high) {
        const int middle = (low + high + 1) / 2;
        if (x >= points(middle)) low = middle;
        else high = middle - 1;
    }
    *cell = low;
    const double left = points(low), right = points(low + 1);
    *fraction = x < left ? 0.0 : (x > right ? 1.0 : (x - left) / (right - left));
}

#endif  // PATCHWORK_KERNELS_LINE_CELL_CUH
