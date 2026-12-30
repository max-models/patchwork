// The CUDA version (GPU) of the map_points kernel; one thread per point.

#include <cunumpy/array_view.cuh>

#include "patchwork/maps/formulas.hpp"

extern "C" __global__ void map_points(
    Array2D<double> positions,
    Array2D<double> values,
    Array1D<double> parameters,
    long long kind,
    long long shaped
) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= positions.shape[1]) return;
    const patchwork_formulas::Formula formula((int)kind, shaped != 0, &parameters(0));
    double x, y;
    formula.point(positions(0, marker), positions(1, marker), &x, &y);
    values(0, marker) = x;
    values(1, marker) = y;
}
