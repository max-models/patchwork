// The CUDA version (GPU) of the core_disc_map kernel: one thread per point.

#include <cunumpy/array_view.cuh>

#include "patchwork/maps/core_disc.hpp"

extern "C" __global__ void core_disc_map(
    Array2D<double> positions,
    Array2D<double> values,
    Array2D<double> jacobian,
    double core,
    double half_side,
    double radius) {
    const long long marker = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (marker >= positions.shape[1]) return;
    const patchwork_core_disc::Geometry geometry(core, half_side, radius);
    double value[2], jac[4];
    patchwork_core_disc::evaluate(
        geometry, positions(0, marker), positions(1, marker),
        &value[0], &value[1], jac);
    values(0, marker) = value[0];
    values(1, marker) = value[1];
    for (int k = 0; k < 4; ++k) jacobian(k, marker) = jac[k];
}
