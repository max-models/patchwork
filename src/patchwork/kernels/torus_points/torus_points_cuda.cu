// The CUDA version (GPU) of the torus_points kernel; one thread per point.

#include <cunumpy/array_view.cuh>

#include "patchwork/maps/torus.hpp"

extern "C" __global__ void torus_points(
    Array2D<double> points,
    Array2D<double> values,
    long long to_plane
) {
    const long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (i >= points.shape[1]) return;
    double first, second;
    if (to_plane) {
        patchwork_torus::unbend(points(0, i), points(1, i), &first, &second);
        values(0, i) = first;
        values(1, i) = points(2, i);
        values(2, i) = second;
    } else {
        patchwork_torus::bend(points(0, i), points(2, i), &first, &second);
        values(0, i) = first;
        values(1, i) = second;
        values(2, i) = points(1, i);
    }
}
