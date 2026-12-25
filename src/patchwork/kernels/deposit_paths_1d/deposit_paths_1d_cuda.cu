// The CUDA version (GPU) of the deposit_paths_1d kernel; deposit_paths_1d_pyccel.py next
// to this file is the Pyccel version (CPU), with the same arguments. Loaded by
// patchwork.kernels.catalog: one thread per path, atomic adds.
//
// The current of charges (N,) moving from start to end (1, N), added to edges (nx, 1).

#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "patchwork/kernels/linear_cell.cuh"
#include "patchwork/kernels/whitney_cell.cuh"

template <typename Real>
__global__ void deposit_paths_1d(
    Array2D<Real> start,
    Array2D<Real> end,
    Array1D<Real> charges,
    Array2D<double> edges,
    double lower_x,
    double cell_size_x,
    int num_x,
    int periodic_x
) {
    const long long path = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (path >= charges.shape[0]) return;
    const Real q = charges(path);
    if (q == Real(0.0)) return;
    const Real ax = (start(0, path) - Real(lower_x)) / Real(cell_size_x);
    const Real bx = (end(0, path) - Real(lower_x)) / Real(cell_size_x);
    if (!(ax > -Real(1.0e300) && ax < Real(1.0e300) && bx > -Real(1.0e300) && bx < Real(1.0e300))) return;
    const Real dx = bx - ax;
    Real plane_x, step_x;
    patchwork_first_plane(ax, dx, &plane_x, &step_x);
    Real time = Real(0.0);
    Real x0 = patchwork_clamp_to_axis(ax, num_x, periodic_x);
    while (time < Real(1.0)) {
        Real following = patchwork_plane_time(plane_x, ax, dx);
        Real x1;
        if (following < Real(1.0)) {
            x1 = patchwork_clamp_to_axis(ax + following * dx, num_x, periodic_x);
            plane_x += step_x;
        } else {
            following = Real(1.0);
            x1 = patchwork_clamp_to_axis(bx, num_x, periodic_x);
        }
        int i0, i1;
        Real fx;
        patchwork_linear_cell(Real(0.5) * (x0 + x1), num_x, periodic_x, &i0, &i1, &fx);
        cunumpy_atomic_add(&edges(i0, 0), (double)(q * (x1 - x0)) );
        time = following;
        x0 = x1;
    }
}
