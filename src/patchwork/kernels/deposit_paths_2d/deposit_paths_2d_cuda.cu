// The CUDA version (GPU) of the deposit_paths_2d kernel; deposit_paths_2d_pyccel.py next
// to this file is the Pyccel version (CPU), with the same arguments. Loaded by
// patchwork.kernels.catalog: one thread per path, atomic adds.
//
// The current of charges (N,) moving from start to end (2, N), added to edges (nx, ny, 2).

#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "patchwork/kernels/linear_cell.cuh"
#include "patchwork/kernels/whitney_cell.cuh"

template <typename Real>
__global__ void deposit_paths_2d(
    Array2D<Real> start,
    Array2D<Real> end,
    Array1D<Real> charges,
    Array3D<double> edges,
    double lower_x,
    double lower_y,
    double cell_size_x,
    double cell_size_y,
    int num_x,
    int num_y,
    int periodic_x,
    int periodic_y
) {
    const long long path = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (path >= charges.shape[0]) return;
    const Real q = charges(path);
    if (q == Real(0.0)) return;
    const Real ax = (start(0, path) - Real(lower_x)) / Real(cell_size_x);
    const Real ay = (start(1, path) - Real(lower_y)) / Real(cell_size_y);
    const Real bx = (end(0, path) - Real(lower_x)) / Real(cell_size_x);
    const Real by = (end(1, path) - Real(lower_y)) / Real(cell_size_y);
    if (!(ax > -Real(1.0e300) && ax < Real(1.0e300) && ay > -Real(1.0e300) && ay < Real(1.0e300)
          && bx > -Real(1.0e300) && bx < Real(1.0e300) && by > -Real(1.0e300) && by < Real(1.0e300))) return;
    const Real dx = bx - ax;
    const Real dy = by - ay;
    Real plane_x, step_x, plane_y, step_y;
    patchwork_first_plane(ax, dx, &plane_x, &step_x);
    patchwork_first_plane(ay, dy, &plane_y, &step_y);
    Real time = Real(0.0);
    Real x0 = patchwork_clamp_to_axis(ax, num_x, periodic_x);
    Real y0 = patchwork_clamp_to_axis(ay, num_y, periodic_y);
    while (time < Real(1.0)) {
        const Real time_x = patchwork_plane_time(plane_x, ax, dx);
        const Real time_y = patchwork_plane_time(plane_y, ay, dy);
        Real following = Real(1.0);
        if (time_x < following) following = time_x;
        if (time_y < following) following = time_y;
        Real x1, y1;
        if (following < Real(1.0)) {
            x1 = patchwork_clamp_to_axis(ax + following * dx, num_x, periodic_x);
            y1 = patchwork_clamp_to_axis(ay + following * dy, num_y, periodic_y);
        } else {
            x1 = patchwork_clamp_to_axis(bx, num_x, periodic_x);
            y1 = patchwork_clamp_to_axis(by, num_y, periodic_y);
        }
        if (time_x <= following) plane_x += step_x;
        if (time_y <= following) plane_y += step_y;
        int i0, i1, j0, j1;
        Real fx, fy;
        patchwork_linear_cell(Real(0.5) * (x0 + x1), num_x, periodic_x, &i0, &i1, &fx);
        patchwork_linear_cell(Real(0.5) * (y0 + y1), num_y, periodic_y, &j0, &j1, &fy);
        const Real along_x = q * (x1 - x0);
        const Real along_y = q * (y1 - y0);
        cunumpy_atomic_add(&edges(i0, j0, 0), (double)(patchwork_edge_weight(fy, 0) * along_x) );
        cunumpy_atomic_add(&edges(i0, j1, 0), (double)(patchwork_edge_weight(fy, 1) * along_x) );
        cunumpy_atomic_add(&edges(i0, j0, 1), (double)(patchwork_edge_weight(fx, 0) * along_y) );
        cunumpy_atomic_add(&edges(i1, j0, 1), (double)(patchwork_edge_weight(fx, 1) * along_y) );
        time = following;
        x0 = x1;
        y0 = y1;
    }
}
