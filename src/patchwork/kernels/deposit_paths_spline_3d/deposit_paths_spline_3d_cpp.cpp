// The C++ version (CPU) of the deposit_paths_spline_3d kernel.
//
// Deposits charges moving along straight paths onto the 3D spline edges.

#include "patchwork/kernels/grid_paths.hpp"

template <typename S>
void deposit_paths_spline_3d(
    S* start, const int64_t* /*start_shape*/,
    S* end, const int64_t* /*end_shape*/,
    S* charges, const int64_t* charges_shape,
    double* edges, const int64_t* edges_shape,
    double lower_x, double lower_y, double lower_z, double cell_size_x, double cell_size_y,
    double cell_size_z, int64_t num_x, int64_t num_y, int64_t num_z, int64_t periodic_x,
    int64_t periodic_y, int64_t periodic_z, int64_t degree) {
    using namespace patchwork_grid;
    const Grid<3> grid({lower_x, lower_y, lower_z}, {cell_size_x, cell_size_y, cell_size_z},
                       {num_x, num_y, num_z}, {periodic_x, periodic_y, periodic_z});
    const Layout<3> layout(edges_shape, 3);
    deposit_paths_spline(grid, layout, degree, start, end, charges, charges_shape[0], edges);
}
