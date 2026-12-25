// The C++ version (CPU) of the deposit_paths_spline_2d kernel.
//
// Deposits charges moving along straight paths onto the 2D spline edges.

#include "patchwork/kernels/grid_paths.hpp"

template <typename S>
void deposit_paths_spline_2d(
    S* start, const int64_t* /*start_shape*/,
    S* end, const int64_t* /*end_shape*/,
    S* charges, const int64_t* charges_shape,
    double* edges, const int64_t* edges_shape,
    double lower_x, double lower_y, double cell_size_x, double cell_size_y, int64_t num_x,
    int64_t num_y, int64_t periodic_x, int64_t periodic_y, int64_t degree) {
    using namespace patchwork_grid;
    const Grid<2> grid({lower_x, lower_y}, {cell_size_x, cell_size_y},
                       {num_x, num_y}, {periodic_x, periodic_y});
    const Layout<2> layout(edges_shape, 2);
    deposit_paths_spline(grid, layout, degree, start, end, charges, charges_shape[0], edges);
}
