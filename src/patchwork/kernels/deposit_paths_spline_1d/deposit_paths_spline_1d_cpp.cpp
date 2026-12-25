// The C++ version (CPU) of the deposit_paths_spline_1d kernel.
//
// Deposits charges moving along straight paths onto the 1D spline edges.

#include "patchwork/kernels/grid_paths.hpp"

template <typename S>
void deposit_paths_spline_1d(
    S* start, const int64_t* /*start_shape*/,
    S* end, const int64_t* /*end_shape*/,
    S* charges, const int64_t* charges_shape,
    double* edges, const int64_t* edges_shape,
    double lower_x, double cell_size_x, int64_t num_x, int64_t periodic_x, int64_t degree) {
    using namespace patchwork_grid;
    const Grid<1> grid({lower_x}, {cell_size_x},
                       {num_x}, {periodic_x});
    const Layout<1> layout(edges_shape, 1);
    deposit_paths_spline(grid, layout, degree, start, end, charges, charges_shape[0], edges);
}
