// The C++ version (CPU) of the gather_edges_2d kernel.
//
// Evaluates the field of the line integrals on the lowest-order 2D edges at the markers.

#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void gather_edges_2d(
    S* positions, const int64_t* positions_shape,
    double* edges, const int64_t* edges_shape,
    S* result, const int64_t* /*result_shape*/,
    double lower_x, double lower_y, double cell_size_x, double cell_size_y, int64_t num_x,
    int64_t num_y, int64_t periodic_x, int64_t periodic_y) {
    using namespace patchwork_grid;
    const Grid<2> grid({lower_x, lower_y}, {cell_size_x, cell_size_y},
                       {num_x, num_y}, {periodic_x, periodic_y});
    const Layout<2> layout(edges_shape, 2);
    gather_edges(grid, layout, positions, positions_shape[1], edges, result);
}
