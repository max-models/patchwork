// The C++ version (CPU) of the gather_edges_spline_1d kernel.
//
// Evaluates the field of the line integrals on the 1D spline edges at the markers.

#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void gather_edges_spline_1d(
    S* positions, const int64_t* positions_shape,
    double* edges, const int64_t* edges_shape,
    S* result, const int64_t* /*result_shape*/,
    double lower_x, double cell_size_x, int64_t num_x, int64_t periodic_x, int64_t degree) {
    using namespace patchwork_grid;
    const Grid<1> grid({lower_x}, {cell_size_x},
                       {num_x}, {periodic_x});
    const Layout<1> layout(edges_shape, 1);
    gather_forms(grid, layout, degree, 1, true, positions, positions_shape[1], edges, result);
}
