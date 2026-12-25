// The C++ version (CPU) of the gather_edges_spline_3d kernel.
//
// Evaluates the field of the line integrals on the 3D spline edges at the markers.

#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void gather_edges_spline_3d(
    S* positions, const int64_t* positions_shape,
    double* edges, const int64_t* edges_shape,
    S* result, const int64_t* /*result_shape*/,
    double lower_x, double lower_y, double lower_z, double cell_size_x, double cell_size_y,
    double cell_size_z, int64_t num_x, int64_t num_y, int64_t num_z, int64_t periodic_x,
    int64_t periodic_y, int64_t periodic_z, int64_t degree) {
    using namespace patchwork_grid;
    const Grid<3> grid({lower_x, lower_y, lower_z}, {cell_size_x, cell_size_y, cell_size_z},
                       {num_x, num_y, num_z}, {periodic_x, periodic_y, periodic_z});
    const Layout<3> layout(edges_shape, 3);
    gather_forms(grid, layout, degree, 1, true, positions, positions_shape[1], edges, result);
}
