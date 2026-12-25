// The C++ version (CPU) of the gather_quadratic_2d kernel.
//
// Interpolates a 2D node field at the markers with quadratic B-spline weights.

#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void gather_quadratic_2d(
    S* positions, const int64_t* positions_shape,
    double* field, const int64_t* field_shape,
    S* result, const int64_t* /*result_shape*/,
    double lower_x, double lower_y, double cell_size_x, double cell_size_y, int64_t num_x,
    int64_t num_y, int64_t periodic_x, int64_t periodic_y) {
    using namespace patchwork_grid;
    const Grid<2> grid({lower_x, lower_y}, {cell_size_x, cell_size_y},
                       {num_x, num_y}, {periodic_x, periodic_y});
    const int64_t nodes[] = {num_x, num_y};
    const Layout<2> layout(nodes, field_shape[2]);
    gather<2, Spline<2>>(grid, layout, positions, positions_shape[1], field, result);
}
