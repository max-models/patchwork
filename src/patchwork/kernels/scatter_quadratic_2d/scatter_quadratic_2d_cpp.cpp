// The C++ version (CPU) of the scatter_quadratic_2d kernel.
//
// Adds the markers' values to a 2D node field with quadratic B-spline weights.

#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void scatter_quadratic_2d(
    S* positions, const int64_t* positions_shape,
    S* values, const int64_t* values_shape,
    double* field, const int64_t* /*field_shape*/,
    double lower_x, double lower_y, double cell_size_x, double cell_size_y, int64_t num_x,
    int64_t num_y, int64_t periodic_x, int64_t periodic_y) {
    using namespace patchwork_grid;
    const Grid<2> grid({lower_x, lower_y}, {cell_size_x, cell_size_y},
                       {num_x, num_y}, {periodic_x, periodic_y});
    const int64_t nodes[] = {num_x, num_y};
    const Layout<2> layout(nodes, values_shape[0]);
    scatter<2, Spline<2>>(grid, layout, positions, values, positions_shape[1], field,
                           layout.size(), MAX_BUFFER_VALUES);
}
