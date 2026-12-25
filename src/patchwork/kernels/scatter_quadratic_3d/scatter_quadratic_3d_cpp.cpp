// The C++ version (CPU) of the scatter_quadratic_3d kernel.
//
// Adds the markers' values to a 3D node field with quadratic B-spline weights.

#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void scatter_quadratic_3d(
    S* positions, const int64_t* positions_shape,
    S* values, const int64_t* values_shape,
    double* field, const int64_t* /*field_shape*/,
    double lower_x, double lower_y, double lower_z, double cell_size_x, double cell_size_y,
    double cell_size_z, int64_t num_x, int64_t num_y, int64_t num_z, int64_t periodic_x,
    int64_t periodic_y, int64_t periodic_z) {
    using namespace patchwork_grid;
    const Grid<3> grid({lower_x, lower_y, lower_z}, {cell_size_x, cell_size_y, cell_size_z},
                       {num_x, num_y, num_z}, {periodic_x, periodic_y, periodic_z});
    const int64_t nodes[] = {num_x, num_y, num_z};
    const Layout<3> layout(nodes, values_shape[0]);
    scatter<3, Spline<2>>(grid, layout, positions, values, positions_shape[1], field,
                           layout.size(), MAX_BUFFER_VALUES);
}
