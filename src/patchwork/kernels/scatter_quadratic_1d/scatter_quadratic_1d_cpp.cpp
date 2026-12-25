// The C++ version (CPU) of the scatter_quadratic_1d kernel.
//
// Adds the markers' values to a 1D node field with quadratic B-spline weights.

#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void scatter_quadratic_1d(
    S* positions, const int64_t* positions_shape,
    S* values, const int64_t* values_shape,
    double* field, const int64_t* /*field_shape*/,
    double lower_x, double cell_size_x, int64_t num_x, int64_t periodic_x) {
    using namespace patchwork_grid;
    const Grid<1> grid({lower_x}, {cell_size_x},
                       {num_x}, {periodic_x});
    const int64_t nodes[] = {num_x};
    const Layout<1> layout(nodes, values_shape[0]);
    scatter<1, Spline<2>>(grid, layout, positions, values, positions_shape[1], field,
                           layout.size(), MAX_BUFFER_VALUES);
}
