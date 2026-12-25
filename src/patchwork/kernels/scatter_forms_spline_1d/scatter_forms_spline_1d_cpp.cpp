// The C++ version (CPU) of the scatter_forms_spline_1d kernel.
//
// Adds the markers' values to a 1D spline form (nodes, edges, faces or cells).

#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void scatter_forms_spline_1d(
    S* positions, const int64_t* positions_shape,
    S* values, const int64_t* values_shape,
    double* field, const int64_t* field_shape,
    double lower_x, double cell_size_x, int64_t num_x, int64_t periodic_x, int64_t degree,
    int64_t form) {
    using namespace patchwork_grid;
    const Grid<1> grid({lower_x}, {cell_size_x},
                       {num_x}, {periodic_x});
    const Layout<1> layout(field_shape, values_shape[0]);
    scatter_forms(grid, layout, degree, form, positions, values, positions_shape[1], field);
}
