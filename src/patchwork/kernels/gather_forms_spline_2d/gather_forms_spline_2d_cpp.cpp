// The C++ version (CPU) of the gather_forms_spline_2d kernel.
//
// Evaluates a 2D spline form (nodes, edges, faces or cells) at the markers.

#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void gather_forms_spline_2d(
    S* positions, const int64_t* positions_shape,
    double* field, const int64_t* field_shape,
    S* result, const int64_t* /*result_shape*/,
    double lower_x, double lower_y, double cell_size_x, double cell_size_y, int64_t num_x,
    int64_t num_y, int64_t periodic_x, int64_t periodic_y, int64_t degree, int64_t form) {
    using namespace patchwork_grid;
    const Grid<2> grid({lower_x, lower_y}, {cell_size_x, cell_size_y},
                       {num_x, num_y}, {periodic_x, periodic_y});
    const Layout<2> layout(field_shape, field_shape[2]);
    gather_forms(grid, layout, degree, form, false, positions, positions_shape[1], field, result);
}
