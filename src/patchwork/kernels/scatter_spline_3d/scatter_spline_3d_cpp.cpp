// The C++ version (CPU) of the scatter_spline_3d kernel.
//
// Adds the markers' values to a 3D field of B-spline coefficients of degree 0 to 3.

#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void scatter_spline_3d(
    S* positions, const int64_t* positions_shape,
    S* values, const int64_t* values_shape,
    double* field, const int64_t* field_shape,
    double lower_x, double lower_y, double lower_z, double cell_size_x, double cell_size_y,
    double cell_size_z, int64_t num_x, int64_t num_y, int64_t num_z, int64_t periodic_x,
    int64_t periodic_y, int64_t periodic_z, int64_t degree) {
    using namespace patchwork_grid;
    const Grid<3> grid({lower_x, lower_y, lower_z}, {cell_size_x, cell_size_y, cell_size_z},
                       {num_x, num_y, num_z}, {periodic_x, periodic_y, periodic_z});
    const Layout<3> layout(field_shape, values_shape[0]);
    with_degree(degree, [&](auto p) {
        scatter<3, Spline<decltype(p)::value>>(grid, layout, positions, values,
                                             positions_shape[1], field, layout.size(),
                                             MAX_BUFFER_VALUES);
    });
}
