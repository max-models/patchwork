// The C++ version (CPU) of the scatter_spline_1d kernel.
//
// Adds the markers' values to a 1D field of B-spline coefficients of degree 0 to 3.

#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void scatter_spline_1d(
    S* positions, const int64_t* positions_shape,
    S* values, const int64_t* values_shape,
    double* field, const int64_t* field_shape,
    double lower_x, double cell_size_x, int64_t num_x, int64_t periodic_x, int64_t degree) {
    using namespace patchwork_grid;
    const Grid<1> grid({lower_x}, {cell_size_x},
                       {num_x}, {periodic_x});
    const Layout<1> layout(field_shape, values_shape[0]);
    with_degree(degree, [&](auto p) {
        scatter<1, Spline<decltype(p)::value>>(grid, layout, positions, values,
                                             positions_shape[1], field, layout.size(),
                                             MAX_BUFFER_VALUES);
    });
}
