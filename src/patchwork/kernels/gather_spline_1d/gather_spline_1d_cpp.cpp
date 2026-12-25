// The C++ version (CPU) of the gather_spline_1d kernel.
//
// Evaluates a 1D field of B-spline coefficients of degree 0 to 3 at the markers.

#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void gather_spline_1d(
    S* positions, const int64_t* positions_shape,
    double* field, const int64_t* field_shape,
    S* result, const int64_t* /*result_shape*/,
    double lower_x, double cell_size_x, int64_t num_x, int64_t periodic_x, int64_t degree) {
    using namespace patchwork_grid;
    const Grid<1> grid({lower_x}, {cell_size_x},
                       {num_x}, {periodic_x});
    const Layout<1> layout(field_shape, field_shape[1]);
    with_degree(degree, [&](auto p) {
        gather<1, Spline<decltype(p)::value>>(grid, layout, positions, positions_shape[1],
                                            field, result);
    });
}
