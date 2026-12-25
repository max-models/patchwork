// The C++ version (CPU) of the gather_quadratic_1d kernel.
//
// Interpolates a 1D node field at the markers with quadratic B-spline weights.

#include "patchwork/kernels/grid_markers.hpp"

template <typename S>
void gather_quadratic_1d(
    S* positions, const int64_t* positions_shape,
    double* field, const int64_t* field_shape,
    S* result, const int64_t* /*result_shape*/,
    double lower_x, double cell_size_x, int64_t num_x, int64_t periodic_x) {
    using namespace patchwork_grid;
    const Grid<1> grid({lower_x}, {cell_size_x},
                       {num_x}, {periodic_x});
    const int64_t nodes[] = {num_x};
    const Layout<1> layout(nodes, field_shape[1]);
    gather<1, Spline<2>>(grid, layout, positions, positions_shape[1], field, result);
}
