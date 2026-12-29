// The cell of a position along one uniform axis, for vectorised C++ loops of any package:
//
//     #include "patchwork/kernels/linear_cell.hpp"
//
//     using namespace patchwork_linear;
//     const Axis<double, int32_t> axis(lower, cell_size, num_nodes, periodic);
//     #pragma omp simd
//     for (int64_t j = 0; j < count; ++j) locate(x[j], axis, left[j], right[j], fraction[j]);
//
// with include_dirs=xp.kernels.source_roots("patchwork"). The cells are those of linear_cell.cuh
// (CUDA) and linear_cell.py (NumPy); the position in cells is a product with 1 / cell_size here.
// Real is the type of the markers and of the arithmetic, Index that of the nodes: AVX2 converts
// double to int32_t but not to int64_t, so int32_t is faster where the axis fits.
//
// There is no branch, so that a loop over markers vectorises. GCC does so only under
//
//     #pragma GCC optimize("no-trapping-math")
//
// which goes before the include: a function with other options than its caller is not inlined
// (hence __builtin_floor: std::floor has the options of <cmath>). grid_cells.hpp has the cells and
// splines for loops over one marker after the other, in double.

#ifndef PATCHWORK_KERNELS_LINEAR_CELL_HPP
#define PATCHWORK_KERNELS_LINEAR_CELL_HPP

#include <cstdint>

namespace patchwork_linear {

inline double floor_of(double x) { return __builtin_floor(x); }
inline float floor_of(float x) { return __builtin_floorf(x); }

// The last cell of an axis: a bounded one of a single node has the cell 0, all of that node.
inline std::int64_t last_cell(std::int64_t num_nodes, bool periodic) {
    const std::int64_t last = num_nodes - 2 + periodic;
    return last > 0 ? last : 0;
}

// The cell `left` (0 to last) and the fraction at `rel`, a position in cells. One beyond an end
// takes the value there, a NaN is in cell 0 with the fraction NaN. `last_position` is `last` as a
// Real.
template <typename Real, typename Index>
inline __attribute__((always_inline)) void cell_of(Real rel, Real last_position, Index last,
                                                   Index& left, Real& fraction) {
    // clamped before the conversion, which is undefined for what an Index does not hold
    Real cell = rel > Real(0) ? rel : Real(0);
    cell = cell < last_position ? cell : last_position;
    Index i = static_cast<Index>(cell);
    // a float32 last_position may be rounded up
    i = i > last ? last : i;
    Real f = rel - static_cast<Real>(i);
    f = f < Real(0) ? Real(0) : f;
    fraction = f > Real(1) ? Real(1) : f;
    left = i;
}

// One axis of a grid. A periodic one has as many cells as nodes.
template <typename Real, typename Index>
struct Axis {
    Real lower, inverse, nodes, last_position;
    Index num, last;  // last: the last cell
    bool periodic;

    Axis(double low, double cell_size, std::int64_t num_nodes, std::int64_t wraps)
        : lower(static_cast<Real>(low)),
          inverse(static_cast<Real>(1.0 / cell_size)),
          nodes(static_cast<Real>(num_nodes)),
          last_position(static_cast<Real>(last_cell(num_nodes, wraps != 0))),
          num(static_cast<Index>(num_nodes)),
          last(static_cast<Index>(last_cell(num_nodes, wraps != 0))),
          periodic(wraps != 0) {}
};

// The left node, the right node and the fraction (the weight of the right one) at x.
template <typename Real, typename Index>
inline __attribute__((always_inline)) void locate(Real x, const Axis<Real, Index>& axis,
                                                  Index& left, Index& right, Real& fraction) {
    Real rel = (x - axis.lower) * axis.inverse;
    const Real around = rel - axis.nodes * floor_of(rel / axis.nodes);
    const bool keep = !axis.periodic | ((rel >= Real(0)) & (rel < axis.nodes));
    rel = keep ? rel : around;
    Index i;
    cell_of(rel, axis.last_position, axis.last, i, fraction);
    left = i;
    right = i + 1 == axis.num ? Index(0) : i + 1;
}

}  // namespace patchwork_linear

#endif  // PATCHWORK_KERNELS_LINEAR_CELL_HPP
