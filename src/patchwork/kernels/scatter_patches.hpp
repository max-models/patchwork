// Helpers shared by the C++ versions of the scatter_patches kernels.
//
// The cell across a lattice plane and its position as the end of the cell
// across it: a marker on the wall of a gap (within 8 eps of a lattice plane,
// from either side) deposits into the leaf cell across the wall, with the wall
// as the end of its cell. The same rule as the Pyccel, NumPy and CUDA versions
// and as patchwork's composite-node deposit.

#ifndef PATCHWORK_SCATTER_PATCHES_HPP
#define PATCHWORK_SCATTER_PATCHES_HPP

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace patchwork_patches {

using i64 = std::int64_t;

inline double across_tolerance(i64 cells, double origin, double spacing) {
    return 8.0 * 2.220446049250313e-16 * ((double)cells + std::fabs(origin) / spacing);
}

// The cell across the lattice plane a position is on, -1 if it is on none.
inline i64 across(double local, i64 cell, i64 cells, int periodic, double far) {
    const double near = std::floor(local + 0.5);
    if (!(std::fabs(local - near) <= 8.0 * 2.220446049250313e-16 * ((double)cells + far)))
        return -1;
    i64 other = (i64)near;
    if (cell >= other) other -= 1;
    if (other < 0) return periodic ? cells - 1 : -1;
    if (other > cells - 1) return periodic ? 0 : -1;
    return other;
}

// That plane as an end of the cell across it.
inline double plane_of(double local, i64 cell, i64 across) {
    return std::floor(local + 0.5) <= (double)cell ? (double)across + 1.0 : (double)across;
}

// The position of a marker in finest cells and its cell; false outside the domain or for
// NaN, and on a periodic axis `reach` or more cells away. The rule of the locate_points and
// owner_points kernels to the last bit (the same wrap, bounds and division), so that the
// cell a marker deposits into is the one its owner was chosen by, and a marker on the upper
// wall is in the last cell.
inline bool place(double x, double low, double high, double spacing, i64 cells,
                  int periodic, double reach, double& local, i64& cell) {
    if (periodic && !(x >= low && x < high)) {
        const double length = high - low;
        if (!(std::fabs((x - low) / spacing) < reach)) return false;
        double rest = std::fmod(x - low, length);
        if (rest < 0.0) rest += length;
        x = low + rest;
        if (x > high) x = high;
    }
    if (!(x >= low && x <= high)) return false;
    local = (x - low) / spacing;
    cell = (i64)local;
    if (cell > cells - 1) cell = cells - 1;
    return true;
}

// A deposit leaves out what is farther away; a gather takes every finite position.
constexpr double DEPOSIT_REACH = 1.0e300, GATHER_REACH = HUGE_VAL;

// 1 / 2^shift exactly, for the power-of-two cell spans of the fast path.
inline double inverse_power_of_two(i64 shift) {
    const std::uint64_t bits = ((std::uint64_t)(1023 - shift)) << 52;
    double value;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}

}  // namespace patchwork_patches

#endif  // PATCHWORK_SCATTER_PATCHES_HPP
