// The cell of the finest lattice that a position is in, shared by the C++ kernels cell_keys,
// owner_masks, owner_points and locate_points. A kernel includes this after it has switched
// fused multiply-adds off, so that every version picks the same cell.

#ifndef PATCHWORK_KERNELS_FINE_LATTICE_HPP
#define PATCHWORK_KERNELS_FINE_LATTICE_HPP

#include <cmath>
#include <cstdint>

namespace patchwork_lattice {

// The wrap of every version: fmod is exact and nothing is multiplied, so all of them
// pick the same side of a seam. A sum that rounds above the upper bound stays on it.
inline double wrap(double x, double low, double high, double length) {
    if (x >= low && x < high) return x;
    double rest = fmod(x - low, length);
    if (rest < 0.0) rest += length;
    const double wrapped = low + rest;
    return wrapped > high ? high : wrapped;  // NaN stays NaN
}

// A binary power-of-two spacing divides exactly by multiplying its reciprocal.
inline double reciprocal(double spacing) {
    const double inv = 1.0 / spacing;
    const int64_t whole = (int64_t)inv;
    if (whole > 0 && (whole & (whole - 1)) == 0 && (double)whole == inv) return inv;
    return 0.0;
}

inline int64_t fine_index(double value, double low, double high, double spacing,
                          double inv, int64_t last, int periodic, int64_t* out) {
    if (periodic) value = wrap(value, low, high, high - low);
    if (!(value >= low && value <= high)) return -1;
    int64_t index = inv != 0.0 ? (int64_t)((value - low) * inv)
                               : (int64_t)((value - low) / spacing);
    if (index > last) index = last;
    *out = index;
    return index;
}

}  // namespace patchwork_lattice

#endif  // PATCHWORK_KERNELS_FINE_LATTICE_HPP
