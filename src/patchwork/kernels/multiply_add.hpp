// total + a * b, rounded in the same way wherever a compiler puts it.

#ifndef PATCHWORK_KERNELS_MULTIPLY_ADD_HPP
#define PATCHWORK_KERNELS_MULTIPLY_ADD_HPP

namespace patchwork_kernels {

// Written as `total + a * b`, GCC decides loop by loop whether to round once (a fused
// multiply-add) or twice: GCC 15 for Haswell and Sapphire Rapids does the one in a block of
// four rows and the other in the rows left over, so the last bit of a row depended on where
// the share of its thread began. Without the instruction there is nothing to choose.
inline double multiply_add(double a, double b, double total) {
#if defined(__FMA__) || defined(__FP_FAST_FMA) || defined(__ARM_FEATURE_FMA)
    return __builtin_fma(a, b, total);
#else
    return total + a * b;
#endif
}

}  // namespace patchwork_kernels

#endif  // PATCHWORK_KERNELS_MULTIPLY_ADD_HPP
