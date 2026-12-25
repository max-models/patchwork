// Apply cell-centred bilinear interpolation rows that share a coarse stencil.
#include <cstdint>

namespace {

using i64 = int64_t;

template <int D>
void grouped_rows(const double* source, const int32_t* group_slots,
                  const int32_t* group_offsets, const int32_t* member_target,
                  const int32_t* member_mask, double* result, i64 groups) {
    static_assert(D == 2 || D == 3);
    constexpr i64 C = i64(1) << D;
    static constexpr double W2[4][4] = {
        {0.5625, 0.1875, 0.1875, 0.0625},
        {0.1875, 0.5625, 0.0625, 0.1875},
        {0.1875, 0.0625, 0.5625, 0.1875},
        {0.0625, 0.1875, 0.1875, 0.5625},
    };
    static constexpr double W3[8][8] = {
        {0.421875, 0.140625, 0.140625, 0.046875, 0.140625, 0.046875, 0.046875,
         0.015625},
        {0.140625, 0.421875, 0.046875, 0.140625, 0.046875, 0.140625, 0.015625,
         0.046875},
        {0.140625, 0.046875, 0.421875, 0.140625, 0.046875, 0.015625, 0.140625,
         0.046875},
        {0.046875, 0.140625, 0.140625, 0.421875, 0.015625, 0.046875, 0.046875,
         0.140625},
        {0.140625, 0.046875, 0.046875, 0.015625, 0.421875, 0.140625, 0.140625,
         0.046875},
        {0.046875, 0.140625, 0.015625, 0.046875, 0.140625, 0.421875, 0.046875,
         0.140625},
        {0.046875, 0.015625, 0.140625, 0.046875, 0.140625, 0.046875, 0.421875,
         0.140625},
        {0.015625, 0.046875, 0.046875, 0.140625, 0.046875, 0.140625, 0.140625,
         0.421875},
    };
    for (i64 g = 0; g < groups; ++g) {
        const int32_t* idx = group_slots + g * C;
        double v[C];
        for (i64 c = 0; c < C; ++c) v[c] = source[idx[c]];
        for (int32_t m = group_offsets[g]; m < group_offsets[g + 1]; ++m) {
            const double* w = D == 2 ? W2[member_mask[m]] : W3[member_mask[m]];
            double total = 0.0;
            for (i64 c = 0; c < C; ++c) total += v[c] * w[c];
            result[member_target[m]] = total;
        }
    }
}

}  // namespace

extern "C" void fast_halo_grouped(
    int64_t ndim, double* source, const int64_t* source_shape,
    int32_t* group_slots, const int64_t* group_slots_shape,
    int32_t* group_offsets, const int64_t* group_offsets_shape,
    int32_t* member_target, const int64_t* member_target_shape,
    int32_t* member_mask, const int64_t* member_mask_shape, double* result,
    const int64_t* result_shape) {
    (void)source_shape;
    (void)group_slots_shape;
    (void)member_target_shape;
    (void)member_mask_shape;
    (void)result_shape;
    const i64 groups = group_offsets_shape[0] > 0 ? group_offsets_shape[0] - 1 : 0;
    if (ndim == 2)
        grouped_rows<2>(source, group_slots, group_offsets, member_target,
                        member_mask, result, groups);
    else if (ndim == 3)
        grouped_rows<3>(source, group_slots, group_offsets, member_target,
                        member_mask, result, groups);
}
