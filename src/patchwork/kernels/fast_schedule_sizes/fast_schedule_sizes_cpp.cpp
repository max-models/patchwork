// Fast capacity/strides estimates for the flat halo and restriction schedules.
#include <cstdint>

extern "C" void fast_schedule_sizes(
    int64_t ndim, int64_t* levels, const int64_t* levels_shape,
    int64_t* boxes, const int64_t* boxes_shape, int64_t* ratios,
    const int64_t* ratios_shape, int64_t* nodal, const int64_t* nodal_shape, int64_t width,
    int64_t source_width, int64_t single_rank,
    int64_t* out, const int64_t* out_shape) {
    (void)boxes_shape;
    (void)ratios_shape;
    (void)nodal_shape;
    (void)out_shape;
    const int64_t npatches = levels_shape[0];
    int64_t halo_points = 0;
    int64_t under_cells = 0;
    int64_t max_level = 0;
    int64_t level0_count = 0;
    int64_t level0 = -1;
    for (int64_t p = 0; p < npatches; ++p) {
        int64_t own[3] = {1, 1, 1};
        int64_t store[3] = {1, 1, 1};
        int64_t extent[3] = {1, 1, 1};
        for (int k = 0; k < 3; ++k) {
            int64_t lo = boxes[(p * 3 + k) * 2];
            int64_t hi = boxes[(p * 3 + k) * 2 + 1];
            int64_t span = hi - lo;
            extent[k] = span;
            own[k] = span + nodal[k];
            store[k] = own[k] + (k < (int)ndim ? 2 * width : 0);
        }
        int64_t own_vol = own[0] * own[1] * own[2];
        int64_t store_vol = store[0] * store[1] * store[2];
        halo_points += store_vol - own_vol;
        int64_t l = levels[p];
        if (l > 0) {
            int64_t denom = 1;
            for (int64_t k = 0; k < ndim; ++k) denom *= ratios[3 * l + k];
            under_cells += (extent[0] * extent[1] * extent[2]) / denom;
        }
        if (l > max_level) max_level = l;
        if (l == 0) {
            ++level0_count;
            if (level0 < 0) level0 = p;
        }
    }
    int64_t nodal_sum = nodal[0] + nodal[1] + nodal[2];
    int64_t restricted = under_cells * (int64_t{1} << (nodal_sum + 1)) + 1;
    out[0] = halo_points;
    out[1] = restricted;
    bool compact = single_rank != 0 && max_level == 1 && level0_count == 1;
    out[2] = compact ? 1 : 0;
    int64_t strides[3] = {1, 1, 1};
    if (compact && level0 >= 0) {
        int64_t run = 1;
        for (int k = (int)ndim - 1; k >= 0; --k) {
            int64_t extent = boxes[(level0 * 3 + k) * 2 + 1] -
                             boxes[(level0 * 3 + k) * 2] + nodal[k] +
                             2 * source_width;
            strides[k] = run;
            run *= extent;
        }
    }
    out[3] = strides[0];
    out[4] = strides[1];
    out[5] = strides[2];
}
